"""Phase 5 done-when: the full memory loop against real Postgres, Redis and the embedding model.

A student states a goal -> it is stored as a normalized semantic memory with a vector -> a later,
differently worded question retrieves it by vector -> consolidation runs through the beat-scheduled
Celery task (consolidation queue, Redis lock) -> months later the unused memory decays, is
deactivated and archived. Also: answering a quiz writes the attempt and a quiz_completed event,
flashcard reviews are recorded, retention and "delete my data" remove everything.

Only the LLM classifier is scripted (no API keys in tests).
"""
import asyncio
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.models.memory.episodic import EpisodicEvent
from app.db.models.memory.semantic import ArchivedSemanticMemory, SemanticMemory, SemanticMemoryEmbedding
from app.db.models.study import FlashcardReview, QuizAttempt, QuizResponse
from app.db.models.user import User
from app.documents.embedder import BgeM3Embedder
from app.llm.schemas import LLMResponse, ProviderName
from app.memory.consolidation.beat_schedule import CELERY_BEAT_SCHEDULE
from app.memory.service import MemoryService
from app.workers.celery_app import celery_app
from tests.integration.test_retrieval_quality import _models_cached

def _client_ip():
    """A fresh address per test client: the per-IP rate limits live in the shared real Redis,
    so every integration test calling from 127.0.0.1 would share (and exhaust) one budget."""
    return f"10.{uuid.uuid4().int % 250}.{uuid.uuid4().int % 250}.{uuid.uuid4().int % 250 + 1}"


pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not _models_cached(), reason="model weights not cached: run `make models`")]

GOAL = "I'm sitting my endodontics board exam in June, so I need to master root canal irrigation."


@pytest.fixture(scope="module")
def embedder():
    e = BgeM3Embedder(backend="model")
    e.load()
    return e


@pytest.fixture
async def world(embedder, monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", os.environ.get("REDIS_URL", settings.REDIS_URL))
    # The beat task embeds with the process-wide embedder; use the real model there too.
    monkeypatch.setattr("app.rag.models._embedder", embedder)
    from app.rag.reranker import BgeReranker

    reranker = BgeReranker(backend="model")
    reranker.load()
    monkeypatch.setattr("app.rag.models._reranker", reranker)
    engine = create_async_engine(settings.DATABASE_URL)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    user_id = str(uuid.uuid4())
    async with maker() as s:
        s.add(User(id=user_id, email=f"mem-{user_id}@test.invalid", hashed_password="x", full_name="M"))
        await s.commit()
    yield {"maker": maker, "user_id": user_id}
    async with maker() as s:
        await s.execute(User.__table__.delete().where(User.id == user_id))
        await s.commit()
    await engine.dispose()


def classifier(summary):
    router = MagicMock()
    router.execute_with_fallback = AsyncMock(return_value=LLMResponse(
        content=json.dumps({"store": True, "memory_type": "goal", "summary": summary}),
        provider=ProviderName.GROQ, model="classifier"))
    return router


async def run_beat_job(job_type, user_id, now):
    """Run the task a beat schedule entry sends, as the consolidation worker would: in its own
    thread (the worker's own event loop via asyncio.run), not inside the test's loop."""
    entry = next(e for e in CELERY_BEAT_SCHEDULE.values() if e.get("args", (None,))[0] == job_type)
    task = celery_app.tasks[entry["task"]]
    assert celery_app.conf.task_routes[entry["task"]]["queue"] == "consolidation"
    result = await asyncio.to_thread(
        task.apply, args=entry["args"], kwargs={"user_id": user_id, "now_iso": now.isoformat()})
    return result.get()


async def count(maker, model, *where):
    async with maker() as s:
        return await s.scalar(select(func.count()).select_from(model).where(*where))


async def test_goal_is_stored_retrieved_by_vector_then_decays_and_is_archived(world, embedder):
    maker, uid = world["maker"], world["user_id"]
    svc = MemoryService(router=classifier("Preparing for the endodontics board exam in June; wants to master root canal irrigation."),
                        session_factory=maker, embedder=embedder)

    # 1. The student states a goal in chat (end-of-turn update).
    out = await svc.extract_and_update_memories(uid, GOAL, "Sure, let's plan your revision.", session_id=None)
    assert len(out["semantic"]) == 1
    mem_id = out["semantic"][0]["id"]
    async with maker() as s:
        mem = await s.get(SemanticMemory, mem_id)
        emb = await s.get(SemanticMemoryEmbedding, mem_id)
    assert mem.memory_type == "goal" and mem.is_active
    assert emb.embedding_model == "BAAI/bge-m3" and len(emb.embedding) == 1024

    # 2. A later, differently worded question retrieves it by vector.
    bundle = await MemoryService(router=MagicMock(), session_factory=maker, embedder=embedder) \
        .retrieve_memories_for_query(uid, "Which irrigant should I use to disinfect canals?")
    assert [m["id"] for m in bundle["semantic_memories"]] == [mem_id]
    assert bundle["semantic_memories"][0]["score"] >= settings.MEMORY_RERANK_MIN_SCORE
    unrelated = await MemoryService(router=MagicMock(), session_factory=maker, embedder=embedder) \
        .retrieve_memories_for_query(uid, "What's a good recipe for banana bread?")
    assert unrelated["semantic_memories"] == []

    # 3. Consolidation runs from the beat schedule, under the lock. Today nothing decays away.
    now = datetime.now(timezone.utc)
    assert (await run_beat_job("semantic_decay_dedup", uid, now))["succeeded"] == 1
    assert (await count(maker, SemanticMemory, SemanticMemory.id == mem_id, SemanticMemory.is_active.is_(True))) == 1

    # 4. Seven months without being recalled: decayed, deactivated, then archived.
    later = now + timedelta(days=200)
    await run_beat_job("semantic_decay_dedup", uid, later)
    async with maker() as s:
        decayed = await s.get(SemanticMemory, mem_id)
    assert decayed.is_active is False and decayed.confidence < settings.SEMANTIC_ARCHIVE_CONFIDENCE
    await run_beat_job("archive_forgotten", uid, later)
    assert await count(maker, SemanticMemory, SemanticMemory.id == mem_id) == 0
    assert await count(maker, ArchivedSemanticMemory, ArchivedSemanticMemory.id == mem_id) == 1
    gone = await MemoryService(router=MagicMock(), session_factory=maker, embedder=embedder) \
        .retrieve_memories_for_query(uid, "Which irrigant should I use to disinfect canals?")
    assert gone["semantic_memories"] == []

    # Re-running the same job is a no-op (idempotent), and the task ran twice in one process.
    assert (await run_beat_job("archive_forgotten", uid, later))["failed"] == []


async def test_answering_a_quiz_and_reviewing_cards_are_remembered(world, embedder):
    from app.api.dependencies import get_current_user, get_db
    from app.main import app
    from app.study.practice import save_flashcards, save_quiz_set

    maker, uid = world["maker"], world["user_id"]
    async with maker() as s:
        quiz = await save_quiz_set(s, uid, "Endodontic irrigants", "medium", [
            {"question": "Which irrigant dissolves organic tissue?", "options": ["NaOCl", "EDTA"],
             "correct_answer": "NaOCl", "explanation": "Hypochlorite dissolves organic tissue."},
            {"question": "Which irrigant removes the inorganic smear layer?", "options": ["NaOCl", "EDTA"],
             "correct_answer": "EDTA", "explanation": "EDTA chelates calcium."},
        ])
        card_id = (await save_flashcards(s, uid, "Irrigants", [{"question": "EDTA does?", "answer": "Chelates calcium"}]))[0]
    assert await count(maker, EpisodicEvent, EpisodicEvent.user_id == uid,
                       EpisodicEvent.event_type == "quiz_completed") == 0  # generating is not completing

    async def db():
        async with maker() as s:
            yield s

    app.dependency_overrides[get_current_user] = lambda: User(id=uid, email="x@test.invalid", hashed_password="x",
                                                             is_active=True, token_version=0)
    app.dependency_overrides[get_db] = db
    try:
        async with AsyncClient(transport=ASGITransport(app=app, client=(_client_ip(), 4000)), base_url="http://test") as c:
            start = await c.post(f"/api/v1/study/quizzes/{quiz['quiz_set_id']}/attempts")
            assert start.status_code == 200, start.text
            started = start.json()
            assert all("correct" not in json.dumps(q).lower() for q in started["questions"])
            q1, q2 = quiz["question_ids"]
            graded = (await c.post(f"/api/v1/study/attempts/{started['attempt_id']}/submit", json={"answers": [
                {"question_id": q1, "selected_option": "naocl"}, {"question_id": q2, "selected_option": "NaOCl"}]})).json()
            assert (graded["correct"], graded["total"], graded["score"]) == (1, 2, 0.5)
            again = await c.post(f"/api/v1/study/attempts/{started['attempt_id']}/submit", json={"answers": []})
            assert again.status_code == 409
            review = (await c.post(f"/api/v1/study/flashcards/{card_id}/reviews", json={"rating": "good"})).json()
            assert review["stability_days"] == 2.0
            assert (await c.get("/api/v1/memories/episodic")).json()[0]["event_type"] == "quiz_completed"
    finally:
        app.dependency_overrides.clear()

    assert await count(maker, QuizAttempt, QuizAttempt.user_id == uid, QuizAttempt.completed_at.isnot(None)) == 1
    assert await count(maker, QuizResponse, QuizResponse.attempt_id == started["attempt_id"]) == 2
    assert await count(maker, FlashcardReview, FlashcardReview.user_id == uid) == 1
    async with maker() as s:
        ev = (await s.execute(select(EpisodicEvent).where(EpisodicEvent.user_id == uid,
                                                          EpisodicEvent.event_type == "quiz_completed"))).scalar_one()
    assert ev.quiz_attempt_id == started["attempt_id"] and ev.payload["missed_questions"]

    # The daily rollup turns the review into an episodic event, once.
    now = datetime.now(timezone.utc) + timedelta(minutes=1)
    await run_beat_job("flashcard_review_consolidation", uid, now)
    await run_beat_job("flashcard_review_consolidation", uid, now + timedelta(minutes=1))
    assert await count(maker, EpisodicEvent, EpisodicEvent.user_id == uid,
                       EpisodicEvent.event_type == "flashcard_review") == 1

    # Retention removes raw events past their retention period.
    await run_beat_job("retention", uid, now + timedelta(days=settings.EPISODIC_EVENT_RETENTION_DAYS + 1))
    assert await count(maker, EpisodicEvent, EpisodicEvent.user_id == uid) == 0


async def test_delete_my_data_removes_every_tier(world, embedder):
    from app.api.dependencies import get_current_user, get_db
    from app.main import app

    maker, uid = world["maker"], world["user_id"]
    svc = MemoryService(router=classifier("Prefers short bullet-point answers."), session_factory=maker, embedder=embedder)
    await svc.extract_and_update_memories(uid, "I prefer short bullet points", "ok")
    await svc.remember(uid, "Studies at night", "profile_fact")
    assert await count(maker, SemanticMemory, SemanticMemory.user_id == uid) == 2

    async def db():
        async with maker() as s:
            yield s

    app.dependency_overrides[get_current_user] = lambda: User(id=uid, email="x@test.invalid", hashed_password="x",
                                                             is_active=True, token_version=0)
    app.dependency_overrides[get_db] = db
    try:
        async with AsyncClient(transport=ASGITransport(app=app, client=(_client_ip(), 4000)), base_url="http://test") as c:
            res = await c.delete("/api/v1/memories", params={"confirm": "delete-all-my-memories"})
    finally:
        app.dependency_overrides.clear()
    assert res.status_code == 200 and res.json()["deleted"]["semantic_memories"] == 2
    assert await count(maker, SemanticMemory, SemanticMemory.user_id == uid) == 0
    assert await count(maker, EpisodicEvent, EpisodicEvent.user_id == uid) == 0
