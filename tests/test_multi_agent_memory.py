"""MemoryService on the normalized schema: windowing, retrieval wiring, turn recording."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.llm.schemas import LLMResponse, ProviderName
from app.memory.retrieval import MemoryContext
from app.memory.service import MemoryService


def _router(content):
    r = MagicMock()
    r.execute_with_fallback = AsyncMock(return_value=LLMResponse(content=content, provider=ProviderName.GROQ, model="m"))
    return r


def _session():
    s = AsyncMock()
    s.add = MagicMock()
    return s


def test_memory_service_trim_messages():
    messages = [{"role": "user", "content": f"msg {i}"} for i in range(25)]
    trimmed = MemoryService.trim_messages(messages, max_messages=8)
    assert [m["content"] for m in trimmed] == [f"msg {i}" for i in range(17, 25)]


async def test_retrieval_uses_the_vector_retriever_and_profile_in_one_session():
    session = _session()
    docs = MagicMock()
    docs.scalars.return_value.all.return_value = ["endo.pdf"]
    session.execute = AsyncMock(return_value=docs)
    profile = MagicMock(preferred_name="Alice", academic_discipline="Endodontics", current_level="PG",
                        explanation_style="case_based", learning_goals=["Boards"])
    ctx = MemoryContext(semantic_memories=[{"id": "m1", "content": "Prefers case analogies"}],
                        episodic_memories=[{"id": "e1", "event_type": "quiz_completed", "summary": "4/5"}])
    with patch("app.memory.service.ProfileRepository") as repo_cls, \
         patch("app.memory.retrieval.NormalizedMemoryRetriever.retrieve", AsyncMock(return_value=ctx)) as retrieve:
        repo_cls.return_value.get_by_user_id = AsyncMock(return_value=profile)
        bundle = await MemoryService(router=MagicMock(), session_factory=lambda: session,
                                     embedder=MagicMock()).retrieve_memories_for_query("user-1", "pulpitis")
    assert bundle["profile"]["preferred_name"] == "Alice"
    assert bundle["semantic_memories"][0]["content"] == "Prefers case analogies"
    assert bundle["episodic_memories"][0]["event_type"] == "quiz_completed"
    assert bundle["documents"] == ["endo.pdf"]  # the planner is told what the student uploaded
    retrieve.assert_awaited_once_with(user_id="user-1", query="pulpitis")
    session.commit.assert_awaited_once()  # recall counts are saved
    session.close.assert_awaited_once()


async def test_retrieval_failure_degrades_to_no_memory():
    session = _session()
    with patch("app.memory.service.ProfileRepository") as repo_cls:
        repo_cls.return_value.get_by_user_id = AsyncMock(side_effect=RuntimeError("db down"))
        bundle = await MemoryService(router=MagicMock(), session_factory=lambda: session,
                                     embedder=MagicMock()).retrieve_memories_for_query("user-1", "q")
    assert bundle["semantic_memories"] == [] and bundle["profile"] is None
    session.close.assert_awaited_once()


async def test_a_stated_goal_becomes_a_candidate_semantic_memory():
    session = _session()
    router = _router('{"store": true, "memory_type": "goal", "summary": "Preparing for the endodontics boards in June."}')
    embedder = MagicMock(aembed_query=AsyncMock(return_value=[0.1] * 4), model_id="test")
    out = await MemoryService(router=router, session_factory=lambda: session, embedder=embedder).extract_and_update_memories(
        user_id="u1", query="I have my endo boards in June", final_answer="ok", session_id="c1")
    added = [type(c.args[0]).__name__ for c in session.add.call_args_list]
    assert added.count("EpisodicEvent") == 1 and added.count("SemanticMemory") == 1
    mem = next(c.args[0] for c in session.add.call_args_list if type(c.args[0]).__name__ == "SemanticMemory")
    assert mem.memory_type == "goal" and mem.confidence == 0.6
    assert len(out["semantic"]) == 1 and len(out["episodic"]) == 1


async def test_routine_questions_record_the_turn_but_no_semantic_memory():
    session = _session()
    router = _router("{}")
    embedder = MagicMock(aembed_query=AsyncMock(return_value=[0.1] * 4), model_id="test")
    out = await MemoryService(router=router, session_factory=lambda: session, embedder=embedder).extract_and_update_memories(
        user_id="u1", query="What is the smear layer?", final_answer="Debris.", study_artifacts=[{"q": 1}])
    router.execute_with_fallback.assert_not_awaited()
    ev = session.add.call_args_list[0].args[0]
    assert ev.event_type == "study_session" and ev.payload["artifact_count"] == 1  # not "quiz_completed"
    assert out["semantic"] == []


async def test_without_a_session_factory_nothing_is_read_or_written():
    svc = MemoryService(router=_router("{}"))
    assert (await svc.retrieve_memories_for_query("u1", "q"))["semantic_memories"] == []
    assert await svc.extract_and_update_memories("u1", "I like bullets", "ok") == {"semantic": [], "episodic": []}


@pytest.mark.parametrize("tier", ["semantic", "episodic", "procedural", "archived_semantic", "archived_procedural"])
async def test_deletes_are_scoped_to_the_owner(tier):
    from app.memory import admin

    session = AsyncMock()
    session.execute = AsyncMock(return_value=MagicMock(rowcount=0))
    assert await admin.delete_one(session, "user-B", tier, "id-of-user-A") is False
    sql = str(session.execute.await_args.args[0])
    assert ".user_id = " in sql and ".id = " in sql
