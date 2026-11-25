import json
import math
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.db.models.memory.episodic import EpisodicEvent
from app.db.models.memory.semantic import SemanticMemory, SemanticMemoryEmbedding
from app.llm.schemas import LLMResponse, ProviderName
from app.memory.consolidation.jobs import (
    compute_decayed_confidence,
    run_episodic_to_semantic,
    run_semantic_decay_and_dedup,
)


def _mock_scalar_result(value):
    res = MagicMock()
    res.scalar_one_or_none.return_value = value
    res.scalars.return_value.all.return_value = value if isinstance(value, list) else []
    res.all.return_value = value if isinstance(value, list) else []
    return res


@pytest.mark.asyncio
async def test_episodic_to_semantic_inserts_and_merges_duplicates():
    events = [
        EpisodicEvent(
            id=f"ev-{i}",
            user_id="user-1",
            event_type="study_session",
            payload={"query": "Explain pulpitis concisely with bullet points"},
            occurred_at=datetime.now(timezone.utc),
        )
        for i in range(10)
    ]

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    # Execute calls: 1) last_job=None, 2) events list, 3) existing semantic memories=[]
    mock_session.execute = AsyncMock(
        side_effect=[
            _mock_scalar_result(None),
            _mock_scalar_result(events),
            _mock_scalar_result([]),
        ]
    )

    mock_router = MagicMock()
    # Feed same semantic fact twice -> first INSERT, second MERGE (cosine = 1.0 > 0.92)
    mock_router.execute_with_fallback = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps([
                {
                    "memory_type": "preference",
                    "content": "Prefers concise bullet-point explanations for pulpitis.",
                    "content_summary": "prefers concise bullet-point explanations",
                    "confidence": 0.75,
                    "source_ids": ["ev-0"],
                },
                {
                    "memory_type": "preference",
                    "content": "Student strongly prefers concise bullet-point explanations.",
                    "content_summary": "prefers concise bullet-point explanations",
                    "confidence": 0.80,
                    "source_ids": ["ev-1"],
                },
            ]),
            provider=ProviderName.GROQ,
            model="llama-3.1-8b-instant",
        )
    )

    job = await run_episodic_to_semantic(mock_session, user_id="user-1", router=mock_router)
    assert job.status == "done"
    assert job.input_count == 10
    assert job.output_count == 2

    # Only 1 SemanticMemory object should be added (second merged into first)
    added_sem = [call.args[0] for call in mock_session.add.call_args_list if isinstance(call.args[0], SemanticMemory)]
    assert len(added_sem) == 1
    assert added_sem[0].recall_count == 2


def test_semantic_confidence_decay_formula():
    c0 = 0.8
    # Simulate 60-day gap for a goal (tau=60) -> 0.8 * exp(-1)
    c_new = compute_decayed_confidence(c0, delta_days=60.0, tau=60.0)
    assert c_new == pytest.approx(0.8 * math.exp(-1.0), rel=1e-6)


@pytest.mark.asyncio
async def test_semantic_decay_job_deactivates_stale_low_confidence():
    old_time = datetime.now(timezone.utc) - timedelta(days=120)
    stale_mem = SemanticMemory(
        id="sem-stale",
        user_id="user-1",
        memory_type="knowledge_state",  # tau=30 -> exp(-120/30)=0.0183
        content="Old knowledge state",
        content_summary="old knowledge state",
        confidence=0.2,
        is_active=True,
        recall_count=1,
        created_at=old_time,
        updated_at=old_time,
    )
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock(return_value=_mock_scalar_result([(stale_mem, None)]))

    job = await run_semantic_decay_and_dedup(mock_session, user_id="user-1")
    assert job.status == "done"
    assert stale_mem.confidence < 0.05
    assert stale_mem.is_active is False
