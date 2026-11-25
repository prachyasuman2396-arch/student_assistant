from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.db.models.memory.semantic import SemanticMemory
from app.memory.consolidation.jobs import (
    compute_knowledge_state_metrics,
    run_knowledge_state_update,
)


def test_knowledge_state_mastery_and_trend():
    acc_low, mastery_low, _ = compute_knowledge_state_metrics([True, True, True] + [False] * 7)
    assert acc_low == pytest.approx(0.3, rel=1e-4)
    assert mastery_low == "low"

    acc_high, mastery_high, trend = compute_knowledge_state_metrics(
        [True] * 9 + [False],
        historical_accuracies=[0.3, 0.5, 0.8],
    )
    assert acc_high == pytest.approx(0.9, rel=1e-4)
    assert mastery_high == "high"
    assert trend == "improving"


@pytest.mark.asyncio
async def test_run_knowledge_state_update_upserts_semantic_memory():
    now = datetime.now(timezone.utc)
    quiz_rows = [("user-1", "Endodontics", True, now) for _ in range(9)] + [("user-1", "Endodontics", False, now)]

    res_q = MagicMock()
    res_q.all.return_value = quiz_rows
    res_f = MagicMock()
    res_f.all.return_value = []
    res_existing = MagicMock()
    res_existing.scalar_one_or_none.return_value = None

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock(side_effect=[res_q, res_f, res_existing])

    job = await run_knowledge_state_update(mock_session, user_id="user-1")
    assert job.status == "done"
    assert job.output_count == 1

    added = [c.args[0] for c in mock_session.add.call_args_list if isinstance(c.args[0], SemanticMemory)]
    assert len(added) == 1
    assert added[0].memory_type == "knowledge_state"
    assert added[0].content_summary == "topic:Endodontics mastery:high"
