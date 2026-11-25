from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.db.models.memory.consolidation import ConsolidationJob
from app.db.models.memory.semantic import SemanticMemory
from app.memory.consolidation.jobs import run_episodic_to_semantic


@pytest.mark.asyncio
async def test_consolidation_job_rerun_is_idempotent():
    last_completed = ConsolidationJob(
        id="job-prev",
        user_id="user-1",
        job_type="episodic_to_semantic",
        status="done",
        started_at=datetime.now(timezone.utc),
        completed_at=datetime.now(timezone.utc),
    )

    res_last = MagicMock()
    res_last.scalar_one_or_none.return_value = last_completed
    res_events = MagicMock()
    res_events.scalars.return_value.all.return_value = []  # No new events since last run

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock(side_effect=[res_last, res_events])

    job = await run_episodic_to_semantic(mock_session, user_id="user-1")
    assert job.status == "done"
    assert job.input_count == 0
    assert job.output_count == 0
    # Zero SemanticMemory rows inserted on idempotent rerun
    added_sem = [c.args[0] for c in mock_session.add.call_args_list if isinstance(c.args[0], SemanticMemory)]
    assert added_sem == []
