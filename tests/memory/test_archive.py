from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.db.models.memory.semantic import ArchivedSemanticMemory, SemanticMemory
from app.memory.consolidation.jobs import gdpr_hard_delete_user_memories, run_archive_forgotten


@pytest.mark.asyncio
async def test_archive_forgotten_moves_inactive_to_archive():
    old = datetime.now(timezone.utc) - timedelta(days=120)
    inactive = SemanticMemory(
        id="sem-old-1",
        user_id="user-1",
        memory_type="preference",
        content="Old forgotten preference",
        content_summary="old forgotten preference",
        confidence=0.01,
        is_active=False,
        recall_count=0,
        created_at=old,
        updated_at=old,
    )
    res_sem = MagicMock()
    res_sem.scalars.return_value.all.return_value = [inactive]
    res_proc = MagicMock()
    res_proc.scalars.return_value.all.return_value = []

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.delete = AsyncMock()
    mock_session.execute = AsyncMock(side_effect=[res_sem, res_proc])

    job = await run_archive_forgotten(mock_session, user_id="user-1")
    assert job.status == "done"
    assert job.output_count == 1

    archived = [c.args[0] for c in mock_session.add.call_args_list if isinstance(c.args[0], ArchivedSemanticMemory)]
    assert len(archived) == 1
    assert archived[0].id == "sem-old-1"
    mock_session.delete.assert_awaited_once_with(inactive)


@pytest.mark.asyncio
async def test_gdpr_hard_delete_removes_all_user_tables():
    mock_del_res = MagicMock()
    mock_del_res.rowcount = 3
    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=mock_del_res)

    counts = await gdpr_hard_delete_user_memories(mock_session, user_id="user-gdpr")
    # Every tier, both archives, consolidation jobs, web evidence and the retired legacy tables.
    assert set(counts) == {
        "semantic_memory_relations", "semantic_memories", "archived_semantic_memories", "episodic_events",
        "procedural_memory_invocations", "procedural_memories", "archived_procedural_memories",
        "consolidation_jobs", "web_evidence_cards", "long_term_memories", "episodic_memories",
    }
    assert all(v == 3 for v in counts.values())
    for call in mock_session.execute.call_args_list:
        assert "user_id" in str(call.args[0])
