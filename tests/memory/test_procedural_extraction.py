import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.db.models.memory.episodic import EpisodicEvent
from app.db.models.memory.procedural import ProceduralMemory
from app.llm.schemas import LLMResponse, ProviderName
from app.memory.consolidation.jobs import run_procedural_extraction


def _mock_result(rows):
    res = MagicMock()
    res.scalars.return_value.all.return_value = rows
    res.all.return_value = rows
    return res


def _seed_events(passed_backtest: bool):
    now = datetime.now(timezone.utc)
    events = []
    # 3 supporting sequences
    for i in range(3):
        events.append(
            EpisodicEvent(
                id=f"sup-{i}",
                user_id="user-1",
                event_type="struggle_detected",
                payload={"topic": "pulpitis"},
                occurred_at=now - timedelta(days=20 - i),
            )
        )
    # 5 post-support episodes for backtest
    for j in range(5):
        improved = passed_backtest and j < 4  # 4/5 improved if pass, 0/5 if fail
        events.append(
            EpisodicEvent(
                id=f"post-{j}",
                user_id="user-1",
                event_type="concept_mastered" if improved else "struggle_detected",
                payload={"improved": improved, "score": 0.85 if improved else 0.3},
                occurred_at=now - timedelta(days=10 - j),
            )
        )
    return events


@pytest.mark.asyncio
async def test_procedural_extraction_activates_only_on_backtest_pass():
    events_pass = _seed_events(passed_backtest=True)
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock(
        side_effect=[
            _mock_result(events_pass),
            _mock_result([]),  # existing procedural memories
        ]
    )

    mock_router = MagicMock()
    mock_router.execute_with_fallback = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps([
                {
                    "procedure_type": "study_strategy",
                    "trigger": "When student struggles twice on pulpitis",
                    "action": "Provide diagram analogy then 3 quick recall questions",
                    "support_count": 3,
                    "last_support_index": 2,
                }
            ]),
            provider=ProviderName.GROQ,
            model="llama-3.1-8b-instant",
        )
    )

    job = await run_procedural_extraction(mock_session, user_id="user-1", router=mock_router)
    assert job.status == "done"
    added_proc = [c.args[0] for c in mock_session.add.call_args_list if isinstance(c.args[0], ProceduralMemory)]
    assert len(added_proc) == 1
    assert added_proc[0].is_active is True


@pytest.mark.asyncio
async def test_procedural_extraction_stays_inactive_on_backtest_fail():
    events_fail = _seed_events(passed_backtest=False)
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock(
        side_effect=[
            _mock_result(events_fail),
            _mock_result([]),
        ]
    )

    mock_router = MagicMock()
    mock_router.execute_with_fallback = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps([
                {
                    "procedure_type": "study_strategy",
                    "trigger": "When student struggles twice on pulpitis",
                    "action": "Provide long dense textbook excerpt",
                    "support_count": 3,
                    "last_support_index": 2,
                }
            ]),
            provider=ProviderName.GROQ,
            model="llama-3.1-8b-instant",
        )
    )

    job = await run_procedural_extraction(mock_session, user_id="user-1", router=mock_router)
    assert job.status == "done"
    added_proc = [c.args[0] for c in mock_session.add.call_args_list if isinstance(c.args[0], ProceduralMemory)]
    assert len(added_proc) == 1
    assert added_proc[0].is_active is False
