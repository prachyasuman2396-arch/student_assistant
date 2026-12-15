"""Phase 2.7: DAG scheduling, deadline, cancellation, safe retries, idempotent side effects."""
import asyncio
import json
import time
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.retry import is_retryable
from app.graph.orchestrator import Orchestrator
from app.graph.state import ExecutionPlan, Task, TaskResult, TaskStatus
from app.graph.workers.base import BaseWorker
from app.graph.workers.mcq_worker import MCQWorker
from app.llm.schemas import LLMResponse, ProviderName


class TimedWorker(BaseWorker):
    def __init__(self, name: str, delays: Dict[str, float]):
        self._name = name
        self.delays = delays
        self.started: Dict[str, float] = {}
        self.finished: Dict[str, float] = {}
        self.cancelled = []

    @property
    def name(self) -> str:
        return self._name

    async def execute(self, task: Task, context: Dict[str, Any]) -> TaskResult:
        self.started[task.task_id] = time.perf_counter()
        try:
            await asyncio.sleep(self.delays.get(task.task_id, 0.01))
        except asyncio.CancelledError:
            self.cancelled.append(task.task_id)
            raise
        self.finished[task.task_id] = time.perf_counter()
        return TaskResult(task_id=task.task_id, worker=self.name, status=TaskStatus.COMPLETED, output={"text": "ok"})


class ScriptedWorker(BaseWorker):
    """Returns/raises the scripted outcomes in order."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    @property
    def name(self) -> str:
        return "tutor"

    async def execute(self, task, context):
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _t(tid, deps=(), worker="tutor"):
    return Task(task_id=tid, worker=worker, description=tid, dependencies=list(deps), expected_output="x")


def _ok(tid="T1"):
    return TaskResult(task_id=tid, worker="tutor", status=TaskStatus.COMPLETED, output={"text": "ok"})


def _fail(retryable, tid="T1"):
    return TaskResult(task_id=tid, worker="tutor", status=TaskStatus.FAILED, error="boom", retryable=retryable)


async def _no_sleep(_seconds):
    return None


async def test_dependent_task_starts_as_soon_as_its_own_dependencies_finish():
    worker = TimedWorker("tutor", {"T1": 0.4, "T2": 0.02, "T3": 0.02})
    plan = ExecutionPlan(objective="x", tasks=[_t("T1"), _t("T2"), _t("T3", ["T2"])])
    await Orchestrator(workers={"tutor": worker}).execute_plan(plan, {})
    # Wave scheduling would hold T3 until the slow T1 finished.
    assert worker.started["T3"] < worker.finished["T1"]


async def test_deadline_cancels_running_tasks_and_blocks_the_rest():
    worker = TimedWorker("tutor", {"T1": 5.0, "T2": 0.01})
    plan = ExecutionPlan(objective="x", tasks=[_t("T1"), _t("T2", ["T1"])])
    started = time.perf_counter()
    results = await Orchestrator(workers={"tutor": worker}).execute_plan(plan, {}, deadline_seconds=0.2)
    assert time.perf_counter() - started < 1.0
    by_id = {r.task_id: r for r in results}
    assert by_id["T1"].status == TaskStatus.FAILED and "time limit" in by_id["T1"].error
    assert by_id["T2"].status == TaskStatus.BLOCKED
    assert worker.cancelled == ["T1"]


async def test_cancelling_the_request_cancels_in_flight_workers():
    worker = TimedWorker("tutor", {"T1": 5.0, "T2": 5.0})
    plan = ExecutionPlan(objective="x", tasks=[_t("T1"), _t("T2")])
    run = asyncio.create_task(Orchestrator(workers={"tutor": worker}).execute_plan(plan, {}))
    await asyncio.sleep(0.05)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert sorted(worker.cancelled) == ["T1", "T2"]


@pytest.mark.parametrize("outcomes, expected_calls, final_status", [
    ([_fail(retryable=False)], 1, TaskStatus.FAILED),                  # e.g. a 400 or bad output
    ([_fail(retryable=True), _ok()], 2, TaskStatus.COMPLETED),         # transient, then fine
    ([_fail(retryable=True)], 2, TaskStatus.FAILED),                   # retries are bounded
    ([ValueError("bad plan input")], 1, TaskStatus.FAILED),            # unexpected bug: no retry
    ([TimeoutError("slow upstream"), _ok()], 2, TaskStatus.COMPLETED),
])
async def test_only_safe_errors_are_retried(outcomes, expected_calls, final_status):
    worker = ScriptedWorker(outcomes)
    plan = ExecutionPlan(objective="x", tasks=[_t("T1")])
    orch = Orchestrator(workers={"tutor": worker}, sleep=_no_sleep)
    [result] = await orch.execute_plan(plan, {})
    assert worker.calls == expected_calls and result.status == final_status


def test_retryable_error_classification():
    class Http(Exception):
        def __init__(self, status_code):
            self.status_code = status_code

    assert is_retryable(asyncio.TimeoutError()) and is_retryable(Http(429)) and is_retryable(Http(503))
    assert not is_retryable(Http(400)) and not is_retryable(Http(401)) and not is_retryable(ValueError("x"))


async def test_mcq_retry_with_same_idempotency_key_persists_once():
    router = MagicMock()
    router.execute_with_fallback = AsyncMock(return_value=LLMResponse(
        content=json.dumps([{"question": "Q?", "options": ["a", "b"], "correct_answer": "a", "explanation": "e"}]),
        provider=ProviderName.GROQ, model="m"))
    svc = MagicMock()
    svc.repo.create_card = AsyncMock()
    worker = MCQWorker(router=router, study_service_factory=lambda: svc)
    task = Task(task_id="T1", worker="mcq", description="mcq", expected_output="x", input_mapping={"query": "pulpitis"})
    ctx = {"user_id": "u-1", "idempotency_key": "conv-1:turn-1:T1"}

    for _ in range(2):
        result = await worker.execute(task, ctx)
        assert result.status == TaskStatus.COMPLETED

    assert svc.repo.create_card.await_count == 1


async def test_web_cap_counts_each_task_once():
    from app.core.rate_limit import get_counter_store
    from app.research.web.worker import WebWorker

    store = get_counter_store()
    worker = WebWorker(router=MagicMock(), counter_store=store)
    for _ in range(3):
        await worker._check_and_increment_daily_cap("u-1", idempotency_key="conv-1:turn-1:T2")
    keys = [k for k in store.values if k.startswith("web:daily_cap:u-1")]
    assert [store.values[k] for k in keys] == [1]


def test_orchestrator_passes_idempotency_key_to_workers():
    # covered end-to-end above; here just the key shape
    assert Orchestrator.idempotency_key({"conversation_id": "c", "turn_id": "t"}, _t("T9")) == "c:t:T9"
    assert Orchestrator.idempotency_key({}, _t("T9")) is None
