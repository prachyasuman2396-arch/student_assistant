import asyncio
import random
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

from app.core.logging import logger
from app.core import telemetry
from app.core.retry import is_retryable
from app.graph.metrics import GRAPH_METRICS
from app.graph.state import ExecutionPlan, Task, TaskResult, TaskStatus
from app.graph.workers.base import BaseWorker

Sleep = Callable[[float], Awaitable[None]]


class Orchestrator:
    """
    Deterministic DAG scheduler (no LLM calls).

    - A task starts as soon as its own dependencies have completed (not in waves).
    - Dependents of a failed or blocked task are blocked and never run.
    - An optional overall deadline cancels in-flight tasks and blocks the rest.
    - Cancellation of the caller (client disconnect) cancels every in-flight task.
    - Only transient failures (timeouts, 429, 5xx) are retried, with jittered backoff.
    - Each task gets an idempotency key (conversation:turn:task) so side-effecting workers
      can make retries at-most-once.
    """

    def __init__(
        self,
        workers: Dict[str, BaseWorker],
        max_concurrency: int = 5,
        default_max_retries: int = 1,
        task_timeout_seconds: float = 60.0,
        retry_base_delay: float = 0.5,
        sleep: Sleep = asyncio.sleep,
    ):
        self.workers = workers
        self.max_concurrency = max_concurrency
        self.default_max_retries = default_max_retries
        self.task_timeout_seconds = task_timeout_seconds
        self.retry_base_delay = retry_base_delay
        self._sleep = sleep

    @staticmethod
    def idempotency_key(context: Dict[str, Any], task: Task) -> Optional[str]:
        conversation, turn = context.get("conversation_id"), context.get("turn_id")
        if not conversation or not turn:
            return None
        return f"{conversation}:{turn}:{task.task_id}"

    async def execute_plan(
        self,
        plan: ExecutionPlan,
        context: Dict[str, Any],
        deadline_seconds: Optional[float] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[TaskResult]:
        tasks = {t.task_id: t for t in plan.tasks}
        results: Dict[str, TaskResult] = {}
        completed: Set[str] = set()
        running: Dict["asyncio.Task[TaskResult]", str] = {}
        semaphore = asyncio.Semaphore(self.max_concurrency)
        deadline = time.monotonic() + deadline_seconds if deadline_seconds else None
        emit = on_event or (lambda _event: None)

        def settled(tid: str) -> bool:
            return tid in results

        def block_unrunnable() -> None:
            changed = True
            while changed:
                changed = False
                for tid, task in tasks.items():
                    if settled(tid) or tid in running.values():
                        continue
                    bad = [d for d in task.dependencies if settled(d) and d not in completed]
                    if bad:
                        results[tid] = self._blocked(task, f"Blocked: upstream task(s) {bad} did not complete.")
                        changed = True

        def start_ready() -> None:
            for tid, task in tasks.items():
                if settled(tid) or tid in running.values():
                    continue
                if all(d in completed for d in task.dependencies):
                    upstream = {d: results[d] for d in task.dependencies}
                    task_ctx = {**context, "upstream_results": upstream,
                                "idempotency_key": self.idempotency_key(context, task)}
                    job = asyncio.create_task(self._run_task(task, task_ctx, semaphore))
                    running[job] = tid
                    emit({"event": "task_started", "task_id": tid, "worker": task.worker})

        try:
            while True:
                block_unrunnable()
                start_ready()
                if not running:
                    for tid, task in tasks.items():  # anything left can never run
                        if not settled(tid):
                            results[tid] = self._blocked(task, "Blocked: unresolved dependencies.")
                    break

                timeout = None if deadline is None else max(deadline - time.monotonic(), 0)
                done, _ = await asyncio.wait(running.keys(), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if not done:  # deadline reached
                    GRAPH_METRICS.deadline_exceeded += 1
                    for job, tid in list(running.items()):
                        job.cancel()
                        results[tid] = TaskResult(
                            task_id=tid, worker=tasks[tid].worker, status=TaskStatus.FAILED,
                            error=f"Stopped: the request time limit ({deadline_seconds}s) was reached.",
                        )
                    await asyncio.gather(*running.keys(), return_exceptions=True)
                    GRAPH_METRICS.tasks_cancelled += len(running)
                    running.clear()
                    for tid, task in tasks.items():
                        if not settled(tid):
                            results[tid] = self._blocked(task, "Blocked: the request time limit was reached.")
                    break

                for job in done:
                    tid = running.pop(job)
                    result = job.result()
                    results[tid] = result
                    if result.status == TaskStatus.COMPLETED:
                        completed.add(tid)
                    emit({"event": "task_finished", "task_id": tid, "worker": tasks[tid].worker,
                          "status": result.status.value})
        finally:
            if running:  # caller cancelled (client disconnect) or an unexpected error
                for job in running:
                    job.cancel()
                await asyncio.gather(*running.keys(), return_exceptions=True)
                GRAPH_METRICS.tasks_cancelled += len(running)

        return [results[t.task_id] for t in plan.tasks if t.task_id in results]

    @staticmethod
    def _blocked(task: Task, reason: str) -> TaskResult:
        logger.warning(f"Task '{task.task_id}' {reason}")
        return TaskResult(task_id=task.task_id, worker=task.worker, status=TaskStatus.BLOCKED, error=reason)

    async def _run_task(self, task: Task, ctx: Dict[str, Any], semaphore: asyncio.Semaphore) -> TaskResult:
        worker = self.workers.get(task.worker)
        if worker is None:
            return TaskResult(task_id=task.task_id, worker=task.worker, status=TaskStatus.FAILED,
                              error=f"Unregistered worker '{task.worker}'.")

        with telemetry.span(f"worker.{task.worker}", task__id=task.task_id, task__worker=task.worker) as sp:
            max_attempts = max(task.max_retries if task.max_retries is not None else self.default_max_retries, 0) + 1
            result: Optional[TaskResult] = None
            async with semaphore:
                for attempt in range(1, max_attempts + 1):
                    try:
                        result = await asyncio.wait_for(worker.execute(task, ctx), timeout=self.task_timeout_seconds)
                    except asyncio.TimeoutError:
                        result = TaskResult(task_id=task.task_id, worker=task.worker, status=TaskStatus.FAILED,
                                            error=f"Task timed out after {self.task_timeout_seconds}s", retryable=True)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.error(f"[Orchestrator] Task '{task.task_id}' raised: {exc!r}", exc_info=True)
                        result = TaskResult(task_id=task.task_id, worker=task.worker, status=TaskStatus.FAILED,
                                            error=str(exc), retryable=is_retryable(exc))

                    if result.status == TaskStatus.COMPLETED or not result.retryable or attempt == max_attempts:
                        break
                    GRAPH_METRICS.task_retries[task.worker] += 1
                    delay = self.retry_base_delay * (2 ** (attempt - 1)) * random.uniform(0.5, 1.5)
                    logger.warning(f"[Orchestrator] Retrying task '{task.task_id}' in {delay:.2f}s: {result.error}")
                    await self._sleep(delay)
            if result is not None:
                sp.set_attribute("task.status", str(result.status.value if hasattr(result.status, "value") else result.status))
                sp.set_attribute("task.attempts", attempt)
        assert result is not None
        return result
