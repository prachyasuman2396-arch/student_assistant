"""In-process counters for the agent graph (same pattern as app.memory.metrics)."""
from collections import defaultdict
from typing import Any, Dict


class GraphMetricsRegistry:
    def __init__(self) -> None:
        self.plan_fallbacks = 0            # plans replaced by the heuristic plan after failed validation
        self.task_retries: Dict[str, int] = defaultdict(int)
        self.tasks_cancelled = 0
        self.deadline_exceeded = 0
        self.citations_removed = 0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "plan_fallbacks": self.plan_fallbacks,
            "task_retries": dict(self.task_retries),
            "tasks_cancelled": self.tasks_cancelled,
            "deadline_exceeded": self.deadline_exceeded,
            "citations_removed": self.citations_removed,
        }


GRAPH_METRICS = GraphMetricsRegistry()
