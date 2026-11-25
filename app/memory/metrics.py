from collections import defaultdict
from typing import Dict, Any


class MemoryMetricsRegistry:
    """
    Lightweight Prometheus-compatible in-process metrics collector for memory & consolidation.
    """

    def __init__(self):
        self.memory_count_by_type: Dict[tuple[str, str], int] = defaultdict(int)
        self.consolidation_job_duration_seconds: Dict[str, float] = {}
        self.consolidation_dedup_hit_rate: Dict[str, float] = {}
        self.procedural_memory_success_rate: Dict[str, float] = {}
        self.semantic_memory_avg_confidence: Dict[str, float] = {}

    def record_job(self, job_type: str, duration_sec: float, dedup_hits: int, total_candidates: int) -> None:
        self.consolidation_job_duration_seconds[job_type] = round(duration_sec, 4)
        rate = (dedup_hits / total_candidates) if total_candidates > 0 else 0.0
        self.consolidation_dedup_hit_rate[job_type] = round(rate, 4)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "memory_count_by_type": {f"{u}:{t}": c for (u, t), c in self.memory_count_by_type.items()},
            "consolidation_job_duration_seconds": dict(self.consolidation_job_duration_seconds),
            "consolidation_dedup_hit_rate": dict(self.consolidation_dedup_hit_rate),
            "procedural_memory_success_rate": dict(self.procedural_memory_success_rate),
            "semantic_memory_avg_confidence": dict(self.semantic_memory_avg_confidence),
        }


MEMORY_METRICS = MemoryMetricsRegistry()
