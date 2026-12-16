from enum import Enum
from typing import Annotated, Dict, Any, List, Optional
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


class Task(BaseModel):
    task_id: str = Field(description="Unique identifier for the task, e.g., T1, T2")
    worker: str = Field(description="Worker type: 'rag', 'research', 'tutor', 'mcq', 'flashcard', 'direct_answer'")
    description: str = Field(description="Clear description of what this task must accomplish")
    dependencies: List[str] = Field(default_factory=list, description="List of task_ids that must finish before this task runs")
    expected_output: str = Field(description="Description of the expected artifact or result from this task")
    input_mapping: Dict[str, Any] = Field(default_factory=dict, description="Parameters or upstream data keys needed by worker")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="Current execution status of this task")
    retry_count: int = Field(default=0, description="Number of times this task has been retried")
    max_retries: int = Field(default=1, description="Retries allowed for transient failures (timeouts, 429, 5xx)")


class ExecutionPlan(BaseModel):
    objective: str = Field(description="Overall goal of the execution plan")
    tasks: List[Task] = Field(default_factory=list, description="Ordered or dependency-linked list of tasks")
    final_response_strategy: str = Field(
        default="synthesize",
        description="Strategy for aggregating results: 'synthesize', 'direct', or 'composite'"
    )
    is_direct: bool = Field(
        default=False,
        description="True if query is simple and does not require complex multi-step decomposition"
    )


class TaskResult(BaseModel):
    task_id: str
    worker: str
    status: TaskStatus
    output: Any = None
    citations: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    retryable: bool = False  # True only for transient failures (see app.core.retry)


# Per-turn channels with reducers accumulate across turns of the same thread (the
# checkpointer restores them). The first node of every turn sends TURN_RESET, which
# makes these reducers drop everything that came before it.
TURN_RESET: Dict[str, Any] = {"__turn_reset__": True}


def _is_reset(item: Any) -> bool:
    return isinstance(item, dict) and item.get("__turn_reset__") is True


def _after_last_reset(items: Optional[List[Any]]) -> tuple[bool, List[Any]]:
    items = list(items or [])
    for idx in range(len(items) - 1, -1, -1):
        if _is_reset(items[idx]):
            return True, items[idx + 1:]
    return False, items


def merge_task_results(
    existing: Optional[List[Dict[str, Any]]],
    new_results: Optional[List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """
    Reducer for task results: merge by task_id (parallel workers complete independently),
    restarting from empty when the update contains TURN_RESET.
    """
    reset, fresh = _after_last_reset(new_results)
    results_map: Dict[str, Dict[str, Any]] = {}
    for r in ([] if reset else (existing or [])):
        if isinstance(r, dict) and "task_id" in r:
            results_map[r["task_id"]] = r
    for r in fresh:
        if isinstance(r, dict) and "task_id" in r:
            results_map[r["task_id"]] = r
    return list(results_map.values())


def add_turn_ids(existing: Optional[List[str]], new: Optional[List[Any]]) -> List[str]:
    """Append-only within a turn; TURN_RESET starts the list over."""
    reset, fresh = _after_last_reset(new)
    base = [] if reset else list(existing or [])
    return base + [x for x in fresh if isinstance(x, str)]


class AgentState(TypedDict, total=False):
    """
    Typed workflow state for the Planner–Orchestrator–Multi-Agent Architecture.
    Maintains 100% backward compatibility with legacy fields while introducing
    orchestration and memory channels with LangGraph reducers.
    """
    # Identifiers & Context
    turn_id: str  # one per request; per-turn channels are reset when it starts
    messages: List[Dict[str, Any]]
    standalone_query: str  # the current question with references to earlier turns resolved
    history_context: str   # token-budgeted summary of earlier turns
    available_documents: List[str]  # titles of the student's ready documents (for planning)
    user_id: str
    conversation_id: str
    document_id: Optional[str]
    academic_level: Optional[str]

    # Memory Subsystems
    profile: Optional[Dict[str, Any]]
    long_term_memories: List[Dict[str, Any]]
    semantic_memories: List[Dict[str, Any]]
    episodic_memories: List[Dict[str, Any]]
    procedural_memories: List[Dict[str, Any]]
    extracted_memories: List[Dict[str, Any]]

    # Planner & Validation
    plan: Optional[Dict[str, Any]]
    plan_is_valid: bool
    plan_validation_error: Optional[str]
    plan_revision_count: int
    plan_fallback_used: bool

    # Orchestration Channels (with reducers for concurrent worker dispatch)
    task_results: Annotated[List[Dict[str, Any]], merge_task_results]
    completed_task_ids: Annotated[List[str], add_turn_ids]
    failed_task_ids: Annotated[List[str], add_turn_ids]
    active_tasks: List[str]

    # Legacy Classification & Retrieval Channels (Preserved for compatibility)
    intent: str
    task_complexity: str
    search_query: Optional[str]
    retrieved_chunks: List[Dict[str, Any]]
    research_sources: List[Dict[str, Any]]
    evidence_sufficient: bool
    retry_count: int

    # Synthesis & Final Output
    answer: str
    final_answer: str
    citations: Dict[str, Any]
    study_artifacts: List[Dict[str, Any]]

    # Telemetry
    selected_provider: Optional[str]
    selected_model: Optional[str]
    error: Optional[str]


# Type alias for multi-agent state
MultiAgentState = AgentState
