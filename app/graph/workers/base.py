import abc
from typing import Any, Dict, Optional, Tuple
from app.graph.state import Task, TaskResult


class BaseWorker(abc.ABC):
    """
    Abstract contract for all specialized multi-agent workers.
    Workers receive an input task and read-only context of completed upstream tasks,
    and must return a structured TaskResult. Workers never directly mutate global state
    or arbitrarily dispatch other workers.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Worker name identifying this worker in the registry."""
        pass

    @abc.abstractmethod
    async def execute(
        self,
        task: Task,
        context: Dict[str, Any],
    ) -> TaskResult:
        """
        Execute the task.
        Args:
            task: The Task specification to execute.
            context: Execution context containing:
                - user_id: str
                - conversation_id: str
                - upstream_results: Dict[str, TaskResult] (results of tasks this task depends on)
                - profile: Optional[Dict[str, Any]]
                - semantic_memories: List[Dict[str, Any]]
                - episodic_memories: List[Dict[str, Any]]
                - document_id: Optional[str]
        Returns:
            TaskResult: Standardized output, status, citations, error, and latency.
        """
        pass

    @staticmethod
    async def generate_text(router: Any, task: Any, context: Dict[str, Any], **llm_kwargs: Any) -> Tuple[str, Optional[str], Optional[str]]:
        """LLM text for a task. The turn's final writer streams its tokens to the client
        (app.graph.streaming); every other task makes a plain call."""
        if context.get("final_writer_task_id") and task.task_id == context["final_writer_task_id"]:
            from app.graph.streaming import stream_text

            return await stream_text(router, **llm_kwargs)
        res = await router.execute_with_fallback(**llm_kwargs)
        return res.content, res.provider.value, res.model

