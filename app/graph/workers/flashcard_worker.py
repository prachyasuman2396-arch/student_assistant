import json
import re
import time
from typing import Dict, Any, Optional, Callable
from app.core.retry import is_retryable
from app.core.idempotency import claim
from app.prompts.fencing import fence, with_trust_policy
from app.core import limits
from app.graph.workers.base import BaseWorker
from app.graph.state import Task, TaskResult, TaskStatus
from app.llm.router import LLMRouter
from app.llm.schemas import TaskType, ComplexityLevel, LLMMessage
from app.prompts.study import FLASHCARD_GENERATION_PROMPT
from app.core.logging import logger


def _count_in(query: str) -> Optional[int]:
    """'Create 10 flashcards' -> 10 (the planner does not always pass a count)."""
    m = re.search(r"\b(\d{1,2})\s+(?:flash\s?cards?|cards?)\b", query, re.IGNORECASE)
    return int(m.group(1)) if m else None


class FlashcardWorker(BaseWorker):
    """
    Specialized worker for generating active-recall question-and-answer flashcards.
    """

    def __init__(self, router: LLMRouter, study_service_factory: Optional[Callable[[], Any]] = None):
        self.router = router
        self.study_service_factory = study_service_factory

    @property
    def name(self) -> str:
        return "flashcard"

    async def execute(self, task: Task, context: Dict[str, Any]) -> TaskResult:
        start_time = time.perf_counter()
        query = task.input_mapping.get("query") or context.get("query") or task.description
        upstream_results = context.get("upstream_results", {})
        count = limits.flashcard_count(task.input_mapping.get("count") or _count_in(query))
        user_id = context.get("user_id", "")

        # Incorporate upstream synthesized evidence if present
        source_context = ""
        for dep_id in task.dependencies:
            dep_res = upstream_results.get(dep_id)
            if dep_res and dep_res.output and isinstance(dep_res.output, dict):
                text = dep_res.output.get("text", "")
                if text:
                    source_context += "\n" + fence(f"{dep_res.worker}_evidence", text, source=f"task {dep_id}")

        prompt_text = (
            f"Generate {count} active-recall study flashcards on the topic: '{query}'.\n"
            + (f"\nReference Material:\n{source_context}\n"
               "\nUse only facts stated in the reference material; do not add facts from elsewhere.\n"
               if source_context else "")
        )

        messages = [
            LLMMessage(role="system", content=with_trust_policy(FLASHCARD_GENERATION_PROMPT)),
            LLMMessage(role="user", content=prompt_text),
        ]

        try:
            res = await self.router.execute_with_fallback(
                task_type=TaskType.STUDY_GENERATION,
                messages=messages,
                complexity=ComplexityLevel.LOW,
                temperature=0.3,
            )

            raw = res.content.strip()
            clean_json = re.sub(r"^```json\s*", "", raw)
            clean_json = re.sub(r"\s*```$", "", clean_json)

            try:
                items = json.loads(clean_json)
                if not isinstance(items, list):
                    items = [items]
            except Exception:
                items = [{"question": "Card question", "answer": res.content}]

            formatted_lines = [f"### Study Flashcards ({len(items)} Cards)\n"]
            for idx, item in enumerate(items, start=1):
                formatted_lines.append(f"**Card {idx}**")
                formatted_lines.append(f"- **Q:** {item.get('question')}")
                formatted_lines.append(f"- **A:** {item.get('answer')}\n")

            rendered_text = "\n".join(formatted_lines)

            # Persist cards if factory is configured
            # At most once per task, even if the orchestrator retries it.
            if self.study_service_factory and user_id and await claim(context.get("idempotency_key"), "flashcard_save"):
                try:
                    svc = self.study_service_factory()
                    for it in items:
                        await svc.repo.create_card(
                            user_id=user_id,
                            topic=query[:100],
                            card_type="flashcard",
                            question=it.get("question", ""),
                            answer=it.get("answer", ""),
                            difficulty=it.get("difficulty", "medium"),
                        )
                    # Also as reviewable flashcards (/study/flashcards/{id}/reviews).
                    for it, fid in zip(items, await svc.save_flashcard_set(user_id, query[:100], items)):
                        it["id"] = fid
                except Exception as pe:
                    logger.error(f"Could not persist flashcards in FlashcardWorker: {pe!r}")

            return TaskResult(
                task_id=task.task_id,
                worker=self.name,
                status=TaskStatus.COMPLETED,
                output={"items": items, "text": rendered_text},
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        except Exception as e:
            logger.error(f"FlashcardWorker task '{task.task_id}' failed: {e}", exc_info=True)
            return TaskResult(
                task_id=task.task_id,
                worker=self.name,
                status=TaskStatus.FAILED,
                output=None,
                error=str(e),
                retryable=is_retryable(e),
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )
