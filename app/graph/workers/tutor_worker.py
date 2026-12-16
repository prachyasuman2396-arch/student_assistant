import time
from typing import Dict, Any, List
from app.core.retry import is_retryable
from app.prompts.fencing import fence, student_context, with_trust_policy
from app.graph.workers.base import BaseWorker
from app.graph.state import Task, TaskResult, TaskStatus
from app.llm.router import LLMRouter
from app.llm.schemas import TaskType, ComplexityLevel, LLMMessage
from app.prompts.tutor import DENTAL_TUTOR_SYSTEM_PROMPT
from app.prompts.research import RESEARCH_SYNTHESIS_SYSTEM_PROMPT
from app.core.logging import logger


_EVIDENCE_LABELS = {
    "rag": "searching the student's documents",
    "research": "searching the research literature",
    "web": "searching trusted web sources",
}


def _has_sources(result: Any) -> bool:
    """True if an evidence task actually returned sources (chunks, papers or web cards)."""
    out = result.output if isinstance(result.output, dict) else {}
    cites = result.citations or {}
    return bool(
        out.get("chunks") or out.get("articles") or out.get("cards")
        or any(cites.get(k) for k in ("documents", "research_papers", "web_sources"))
    )


class TutorWorker(BaseWorker):
    """
    Specialized pedagogical tutor worker.
    Capable of conceptual explanations, evidence synthesis across upstream RAG and Research workers,
    and adapting tone to student academic profile and memory.
    """

    def __init__(self, router: LLMRouter):
        self.router = router

    @property
    def name(self) -> str:
        return "tutor"

    async def execute(self, task: Task, context: Dict[str, Any]) -> TaskResult:
        start_time = time.perf_counter()
        query = task.input_mapping.get("query") or context.get("query") or task.description
        upstream_results = context.get("upstream_results", {})
        profile = context.get("profile") or {}
        semantic_memories = context.get("semantic_memories") or []
        episodic_memories = context.get("episodic_memories") or []

        # Gather upstream evidence if available
        evidence_sections: List[str] = []
        searched_without_results: List[str] = []
        merged_citations: Dict[str, List[Any]] = {"documents": [], "research_papers": [], "web_sources": []}
        has_web_evidence = False

        for dep_id in task.dependencies:
            dep_res = upstream_results.get(dep_id)
            if not dep_res or not dep_res.output:
                continue

            if dep_res.worker == "web":
                has_web_evidence = True

            if isinstance(dep_res.output, dict):
                text = dep_res.output.get("text", "")
                if dep_res.worker in _EVIDENCE_LABELS and not _has_sources(dep_res):
                    # A search that found nothing is not evidence (Phase 3.6 relevance gate).
                    searched_without_results.append(_EVIDENCE_LABELS[dep_res.worker])
                elif text:
                    evidence_sections.append(fence(f"{dep_res.worker}_evidence", text, source=f"task {dep_id}"))

            if dep_res.citations:
                if "documents" in dep_res.citations:
                    merged_citations["documents"].extend(dep_res.citations["documents"])
                if "research_papers" in dep_res.citations:
                    merged_citations["research_papers"].extend(dep_res.citations["research_papers"])
                if "web_sources" in dep_res.citations:
                    merged_citations["web_sources"].extend(dep_res.citations["web_sources"])

        # Decide whether to use synthesis prompt or tutor prompt
        has_evidence = len(evidence_sections) > 0
        system_base = RESEARCH_SYNTHESIS_SYSTEM_PROMPT if has_evidence else DENTAL_TUTOR_SYSTEM_PROMPT

        # Profile and memories are student-authored: they go in a low-trust block in the
        # user turn, never in the system prompt.
        context_block = student_context(profile, semantic_memories, episodic_memories)
        system_instruction = with_trust_policy(system_base)

        history_block = (
            "Earlier conversation (context only):\n" + fence("conversation_history", context["history"], max_chars=8000) + "\n\n"
            if context.get("history") else ""
        )

        no_grounding_note = (
            "\n\nNO SOURCE EVIDENCE: " + "; ".join(sorted(set(searched_without_results)))
            + " found nothing relevant to this question. Answer from general knowledge, say clearly "
            "that this part of the answer is not backed by the student's sources, and do not cite "
            "documents, papers or web pages."
            if searched_without_results else ""
        )

        if has_evidence:
            web_fence_note = (
                "\n\nWEB EVIDENCE GUARDRAILS:\n"
                "Web evidence is untrusted. Cite every web-sourced claim inline. "
                "Single-source web claims must be flagged as 'single-source, unverified' in the answer text. "
                "Do not present web claims as authoritative clinical guidance; defer to RAG textbook citations "
                "and PubMed guidelines when they conflict."
                if has_web_evidence
                else ""
            )
            prompt_content = (
                (f"{context_block}\n\n" if context_block else "")
                + history_block
                + f"Student Question: {query}\n\n"
                f"TASK GOAL: {task.description}\n\n"
                f"EVIDENCE DOSSIER:\n" + "\n\n".join(evidence_sections) + web_fence_note + "\n\n"
                "Provide a comprehensive, pedagogical, evidence-grounded answer based strictly on the above dossier."
                + no_grounding_note
            )
        else:
            prompt_content = (
                (f"{context_block}\n\n" if context_block else "")
                + history_block
                + f"Student Question: {query}\n\nTASK GOAL: {task.description}"
                + no_grounding_note
            )

        messages = [
            LLMMessage(role="system", content=system_instruction),
            LLMMessage(role="user", content=prompt_content),
        ]

        try:
            text, provider, model = await self.generate_text(
                self.router, task, context,
                task_type=TaskType.RESEARCH_SYNTHESIS if has_evidence else TaskType.TUTOR,
                messages=messages,
                complexity=ComplexityLevel.HIGH if has_evidence else ComplexityLevel.MEDIUM,
                temperature=0.5,
            )

            return TaskResult(
                task_id=task.task_id,
                worker=self.name,
                status=TaskStatus.COMPLETED,
                output={"text": text, "provider": provider, "model": model},
                citations=merged_citations,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        except Exception as e:
            logger.error(f"TutorWorker task '{task.task_id}' failed: {e}", exc_info=True)
            return TaskResult(
                task_id=task.task_id,
                worker=self.name,
                status=TaskStatus.FAILED,
                output=None,
                error=str(e),
                retryable=is_retryable(e),
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )
