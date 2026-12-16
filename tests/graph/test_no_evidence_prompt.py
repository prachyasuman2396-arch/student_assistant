"""Phase 3.6: when retrieval finds nothing, the tutor must be told it has no grounding."""
from unittest.mock import AsyncMock, MagicMock

from app.graph.state import Task, TaskResult, TaskStatus
from app.graph.workers.tutor_worker import TutorWorker
from app.llm.schemas import LLMResponse, ProviderName


def _empty_rag():
    return TaskResult(task_id="T1", worker="rag", status=TaskStatus.COMPLETED,
                      output={"chunks": [], "text": "No matching textbook passages found."},
                      citations={"documents": []})


def _rag_with_chunk():
    return TaskResult(task_id="T1", worker="rag", status=TaskStatus.COMPLETED,
                      output={"chunks": [{"chunk_id": "c1"}], "text": "Source [endo.pdf, p.13, text]: pain lingers"},
                      citations={"documents": [{"chunk_id": "c1", "filename": "endo.pdf", "page_number": 13}]})


async def _prompt_for(upstream):
    router = MagicMock()
    router.execute_with_fallback = AsyncMock(
        return_value=LLMResponse(content="ok", provider=ProviderName.GROQ, model="m"))
    task = Task(task_id="T2", worker="tutor", description="Explain", expected_output="text", dependencies=["T1"])
    await TutorWorker(router=router).execute(task, {"query": "Why does pulpitis pain linger?",
                                                    "upstream_results": {"T1": upstream}})
    return "\n".join(m.content for m in router.execute_with_fallback.await_args.kwargs["messages"])


async def test_empty_retrieval_is_not_presented_as_a_dossier():
    prompt = await _prompt_for(_empty_rag())
    assert "based strictly on the above dossier" not in prompt
    assert "NO SOURCE EVIDENCE" in prompt and "searching the student's documents" in prompt


async def test_real_evidence_is_still_used_as_the_dossier():
    prompt = await _prompt_for(_rag_with_chunk())
    assert "EVIDENCE DOSSIER" in prompt and "pain lingers" in prompt and "NO SOURCE EVIDENCE" not in prompt
