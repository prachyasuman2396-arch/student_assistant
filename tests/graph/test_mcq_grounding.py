"""Found live: asked for 3 MCQs from the notes, the worker wrote 5 and added facts that were
not in the retrieved passages (judge: unsupported claims)."""
import json
from unittest.mock import AsyncMock, MagicMock

from app.graph.state import Task, TaskResult, TaskStatus
from app.graph.workers.mcq_worker import MCQWorker
from app.llm.schemas import LLMResponse, ProviderName


async def test_count_in_the_question_and_grounding_in_the_passages():
    router = MagicMock()
    router.execute_with_fallback = AsyncMock(return_value=LLMResponse(
        content=json.dumps([{"question": "Q", "options": ["a", "b"], "correct_answer": "a"}]),
        provider=ProviderName.GROQ, model="m"))
    rag = TaskResult(task_id="T1", worker="rag", status=TaskStatus.COMPLETED,
                     output={"chunks": [{"chunk_id": "c"}], "text": "Source [endo.pdf, p.13]: pain lingers >30 s"})
    task = Task(task_id="T2", worker="mcq", description="MCQs", expected_output="mcqs", dependencies=["T1"],
                input_mapping={"query": "Make 3 MCQs on irreversible pulpitis from my notes"})
    await MCQWorker(router=router).execute(task, {"upstream_results": {"T1": rag}, "user_id": ""})
    prompt = router.execute_with_fallback.await_args.kwargs["messages"][-1].content
    assert "Generate 3 " in prompt
    assert "only facts stated in the reference material" in prompt


async def test_flashcards_follow_the_same_rules():
    from app.graph.workers.flashcard_worker import FlashcardWorker

    router = MagicMock()
    router.execute_with_fallback = AsyncMock(return_value=LLMResponse(
        content=json.dumps([{"question": "Q", "answer": "A"}]), provider=ProviderName.GROQ, model="m"))
    rag = TaskResult(task_id="T1", worker="rag", status=TaskStatus.COMPLETED,
                     output={"chunks": [{"chunk_id": "c"}], "text": "Source [endo.pdf, p.23]: EDTA chelates"})
    task = Task(task_id="T2", worker="flashcard", description="cards", expected_output="cards", dependencies=["T1"],
                input_mapping={"query": "Create 4 flashcards on irrigants from my notes"})
    await FlashcardWorker(router=router).execute(task, {"upstream_results": {"T1": rag}, "user_id": ""})
    prompt = router.execute_with_fallback.await_args.kwargs["messages"][-1].content
    assert "Generate 4 " in prompt and "Use only facts stated in the reference material" in prompt
