"""Phase 2.8: structured planner output, room for 10-task plans, document_id never from the LLM."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.graph.planner import PLANNER_SYSTEM_PROMPT, PlannerAgent
from app.graph.state import Task
from app.graph.validator import REGISTERED_WORKERS
from app.graph.workers.rag_worker import RAGWorker
from app.llm.gemini_client import GeminiClient
from app.llm.groq_client import GroqClient
from app.llm.schemas import LLMMessage, LLMResponse, ProviderName


def _router(content):
    router = MagicMock()
    router.execute_with_fallback = AsyncMock(
        return_value=LLMResponse(content=content, provider=ProviderName.GROQ, model="m"))
    return router


def _plan_json(n, document_id=None):
    tasks = []
    for i in range(1, n + 1):
        mapping = {"query": f"q{i}"}
        if document_id:
            mapping["document_id"] = document_id
        tasks.append({"task_id": f"T{i}", "worker": "rag" if i == 1 else "tutor", "description": f"step {i}",
                      "dependencies": [f"T{i-1}"] if i > 1 else [], "expected_output": "x",
                      "input_mapping": mapping})
    return json.dumps({"objective": "o", "is_direct": False, "final_response_strategy": "synthesize",
                       "tasks": tasks})


async def test_planner_requests_structured_json_with_enough_tokens():
    router = _router(_plan_json(2))
    await PlannerAgent(router=router).generate_plan("Explain pulpitis with research")
    kwargs = router.execute_with_fallback.call_args.kwargs
    schema = kwargs["json_schema"]
    worker_enum = schema["$defs"]["PlannedTask"]["properties"]["worker"]["enum"]
    assert set(worker_enum) == REGISTERED_WORKERS and "web" in worker_enum
    assert kwargs["max_tokens"] >= 2000


def test_prompt_schema_lists_web_worker():
    schema_line = [ln for ln in PLANNER_SYSTEM_PROMPT.splitlines() if '"worker":' in ln][0]
    assert '"web"' in schema_line


async def test_ten_task_plan_is_parsed():
    plan = await PlannerAgent(router=_router(_plan_json(10))).generate_plan("Big compound request about caries")
    assert len(plan.tasks) == 10 and plan.tasks[-1].dependencies == ["T9"]


async def test_llm_document_id_is_replaced_by_the_request_document():
    planner = PlannerAgent(router=_router(_plan_json(2, document_id="someone-elses-doc")))
    plan = await planner.generate_plan("Use my textbook on pulpitis", document_id="my-doc")
    assert {t.input_mapping.get("document_id") for t in plan.tasks} == {"my-doc"}

    planner = PlannerAgent(router=_router(_plan_json(2, document_id="someone-elses-doc")))
    plan = await planner.generate_plan("Explain pulpitis in my notes")
    assert all("document_id" not in t.input_mapping for t in plan.tasks)


async def test_non_json_output_falls_back_to_heuristic_plan():
    plan = await PlannerAgent(router=_router("```json\nnot json\n```")).generate_plan("Make MCQs on caries")
    assert [t.worker for t in plan.tasks] == ["mcq"]


async def test_rag_worker_ignores_task_level_document_id():
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=[])
    worker = RAGWorker(retriever_factory=lambda: retriever)
    task = Task(task_id="T1", worker="rag", description="d", expected_output="x",
                input_mapping={"query": "q", "document_id": "someone-elses-doc"})
    await worker.execute(task, {"user_id": "u-1", "document_id": None})
    for call in retriever.retrieve.call_args_list:
        assert call.kwargs.get("document_id") is None


async def test_groq_client_uses_json_mode_when_schema_given():
    client = GroqClient(api_key="k")
    create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")], usage=None))
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    await client.generate([LLMMessage(role="user", content="x")], json_schema={"type": "object"})
    assert create.call_args.kwargs["response_format"] == {"type": "json_object"}


async def test_gemini_client_sets_json_schema():
    client = GeminiClient(api_key="k")
    generate = AsyncMock(return_value=SimpleNamespace(text="{}", usage_metadata=None))
    client._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    await client.generate([LLMMessage(role="user", content="x")], json_schema=schema)
    config = generate.call_args.kwargs["config"]
    assert config.response_mime_type == "application/json" and config.response_json_schema == schema
