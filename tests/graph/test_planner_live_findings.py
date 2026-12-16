"""Found by the first live eval recording (Phase 8):
1. Groq json_object mode does not enforce our schema; gpt-oss returned
   final_response_strategy='direct_answer' and the whole plan was discarded.
2. The planner did not know the student had uploaded documents, so 'in my notes'
   questions got no retrieval (and the fallback plan only looked for 'textbook'/'pdf')."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.graph.planner import PLANNER_JSON_SCHEMA, PlannerAgent
from app.llm.groq_client import GroqClient
from app.llm.schemas import LLMMessage, LLMResponse, ProviderName


def _router(content):
    r = MagicMock()
    r.execute_with_fallback = AsyncMock(return_value=LLMResponse(content=content, provider=ProviderName.GROQ, model="m"))
    return r


async def test_groq_enforces_a_real_json_schema_when_given_one():
    c = GroqClient(api_key="gsk_test")
    res = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
                          usage=SimpleNamespace(total_tokens=1, prompt_tokens=1, completion_tokens=0))
    api = MagicMock()
    api.chat.completions.create = AsyncMock(return_value=res)
    c._get_client = lambda: api  # type: ignore[method-assign]
    await c.generate([LLMMessage(role="user", content="x")], model="openai/gpt-oss-20b", json_schema=PLANNER_JSON_SCHEMA)
    fmt = api.chat.completions.create.await_args.kwargs["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["schema"] == PLANNER_JSON_SCHEMA
    await c.generate([LLMMessage(role="user", content="x")], model="openai/gpt-oss-20b", json_schema={"type": "object"})
    assert api.chat.completions.create.await_args.kwargs["response_format"] == {"type": "json_object"}


async def test_an_invalid_strategy_value_does_not_discard_a_good_plan():
    plan_json = {"objective": "Explain", "is_direct": False, "final_response_strategy": "direct_answer",
                 "tasks": [{"task_id": "T1", "worker": "rag", "description": "Find passages", "dependencies": []},
                           {"task_id": "T2", "worker": "tutor", "description": "Explain", "dependencies": ["T1"]}]}
    plan = await PlannerAgent(router=_router(json.dumps(plan_json))).generate_plan(query="Why does cold pain linger?")
    assert [t.worker for t in plan.tasks] == ["rag", "tutor"]


async def test_planner_is_told_which_documents_the_student_has():
    router = _router(json.dumps({"objective": "x", "tasks": [
        {"task_id": "T1", "worker": "rag", "description": "d", "dependencies": []},
        {"task_id": "T2", "worker": "tutor", "description": "d", "dependencies": ["T1"]}]}))
    await PlannerAgent(router=router).generate_plan(query="Why does cold pain linger?",
                                                    available_documents=["Endodontics Notes.pdf", "Perio.pdf"])
    prompt = "\n".join(m.content for m in router.execute_with_fallback.await_args.kwargs["messages"])
    assert "Endodontics Notes.pdf" in prompt and "has uploaded" in prompt


async def test_fallback_plan_retrieves_when_the_student_has_documents():
    plan = await PlannerAgent(router=_router("not json")).generate_plan(
        query="In my notes, why does cold pain linger?", available_documents=["endo.pdf"])
    assert "rag" in [t.worker for t in plan.tasks]
    plan2 = await PlannerAgent(router=_router("not json")).generate_plan(query="Why does cold pain linger?")
    assert "rag" not in [t.worker for t in plan2.tasks]  # no documents: nothing to retrieve
