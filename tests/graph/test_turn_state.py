"""Phase 2.2 / 2.3: invalid plans never execute, and nothing leaks from one turn to the next."""
import json
import uuid
from unittest.mock import AsyncMock, MagicMock

from langgraph.checkpoint.memory import MemorySaver

from app.graph.metrics import GRAPH_METRICS
from app.graph.nodes import DentalGraphNodes
from app.graph.workflow import create_study_graph
from app.llm.schemas import LLMResponse, ProviderName

MCQ_JSON = json.dumps([{
    "question": "TURN-ONE-MCQ: hallmark of irreversible pulpitis?",
    "options": ["Lingering pain", "Mobility", "Fistula", "None"],
    "correct_answer": "Lingering pain",
    "explanation": "Lingering thermal pain.",
}])


def _plan(*tasks):
    return json.dumps({"objective": "x", "is_direct": False, "final_response_strategy": "synthesize",
                       "tasks": list(tasks)})


def _task(tid, worker, deps=(), desc="do it"):
    return {"task_id": tid, "worker": worker, "description": desc, "dependencies": list(deps),
            "expected_output": "out", "input_mapping": {"query": "pulpitis"}}


def _resp(content):
    return LLMResponse(content=content, provider=ProviderName.GROQ, model="test-model")


def _router(planner_outputs):
    """planner_outputs: list consumed in order by planner calls; other calls get canned text."""
    queue = list(planner_outputs)
    router = MagicMock()

    async def execute(**kwargs):
        prompt = str(kwargs.get("messages"))
        if "AI Study Architect" in prompt:
            return _resp(queue.pop(0) if len(queue) > 1 else queue[0])
        if "MCQ" in prompt or "multiple-choice" in prompt.lower():
            return _resp(MCQ_JSON)
        return _resp("Tutor explanation of pulpitis.")

    router.execute_with_fallback = AsyncMock(side_effect=execute)

    async def stream(**kwargs):
        res = await execute(**kwargs)
        yield {"token": res.content, "provider": "groq", "model": "test-model"}

    router.stream_with_fallback = stream
    return router


def _state(text, turn=None, conversation="conv-1"):
    return {"messages": [{"role": "user", "content": text}], "user_id": "u-1",
            "conversation_id": conversation, "turn_id": turn or uuid.uuid4().hex}


async def test_cyclic_plan_is_never_executed_after_revisions_are_exhausted():
    cyclic = _plan(_task("T1", "tutor", ["T2"], "CYCLIC-A"), _task("T2", "tutor", ["T1"], "CYCLIC-B"))
    nodes = DentalGraphNodes(router=_router([cyclic]), research_service=MagicMock())
    executed = []
    real_execute = nodes.workers["tutor"].execute

    async def spy(task, context):
        executed.append(task.description)
        return await real_execute(task, context)

    nodes.workers["tutor"].execute = spy
    before = GRAPH_METRICS.plan_fallbacks
    final = await create_study_graph(nodes).ainvoke(_state("What is pulpitis?"))

    assert executed and not any(d.startswith("CYCLIC") for d in executed)
    assert final["plan_is_valid"] is True and final["plan_fallback_used"] is True
    assert {t["description"] for t in final["plan"]["tasks"]}.isdisjoint({"CYCLIC-A", "CYCLIC-B"})
    assert GRAPH_METRICS.plan_fallbacks == before + 1


async def test_orchestrator_refuses_a_plan_that_fails_validation():
    """Defense in depth: even if state claims the plan is valid, the orchestrator re-validates."""
    nodes = DentalGraphNodes(router=_router([_plan(_task("T1", "tutor"))]), research_service=MagicMock())
    executed = []
    real_execute = nodes.workers["tutor"].execute

    async def spy(task, context):
        executed.append(task.description)
        return await real_execute(task, context)

    nodes.workers["tutor"].execute = spy
    cyclic = json.loads(_plan(_task("T1", "tutor", ["T2"], "CYCLIC-A"), _task("T2", "tutor", ["T1"], "CYCLIC-B")))
    await nodes.orchestrate_tasks({**_state("What is pulpitis?"), "plan": cyclic, "plan_is_valid": True})
    assert executed and not any(d.startswith("CYCLIC") for d in executed)


async def test_second_turn_does_not_contain_first_turn_mcqs():
    mcq_plan = _plan(_task("T1", "mcq", desc="make MCQs"))
    tutor_plan = _plan(_task("T1", "tutor", desc="explain"))
    nodes = DentalGraphNodes(router=_router([mcq_plan, tutor_plan]), research_service=MagicMock())
    graph = create_study_graph(nodes, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "conv-1"}}

    first = await graph.ainvoke(_state("Make MCQs on pulpitis"), config=config)
    assert "TURN-ONE-MCQ" in first["final_answer"] and first["study_artifacts"]

    second = await graph.ainvoke(_state("Now explain pulpitis"), config=config)
    assert "TURN-ONE-MCQ" not in second["final_answer"]
    assert second["study_artifacts"] == []
    assert [r["worker"] for r in second["task_results"]] == ["tutor"]
    assert second["completed_task_ids"] == ["T1"] and second["failed_task_ids"] == []


async def test_profile_is_reloaded_from_the_database_every_turn():
    profiles = [{"preferred_name": "Ana"}, {"preferred_name": "Bea"}]
    memory_service = MagicMock()
    memory_service.trim_messages = lambda messages, max_messages=12: messages
    memory_service.retrieve_memories_for_query = AsyncMock(
        side_effect=[{"profile": profiles[0]}, {"profile": profiles[1]}])
    memory_service.extract_and_update_memories = AsyncMock(return_value={})
    memory_service.episodic_repo = None
    nodes = DentalGraphNodes(router=_router([_plan(_task("T1", "tutor"))]), research_service=MagicMock(),
                             memory_service=memory_service)
    graph = create_study_graph(nodes, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "conv-2"}}

    await graph.ainvoke(_state("hi there tutor", conversation="conv-2"), config=config)
    second = await graph.ainvoke(_state("explain caries", conversation="conv-2"), config=config)
    assert second["profile"] == {"preferred_name": "Bea"}
