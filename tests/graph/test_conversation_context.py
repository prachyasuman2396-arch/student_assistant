"""Phase 2.5: follow-ups become standalone queries; planner and workers see a budgeted history."""
import json
from unittest.mock import AsyncMock, MagicMock

from app.core.budget import estimate_tokens
from app.graph.history import build_history_context
from app.graph.nodes import DentalGraphNodes
from app.graph.workflow import create_study_graph
from app.llm.schemas import LLMResponse, ProviderName

HISTORY = [
    {"role": "user", "content": "Explain irreversible pulpitis."},
    {"role": "assistant", "content": "Irreversible pulpitis is pulp inflammation that cannot heal; pain lingers."},
]


def _resp(content):
    return LLMResponse(content=content, provider=ProviderName.GROQ, model="m")


def _router(prompts):
    router = MagicMock()

    async def execute(**kwargs):
        text = "\n".join(m.content for m in kwargs["messages"])
        if "query pre-processor" in text:
            prompts["rewrite"] = text
            return _resp(json.dumps({"standalone_query": "Make MCQs on irreversible pulpitis",
                                     "retrieval_needed": False, "intent": "study_tools"}))
        if "AI Study Architect" in text:
            prompts["planner"] = text
            return _resp("not a plan")  # forces the heuristic plan, built from the standalone query
        if "MCQ" in text:
            prompts["mcq"] = text
            return _resp(json.dumps([{"question": "Q?", "options": ["a", "b"], "correct_answer": "a"}]))
        prompts["tutor"] = text
        return _resp("Tutor answer.")

    router.execute_with_fallback = AsyncMock(side_effect=execute)

    async def stream(**kwargs):
        res = await execute(**kwargs)
        yield {"token": res.content, "provider": "groq", "model": "m"}

    router.stream_with_fallback = stream
    return router


async def test_follow_up_is_resolved_before_planning_and_generation():
    prompts = {}
    nodes = DentalGraphNodes(router=_router(prompts), research_service=MagicMock())
    final = await create_study_graph(nodes).ainvoke({
        "messages": [*HISTORY, {"role": "user", "content": "make MCQs on that"}],
        "user_id": "u-1", "conversation_id": "c-1", "turn_id": "t-2",
    })
    assert final["standalone_query"] == "Make MCQs on irreversible pulpitis"
    assert "irreversible pulpitis" in prompts["rewrite"]
    assert "Make MCQs on irreversible pulpitis" in prompts["planner"]
    assert "conversation_history" in prompts["planner"]  # history goes to the planner, fenced
    assert [t["worker"] for t in final["plan"]["tasks"]] == ["mcq"]
    assert "irreversible pulpitis" in prompts["mcq"]


async def test_first_message_is_not_rewritten():
    prompts = {}
    nodes = DentalGraphNodes(router=_router(prompts), research_service=MagicMock())
    final = await create_study_graph(nodes).ainvoke({
        "messages": [{"role": "user", "content": "Explain dental caries"}],
        "user_id": "u-1", "conversation_id": "c-1", "turn_id": "t-1",
    })
    assert "rewrite" not in prompts and final["standalone_query"] == "Explain dental caries"


async def test_tutor_sees_the_conversation_history():
    prompts = {}
    nodes = DentalGraphNodes(router=_router(prompts), research_service=MagicMock())
    await create_study_graph(nodes).ainvoke({
        "messages": [*HISTORY, {"role": "user", "content": "Why does the pain linger in pulpitis?"}],
        "user_id": "u-1", "conversation_id": "c-1", "turn_id": "t-3",
    })
    assert "pain lingers" in prompts["tutor"] and "conversation_history" in prompts["tutor"]


def test_history_context_fits_the_token_budget_and_keeps_recent_turns():
    long = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "x" * 1200}
            for i in range(40)]
    text = build_history_context(long, max_tokens=800)
    assert estimate_tokens(text) <= 800
    assert "turn 39" in text            # newest turn kept
    assert "Earlier in this conversation" in text  # older turns summarized, not silently dropped
    assert build_history_context([], max_tokens=800) == ""


async def test_follow_up_detection_matches_whole_words_only():
    from app.rag.query_analysis import QueryAnalyzer

    router = MagicMock()
    router.execute_with_fallback = AsyncMock(side_effect=AssertionError("no rewrite expected"))
    analysis = await QueryAnalyzer(router=router).analyze_and_rewrite(
        "Why does the pain linger in pulpitis cases?", conversation_history=HISTORY)
    assert analysis.standalone_query == "Why does the pain linger in pulpitis cases?"
    router.execute_with_fallback.assert_not_called()
