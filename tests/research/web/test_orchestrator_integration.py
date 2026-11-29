import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.graph.nodes import DentalGraphNodes
from app.graph.planner import PlannerAgent
from app.graph.state import ExecutionPlan, Task, TaskResult, TaskStatus
from app.graph.validator import PlanValidator
from app.graph.workers.tutor_worker import TutorWorker
from app.llm.schemas import LLMResponse, ProviderName
from app.research.web.worker import WebWorker


def _make_mock_router(plan_payload: dict | None = None, answer_text: str = "Synthesized answer."):
    router = MagicMock()

    async def _generate(messages, task_type=None, complexity=None, **kwargs):
        system_msg = messages[0].content if messages else ""
        if "Study Architect and Planner" in system_msg and plan_payload is not None:
            return LLMResponse(
                content=json.dumps(plan_payload),
                model="mock-planner",
                provider=ProviderName.GROQ,
            )
        return LLMResponse(
            content=answer_text,
            model="mock-tutor",
            provider=ProviderName.GROQ,
        )

    router.execute_with_fallback = AsyncMock(side_effect=_generate)
    return router


@pytest.mark.asyncio
async def test_planner_includes_web_for_latest_ada_guidelines():
    plan_payload = {
        "objective": "Fetch latest ADA guidelines and synthesize",
        "is_direct": False,
        "final_response_strategy": "synthesize",
        "tasks": [
            {
                "task_id": "T1",
                "worker": "web",
                "description": "Search ADA guidelines",
                "dependencies": [],
                "expected_output": "Web evidence cards",
                "input_mapping": {"query": "latest ADA guidelines"},
            },
            {
                "task_id": "T2",
                "worker": "research",
                "description": "Search PubMed trials",
                "dependencies": [],
                "expected_output": "PubMed papers",
                "input_mapping": {"query": "ADA guidelines"},
            },
            {
                "task_id": "T3",
                "worker": "tutor",
                "description": "Synthesize findings",
                "dependencies": ["T1", "T2"],
                "expected_output": "Final explanation",
                "input_mapping": {},
            },
        ],
    }
    planner = PlannerAgent(router=_make_mock_router(plan_payload))
    plan = await planner.generate_plan("What are the latest ADA guidelines on antibiotic prophylaxis?")

    workers = [t.worker for t in plan.tasks]
    assert "web" in workers
    assert "research" in workers
    # Both T1 and T2 have no dependencies, so Orchestrator runs them in parallel
    t1 = next(t for t in plan.tasks if t.worker == "web")
    t2 = next(t for t in plan.tasks if t.worker == "research")
    assert t1.dependencies == []
    assert t2.dependencies == []

    is_valid, err = PlanValidator().validate(plan)
    assert is_valid is True, err


@pytest.mark.asyncio
async def test_planner_excludes_web_for_concept_explanation_and_mcq():
    concept_plan = {
        "objective": "Explain pulp biology",
        "is_direct": True,
        "final_response_strategy": "direct",
        "tasks": [
            {
                "task_id": "T1",
                "worker": "tutor",
                "description": "Explain pulp biology",
                "dependencies": [],
                "expected_output": "Clear explanation",
                "input_mapping": {"query": "explain pulp biology"},
            }
        ],
    }
    planner = PlannerAgent(router=_make_mock_router(concept_plan))
    plan = await planner.generate_plan("explain pulp biology")
    assert "web" not in [t.worker for t in plan.tasks]

    mcq_plan = {
        "objective": "Generate MCQs",
        "is_direct": False,
        "final_response_strategy": "mcq",
        "tasks": [
            {
                "task_id": "T1",
                "worker": "mcq",
                "description": "Generate 5 MCQs on pulpitis",
                "dependencies": [],
                "expected_output": "5 MCQs",
                "input_mapping": {"topic": "pulpitis", "num_questions": 5},
            }
        ],
    }
    planner_mcq = PlannerAgent(router=_make_mock_router(mcq_plan))
    plan_mcq = await planner_mcq.generate_plan("generate 5 MCQs on pulpitis")
    assert "web" not in [t.worker for t in plan_mcq.tasks]


def test_plan_validator_rejects_empty_web_sub_queries():
    bad_plan = ExecutionPlan(
        objective="Bad web task",
        tasks=[
            Task(
                task_id="T1",
                worker="web",
                description="Search web",
                dependencies=[],
                expected_output="Web evidence cards",
                input_mapping={"sub_queries": []},
            )
        ],
    )
    is_valid, err = PlanValidator().validate(bad_plan)
    assert is_valid is False
    assert "sub_queries" in (err or "")


def test_dental_graph_nodes_registers_web_worker():
    nodes = DentalGraphNodes(router=_make_mock_router())
    assert "web" in nodes.workers
    assert isinstance(nodes.workers["web"], WebWorker)


@pytest.mark.asyncio
async def test_tutor_worker_fences_untrusted_web_evidence_and_flags_single_source():
    captured_messages = []

    async def _capture_generate(messages, **kwargs):
        captured_messages.extend(messages)
        return LLMResponse(content="Based on ADA guidelines...", model="mock", provider=ProviderName.GROQ)

    router = MagicMock()
    router.execute_with_fallback = AsyncMock(side_effect=_capture_generate)
    tutor = TutorWorker(router=router)

    web_result = TaskResult(
        task_id="T1",
        worker="web",
        status=TaskStatus.COMPLETED,
        output={
            "text": (
                "<untrusted_web_evidence>\n"
                "- [single-source, unverified] Amoxicillin prophylaxis is limited to high-risk cardiac conditions. "
                '(Quote: "Prophylaxis is reasonable only for highest-risk patients.") '
                "[American Dental Association, https://www.ada.org/guidelines/prophylaxis, retrieved 2026-11-20]\n"
                "</untrusted_web_evidence>"
            ),
            "cards": [
                {
                    "claim": "Amoxicillin prophylaxis is limited to high-risk cardiac conditions.",
                    "supporting_quote": "Prophylaxis is reasonable only for highest-risk patients.",
                    "source_url": "https://www.ada.org/guidelines/prophylaxis",
                    "source_publisher": "American Dental Association",
                    "retrieved_at": "2026-11-20T00:00:00+00:00",
                    "corroborated": False,
                    "confidence": 0.9,
                }
            ],
        },
        citations={
            "web_sources": [
                {
                    "publisher": "American Dental Association",
                    "url": "https://www.ada.org/guidelines/prophylaxis",
                    "corroborated": False,
                }
            ]
        },
    )

    task = Task(
        task_id="T2",
        worker="tutor",
        description="Explain ADA prophylaxis",
        dependencies=["T1"],
        expected_output="Clinical explanation",
    )
    res = await tutor.execute(
        task,
        {
            "query": "What are the latest ADA guidelines?",
            "upstream_results": {"T1": web_result},
        },
    )

    assert res.status == TaskStatus.COMPLETED
    prompt_blob = "\n".join(m.content for m in captured_messages)
    assert "<untrusted_web_evidence>" in prompt_blob
    assert "</untrusted_web_evidence>" in prompt_blob
    assert "single-source, unverified" in prompt_blob
