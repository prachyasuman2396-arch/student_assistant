"""Phase 7.2: probes, structured logs, spans on every node/worker/LLM call, and metrics."""
import io
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.core import telemetry
from app.core.budget import request_budget
from app.core.config import settings
from app.llm.router import LLMRouter
from app.llm.schemas import LLMMessage, LLMResponse, ProviderName, TaskType
from app.main import app


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with patch.object(telemetry, "_tracer", provider.get_tracer("test")):
        yield exporter


async def _get(path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        return await c.get(path)


# ---------------------------------------------------------------- probes ----
async def test_liveness_needs_nothing():
    res = await _get("/live")
    assert res.status_code == 200 and res.json() == {"status": "alive"}


async def test_readiness_reports_each_dependency_and_503s_when_one_fails():
    ok = AsyncMock(return_value=None)
    with patch.multiple("app.api.v1.health", check_database=ok, check_redis=AsyncMock(side_effect=ConnectionError("down")),
                        check_checkpointer=ok), \
         patch("app.api.v1.health.model_status", return_value={"ready": True}):
        app.state.graph_runtime = MagicMock()
        try:
            res = await _get("/ready")
        finally:
            app.state.graph_runtime = None
    body = res.json()
    assert res.status_code == 503 and body["ready"] is False
    assert body["checks"]["database"] == "ok" and body["checks"]["redis"].startswith("error")
    assert body["checks"]["models"] == "ok" and body["checks"]["graph_runtime"] == "ok"


async def test_readiness_ok_when_everything_is_up():
    ok = AsyncMock(return_value=None)
    with patch.multiple("app.api.v1.health", check_database=ok, check_redis=ok, check_checkpointer=ok), \
         patch("app.api.v1.health.model_status", return_value={"ready": True}):
        app.state.graph_runtime = MagicMock()
        try:
            res = await _get("/ready")
        finally:
            app.state.graph_runtime = None
    assert res.status_code == 200 and res.json()["ready"] is True


# ------------------------------------------------------------------ logs ----
def test_json_logs_carry_request_user_hash_and_trace_ids(spans):
    from app.core.logging import JsonFormatter, SafeLogFilter
    from app.core.request_context import set_log_user, request_id_var

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(SafeLogFilter())
    log = logging.getLogger("test.json")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    rid = request_id_var.set("req-123")
    set_log_user("user-secret-id")
    try:
        with telemetry.span("unit.test"):
            log.info("hello api_key=sk-live-123")
    finally:
        request_id_var.reset(rid)
        set_log_user(None)
    rec = json.loads(stream.getvalue())
    assert rec["message"] == "hello api_key=***MASKED***" and rec["level"] == "INFO"
    assert rec["request_id"] == "req-123"
    assert rec["user"] and rec["user"] != "user-secret-id" and "user-secret-id" not in stream.getvalue()
    assert len(rec["trace_id"]) == 32 and len(rec["span_id"]) == 16


# ----------------------------------------------------------- LLM tracing ----
def _client(provider, response=None, error=None):
    c = MagicMock()
    c.provider_name = provider
    c.generate = AsyncMock(return_value=response, side_effect=error)
    return c


async def test_llm_call_span_has_provider_model_tokens_cost_and_fallback(spans, monkeypatch):
    monkeypatch.setattr(settings, "LLM_PRICING_JSON", json.dumps({"gemini-x": [1.0, 2.0]}))
    telemetry.reset_pricing_cache()

    class Down(Exception):
        status_code = 503

    ok = LLMResponse(content="hi", provider=ProviderName.GEMINI, model="gemini-x", tokens_used=3000,
                     prompt_tokens=2000, completion_tokens=1000)
    router = LLMRouter(groq_client=_client(ProviderName.GROQ, error=Down("503")),
                       gemini_client=_client(ProviderName.GEMINI, response=ok))
    before = telemetry.metric_value("llm_fallbacks_total")
    with request_budget() as budget:
        await router.execute_with_fallback(task_type=TaskType.CLASSIFICATION,
                                           messages=[LLMMessage(role="user", content="x")])
    span = next(s for s in spans.get_finished_spans() if s.name == "llm.call")
    attrs = dict(span.attributes)
    assert attrs["llm.provider"] == "gemini" and attrs["llm.model"] == "gemini-x"
    assert attrs["llm.tokens.prompt"] == 2000 and attrs["llm.tokens.completion"] == 1000
    assert attrs["llm.cost_usd"] == pytest.approx(0.004)  # 2000*1/1e6 + 1000*2/1e6
    assert attrs["llm.fallback"] is True
    assert budget.cost_usd == pytest.approx(0.004)
    assert telemetry.metric_value("llm_fallbacks_total") == before + 1


async def test_unpriced_models_report_tokens_and_zero_cost(spans, monkeypatch):
    monkeypatch.setattr(settings, "LLM_PRICING_JSON", "{}")
    telemetry.reset_pricing_cache()
    ok = LLMResponse(content="hi", provider=ProviderName.GROQ, model="openai/gpt-oss-20b", tokens_used=10)
    router = LLMRouter(groq_client=_client(ProviderName.GROQ, response=ok), gemini_client=_client(ProviderName.GEMINI))
    await router.execute_with_fallback(task_type=TaskType.CLASSIFICATION, messages=[LLMMessage(role="user", content="x")])
    attrs = dict(next(s for s in spans.get_finished_spans() if s.name == "llm.call").attributes)
    assert attrs["llm.tokens.total"] == 10 and attrs["llm.cost_usd"] == 0.0 and attrs["llm.priced"] is False


# ----------------------------------------------- graph and worker spans ----
async def test_every_graph_node_worker_and_llm_call_is_a_span(spans):
    from app.graph.workflow import create_study_graph
    from tests.test_streaming import make_runtime

    runtime = make_runtime()
    await create_study_graph(runtime.nodes).ainvoke({"messages": [{"role": "user", "content": "Explain caries"}],
                                                     "user_id": "", "conversation_id": "c", "turn_id": "t"})
    names = [s.name for s in spans.get_finished_spans()]
    for node in ("memory_retrieval", "planner", "plan_validator", "orchestrator", "result_aggregator"):
        assert f"graph.node.{node}" in names
    assert "worker.tutor" in names
    worker = next(s for s in spans.get_finished_spans() if s.name == "worker.tutor")
    assert worker.attributes["task.status"] == "completed"


# --------------------------------------------------------------- metrics ----
async def test_metrics_endpoint_exposes_the_operational_metrics():
    telemetry.record_answer("evidence_limited")
    telemetry.record_retrieval(hit=False)
    res = await _get("/metrics")
    text = res.text
    assert res.status_code == 200
    for name in ("http_request_duration_seconds", "llm_requests_total", "llm_fallbacks_total", "llm_tokens_total",
                 "llm_cost_usd_total", "retrieval_requests_total", "chat_answers_total", "chat_turn_cost_usd",
                 "chat_turn_duration_seconds"):
        assert name in text, name
    assert 'chat_answers_total{outcome="evidence_limited"}' in text
    assert 'retrieval_requests_total{outcome="empty"}' in text


@pytest.mark.parametrize("final,expected", [
    ({"citations": {"documents": [{"filename": "a"}]}, "task_results": [{"worker": "rag"}]}, "grounded"),
    ({"citations": {}, "task_results": [{"worker": "rag", "status": "completed"}]}, "evidence_limited"),
    ({"citations": {}, "task_results": [{"worker": "tutor", "status": "completed"}]}, "ungrounded"),
    ({"citations": {}, "task_results": [{"worker": "tutor", "status": "failed"}], "final_answer": "Sorry, I couldn't finish"},
     "failed"),
])
def test_answer_outcome_classification(final, expected):
    assert telemetry.classify_answer(final) == expected


def test_answer_outcome_uses_real_task_status_values():
    """Regression (found by the Phase 8 eval): statuses are TaskStatus enums, and
    str(TaskStatus.COMPLETED) is 'TaskStatus.COMPLETED', so un-cited answers were all 'failed'."""
    from app.graph.state import TaskResult, TaskStatus

    results = [TaskResult(task_id="T1", worker="rag", status=TaskStatus.COMPLETED, output={"chunks": []}).model_dump(),
               TaskResult(task_id="T2", worker="tutor", status=TaskStatus.COMPLETED, output={"text": "x"}).model_dump()]
    assert telemetry.classify_answer({"citations": {}, "task_results": results}) == "evidence_limited"
