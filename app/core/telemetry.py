"""Tracing and metrics (Phase 7.2).

Tracing: OpenTelemetry spans for every HTTP request, graph node, worker task and LLM call
(provider, model, tokens, cost, fallback). Exported over OTLP/HTTP when
OTEL_EXPORTER_OTLP_ENDPOINT is set; otherwise spans still exist locally so logs carry trace ids.
LangSmith tracing (app.core.observability.traceable) is unchanged and independent.

Metrics: Prometheus, served at /metrics. Under gunicorn set PROMETHEUS_MULTIPROC_DIR (the
gunicorn config does) so all workers' values are aggregated.
"""
import json
import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)

from app.core.config import settings
from app.core.logging import logger

_tracer = trace.get_tracer("student_assistant")

# ------------------------------------------------------------------------------- metrics ----
HTTP_LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["method", "route", "status"],
                         buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120))
CHAT_TURN_LATENCY = Histogram("chat_turn_duration_seconds", "Chat turn latency (until the answer is complete)",
                              ["stream"], buckets=(0.5, 1, 2.5, 5, 10, 20, 40, 60, 90, 120))
CHAT_TURN_COST = Histogram("chat_turn_cost_usd", "LLM cost per chat turn (priced models only)",
                           buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25))
CHAT_ANSWERS = Counter("chat_answers", "Chat answers by outcome", ["outcome"])
LLM_REQUESTS = Counter("llm_requests", "LLM calls", ["provider", "model", "outcome"])
LLM_FALLBACKS = Counter("llm_fallbacks", "LLM calls answered by the fallback provider")
LLM_TOKENS = Counter("llm_tokens", "LLM tokens", ["provider", "model", "kind"])
LLM_COST = Counter("llm_cost_usd", "LLM cost in USD (priced models only)", ["provider", "model"])
LLM_LATENCY = Histogram("llm_call_duration_seconds", "LLM call latency", ["provider", "model"],
                        buckets=(0.25, 0.5, 1, 2, 4, 8, 15, 30, 60))
RETRIEVAL = Counter("retrieval_requests", "Document retrieval calls by outcome", ["outcome"])

ANSWER_OUTCOMES = ("grounded", "evidence_limited", "ungrounded", "failed", "refused", "cancelled")
EVIDENCE_WORKERS = ("rag", "research", "web")


def metrics_response() -> Tuple[bytes, str]:
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def metric_value(name: str, labels: Optional[Dict[str, str]] = None) -> float:
    """Current value of a counter sample in this process (tests and debugging)."""
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def record_answer(outcome: str) -> None:
    CHAT_ANSWERS.labels(outcome=outcome if outcome in ANSWER_OUTCOMES else "ungrounded").inc()


def record_retrieval(hit: bool) -> None:
    RETRIEVAL.labels(outcome="hit" if hit else "empty").inc()


def classify_answer(final_state: Mapping[str, Any]) -> str:
    """grounded: cites sources. evidence_limited: searched but found nothing usable (the answer
    carries the evidence note). failed: no task completed. ungrounded: no search was planned."""
    citations = final_state.get("citations") or {}
    if any(citations.get(k) for k in ("documents", "research_papers", "web_sources")):
        return "grounded"
    results = final_state.get("task_results") or []
    completed = [r for r in results if str(getattr(r.get("status"), "value", r.get("status"))).lower() == "completed"]
    if results and not completed:
        return "failed"
    if any(r.get("worker") in EVIDENCE_WORKERS for r in completed):
        return "evidence_limited"
    return "ungrounded"


# ------------------------------------------------------------------------------- pricing ----
@lru_cache(maxsize=1)
def _pricing() -> Dict[str, Tuple[float, float]]:
    try:
        raw = json.loads(settings.LLM_PRICING_JSON or "{}")
        return {str(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
    except (ValueError, TypeError, IndexError) as e:
        logger.error(f"LLM_PRICING_JSON is invalid ({e!r}); costs will be reported as 0.")
        return {}


def reset_pricing_cache() -> None:
    _pricing.cache_clear()


def llm_cost(model: str, prompt_tokens: Optional[int], completion_tokens: Optional[int],
             total_tokens: Optional[int]) -> Tuple[float, bool, bool]:
    """(USD, priced, estimated). Prices are USD per 1M tokens (input, output). Without a
    prompt/completion split the blended price is used and the cost is marked estimated."""
    price = _pricing().get(model)
    if price is None:
        return 0.0, False, False
    if prompt_tokens is not None and completion_tokens is not None:
        return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1e6, True, False
    return (total_tokens or 0) * (price[0] + price[1]) / 2 / 1e6, True, True


def record_llm_call(span: Any, provider: str, model: str, prompt_tokens: Optional[int],
                    completion_tokens: Optional[int], total_tokens: Optional[int], fallback: bool,
                    latency_s: float) -> float:
    """Attributes on the llm.call span plus metrics; returns the cost charged."""
    total = total_tokens if total_tokens is not None else (prompt_tokens or 0) + (completion_tokens or 0)
    cost, priced, estimated = llm_cost(model, prompt_tokens, completion_tokens, total)
    attrs: Dict[str, Any] = {"llm.provider": provider, "llm.model": model, "llm.tokens.total": int(total or 0),
                             "llm.cost_usd": round(cost, 8), "llm.priced": priced, "llm.cost_estimated": estimated,
                             "llm.fallback": fallback}
    if prompt_tokens is not None:
        attrs["llm.tokens.prompt"] = int(prompt_tokens)
    if completion_tokens is not None:
        attrs["llm.tokens.completion"] = int(completion_tokens)
    span.set_attributes(attrs)
    LLM_REQUESTS.labels(provider=provider, model=model, outcome="ok").inc()
    LLM_LATENCY.labels(provider=provider, model=model).observe(latency_s)
    if fallback:
        LLM_FALLBACKS.inc()
    for kind, value in (("prompt", prompt_tokens), ("completion", completion_tokens), ("total", total)):
        if value:
            LLM_TOKENS.labels(provider=provider, model=model, kind=kind).inc(value)
    if cost:
        LLM_COST.labels(provider=provider, model=model).inc(cost)
    return cost


# ------------------------------------------------------------------------------- tracing ----
def setup_tracing() -> None:
    """Install the SDK tracer provider (once per process)."""
    global _tracer
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    if isinstance(trace.get_tracer_provider(), TracerProvider):
        return
    provider = TracerProvider(resource=Resource.create({"service.name": settings.OTEL_SERVICE_NAME,
                                                        "deployment.environment": settings.ENVIRONMENT}))
    if settings.OTEL_EXPORTER_OTLP_ENDPOINT:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.OTEL_EXPORTER_OTLP_ENDPOINT)))
        logger.info(f"OpenTelemetry: exporting spans to {settings.OTEL_EXPORTER_OTLP_ENDPOINT}")
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("student_assistant")


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    with _tracer.start_as_current_span(name) as s:
        if attributes:
            s.set_attributes({k.replace("__", "."): v for k, v in attributes.items() if v is not None})
        try:
            yield s
        except BaseException as exc:
            s.record_exception(exc)
            s.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


def current_trace_ids() -> Tuple[str, str]:
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return "", ""
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
