import asyncio
import time
from typing import List, Optional, Dict, Any, Tuple
from app.llm.schemas import (
    TaskType,
    ComplexityLevel,
    Capability,
    ProviderName,
    SelectedModelInfo,
    LLMMessage,
    LLMResponse,
)
from app.llm.base import BaseLLMClient
from app.llm.groq_client import GroqClient, _is_quota_exhausted
from app.llm.gemini_client import GeminiClient
from app.core.config import settings
from app.core.logging import logger
from app.core.budget import current_budget, estimate_tokens
from app.core.config import settings as _settings
from app.core import telemetry
from app.core.observability import traceable
from app.core.retry import is_retryable
from app.llm.circuit_breaker import CircuitBreaker


def _provider_timeout(provider: Any) -> float:
    return float(settings.GEMINI_TIMEOUT_SECONDS if provider == ProviderName.GEMINI else settings.GROQ_TIMEOUT_SECONDS)


async def _bounded_stream(stream: Any, timeout: float) -> Any:
    """Yield from a provider stream, failing with TimeoutError if any single chunk (the first
    one included) takes longer than ``timeout``."""
    iterator = stream.__aiter__()
    while True:
        try:
            item = await asyncio.wait_for(iterator.__anext__(), timeout=timeout)
        except StopAsyncIteration:
            return
        yield item


def _counts_against_provider(error: BaseException) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return is_retryable(error) or status in (401, 403, 404)


def _model_key(provider: Any, model: str) -> str:
    pname = provider.value if isinstance(provider, ProviderName) else str(provider).lower()
    return f"{pname}:{model}"


def _is_model_quota_error(error: BaseException) -> bool:
    """True when the failure is tied to a specific model's quota or existence rather than the
    entire provider (e.g. Groq RPD limit on 120b while 20b still has quota, or retired model 404)."""
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status == 404:
        return True
    if _is_quota_exhausted(error):
        return True
    if status == 429:
        text = str(error).lower()
        return any(m in text for m in ("quota", "resource_exhausted", "daily", "limit "))
    return False


def _dedupe(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _provider_models(provider: ProviderName, *, flash_first: bool = False, fast_first: bool = False) -> List[str]:
    if provider == ProviderName.GROQ:
        order = [settings.GROQ_FAST_MODEL, settings.GROQ_MODEL] if fast_first else [settings.GROQ_MODEL, settings.GROQ_FAST_MODEL]
        return _dedupe(order)
    order = [settings.GEMINI_FLASH_MODEL, settings.GEMINI_MODEL] if flash_first else [settings.GEMINI_MODEL, settings.GEMINI_FLASH_MODEL]
    return _dedupe(order)


class LLMRouter:
    def __init__(
        self,
        groq_client: Optional[BaseLLMClient] = None,
        gemini_client: Optional[BaseLLMClient] = None,
        breaker: Optional[CircuitBreaker] = None,
    ):
        self.groq_client = groq_client or GroqClient()
        self.gemini_client = gemini_client or GeminiClient()
        # Shared, time-based provider health (one router per process; see app.graph.runtime).
        self.breaker = breaker or CircuitBreaker(
            failure_threshold=settings.LLM_BREAKER_FAILURE_THRESHOLD,
            cooldown_seconds=settings.LLM_BREAKER_COOLDOWN_SECONDS,
        )
        # Per-model circuit breaker using the same threshold/cooldown/clock so exhausting one
        # model (e.g. gpt-oss-120b 100 RPD) does not lock out healthy sibling models (gpt-oss-20b).
        self.model_breaker = CircuitBreaker(
            failure_threshold=self.breaker.failure_threshold,
            cooldown_seconds=self.breaker.cooldown_seconds,
            clock=self.breaker._clock,
        )
        self._metrics: Dict[str, Any] = {
            "total_requests": 0,
            "fallback_events": 0,
            "provider_requests": {"groq": 0, "gemini": 0},
            "errors": 0,
        }

    @property
    def _provider_health(self) -> Dict[str, bool]:
        return {
            "groq": self.breaker.available("groq") and any(
                self.model_breaker.available(_model_key(ProviderName.GROQ, m))
                for m in _provider_models(ProviderName.GROQ)
            ),
            "gemini": self.breaker.available("gemini") and any(
                self.model_breaker.available(_model_key(ProviderName.GEMINI, m))
                for m in _provider_models(ProviderName.GEMINI)
            ),
        }

    def record_success(self, provider: str, model: Optional[str] = None) -> None:
        p = provider.lower()
        self.breaker.record_success(p)
        if model:
            self.model_breaker.record_success(_model_key(p, model))
        if p in self._metrics["provider_requests"]:
            self._metrics["provider_requests"][p] += 1
        self._metrics["total_requests"] += 1

    def record_failure(
        self,
        provider: str,
        error: Optional[BaseException] = None,
        model: Optional[str] = None,
        record_provider: bool = True,
    ) -> None:
        """Count a failure against the model (and provider when appropriate). Client errors (400,
        validation, our own budget) say nothing about health and do not count."""
        p = provider.lower()
        self._metrics["errors"] += 1
        if error is not None and not _counts_against_provider(error):
            return
        if model:
            key = _model_key(p, model)
            if error is not None and _is_model_quota_error(error):
                self.model_breaker.trip(key)
                if p in ("groq", "gemini") and any(
                    self.model_breaker.available(_model_key(p, m))
                    for m in _provider_models(ProviderName(p))
                ):
                    return
            else:
                self.model_breaker.record_failure(key)
        if record_provider:
            self.breaker.record_failure(p)

    def _record_attempt_failures(
        self,
        failed_attempts: List[Tuple[ProviderName, str, BaseException]],
        succeeded_provider: Optional[ProviderName] = None,
    ) -> None:
        provider_recorded = set()
        for prov, mod, err in failed_attempts:
            should_record_provider = (
                prov != succeeded_provider and prov not in provider_recorded
            )
            self.record_failure(prov.value, err, model=mod, record_provider=should_record_provider)
            if should_record_provider and (err is None or _counts_against_provider(err)):
                if not (_is_model_quota_error(err) and any(
                    self.model_breaker.available(_model_key(prov, m))
                    for m in _provider_models(prov)
                )):
                    provider_recorded.add(prov)

    def get_metrics(self) -> Dict[str, Any]:
        return {
            **self._metrics,
            "provider_health": dict(self._provider_health),
            "circuit_state": self.breaker.snapshot(),
            "model_circuit_state": self.model_breaker.snapshot(),
        }

    def _model_available(self, provider: ProviderName, model: str) -> bool:
        return self.breaker.available(provider.value) and self.model_breaker.available(_model_key(provider, model))

    def _pick_available_model(self, provider: ProviderName, order: List[str]) -> str:
        deduped = _dedupe(order)
        for mod in deduped:
            if self._model_available(provider, mod):
                return mod
        return deduped[0]

    def _client_for(self, provider: ProviderName, model: Optional[str] = None) -> BaseLLMClient:
        self.breaker.begin(provider.value)
        if model:
            self.model_breaker.begin(_model_key(provider, model))
        return self.groq_client if provider == ProviderName.GROQ else self.gemini_client

    def select_model(
        self,
        task_type: TaskType,
        complexity: ComplexityLevel = ComplexityLevel.LOW,
        context_length: int = 0,
        required_capabilities: Optional[List[Capability]] = None,
        provider_health: Optional[Dict[str, bool]] = None,
    ) -> SelectedModelInfo:
        """
        Standard interface for intelligent model and provider selection.
        """
        return self.select_provider(
            task_type=task_type,
            complexity=complexity,
            context_length=context_length,
            required_capabilities=required_capabilities,
            provider_health=provider_health,
        )

    def select_provider(
        self,
        task_type: TaskType,
        complexity: ComplexityLevel = ComplexityLevel.LOW,
        context_length: int = 0,
        required_capabilities: Optional[List[Capability]] = None,
        provider_health: Optional[Dict[str, bool]] = None,
    ) -> SelectedModelInfo:
        """
        Intelligently select the best provider and model based on task type,
        complexity, context window, required capabilities, and provider health.
        """
        req_caps = set(required_capabilities or [])
        health = {**self._provider_health, **(provider_health or {})}
        groq_healthy = health.get("groq", True)
        gemini_healthy = health.get("gemini", True)

        # 1. Multimodal tasks strictly require Gemini
        if Capability.MULTIMODAL in req_caps or task_type == TaskType.MULTIMODAL:
            if not gemini_healthy or not settings.ENABLE_GEMINI:
                raise ValueError("Multimodal analysis requires Gemini, but Gemini is disabled or unhealthy.")
            return SelectedModelInfo(
                provider=ProviderName.GEMINI,
                model=self._pick_available_model(ProviderName.GEMINI, [settings.GEMINI_MODEL, settings.GEMINI_FLASH_MODEL]),
                timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
                max_retries=settings.GEMINI_MAX_RETRIES,
                fallback_provider=None,
                fallback_model=None,
            )

        # 2. Long context (> 12,000 characters) or deep multi-source research synthesis prefers Gemini
        if (
            context_length > 12000
            or task_type == TaskType.RESEARCH_SYNTHESIS
            or (task_type == TaskType.TUTOR and complexity == ComplexityLevel.HIGH)
        ):
            if settings.ENABLE_GEMINI and gemini_healthy:
                return SelectedModelInfo(
                    provider=ProviderName.GEMINI,
                    model=self._pick_available_model(ProviderName.GEMINI, [settings.GEMINI_MODEL, settings.GEMINI_FLASH_MODEL]),
                    timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
                    max_retries=settings.GEMINI_MAX_RETRIES,
                    fallback_provider=ProviderName.GROQ if groq_healthy else None,
                    fallback_model=self._pick_available_model(
                        ProviderName.GROQ, [settings.GROQ_MODEL, settings.GROQ_FAST_MODEL]
                    ) if groq_healthy else None,
                )

        # 3. Fast tasks (classification, query rewriting, fast conversation, study cards, short verification)
        # prefer Groq for ultra-low latency
        if task_type in (
            TaskType.CLASSIFICATION,
            TaskType.CONVERSATION,
            TaskType.STUDY_GENERATION,
            TaskType.VERIFICATION,
        ) or complexity == ComplexityLevel.LOW:
            if groq_healthy:
                groq_order = (
                    [settings.GROQ_FAST_MODEL, settings.GROQ_MODEL]
                    if task_type == TaskType.CLASSIFICATION
                    else [settings.GROQ_MODEL, settings.GROQ_FAST_MODEL]
                )
                return SelectedModelInfo(
                    provider=ProviderName.GROQ,
                    model=self._pick_available_model(ProviderName.GROQ, groq_order),
                    timeout_seconds=settings.GROQ_TIMEOUT_SECONDS,
                    max_retries=settings.GROQ_MAX_RETRIES,
                    fallback_provider=ProviderName.GEMINI if (settings.ENABLE_GEMINI and gemini_healthy) else None,
                    fallback_model=self._pick_available_model(
                        ProviderName.GEMINI, [settings.GEMINI_FLASH_MODEL, settings.GEMINI_MODEL]
                    ) if (settings.ENABLE_GEMINI and gemini_healthy) else None,
                )

        # 4. Default provider fallback based on configuration
        if settings.DEFAULT_LLM_PROVIDER.lower() == "gemini" and settings.ENABLE_GEMINI and gemini_healthy:
            return SelectedModelInfo(
                provider=ProviderName.GEMINI,
                model=self._pick_available_model(ProviderName.GEMINI, [settings.GEMINI_MODEL, settings.GEMINI_FLASH_MODEL]),
                timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
                max_retries=settings.GEMINI_MAX_RETRIES,
                fallback_provider=ProviderName.GROQ if groq_healthy else None,
                fallback_model=self._pick_available_model(
                    ProviderName.GROQ, [settings.GROQ_MODEL, settings.GROQ_FAST_MODEL]
                ) if groq_healthy else None,
            )

        # Standard default is Groq
        if groq_healthy:
            return SelectedModelInfo(
                provider=ProviderName.GROQ,
                model=self._pick_available_model(ProviderName.GROQ, [settings.GROQ_MODEL, settings.GROQ_FAST_MODEL]),
                timeout_seconds=settings.GROQ_TIMEOUT_SECONDS,
                max_retries=settings.GROQ_MAX_RETRIES,
                fallback_provider=ProviderName.GEMINI if (settings.ENABLE_GEMINI and gemini_healthy) else None,
                fallback_model=self._pick_available_model(
                    ProviderName.GEMINI, [settings.GEMINI_FLASH_MODEL, settings.GEMINI_MODEL]
                ) if (settings.ENABLE_GEMINI and gemini_healthy) else None,
            )
        elif settings.ENABLE_GEMINI and gemini_healthy:
            return SelectedModelInfo(
                provider=ProviderName.GEMINI,
                model=self._pick_available_model(ProviderName.GEMINI, [settings.GEMINI_FLASH_MODEL, settings.GEMINI_MODEL]),
                timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
                max_retries=settings.GEMINI_MAX_RETRIES,
                fallback_provider=None,
                fallback_model=None,
            )
        else:
            raise RuntimeError("No healthy LLM provider is currently available.")

    def _candidate_chain(
        self,
        routing_info: SelectedModelInfo,
        task_type: TaskType,
        required_capabilities: Optional[List[Capability]] = None,
    ) -> List[Tuple[ProviderName, str]]:
        """Ordered deduplicated list of (provider, model) candidates: primary, primary
        cross-provider fallback, then remaining healthy alternate models on both providers."""
        req_caps = set(required_capabilities or [])
        multimodal_only = Capability.MULTIMODAL in req_caps or task_type == TaskType.MULTIMODAL

        candidates: List[Tuple[ProviderName, str]] = [(routing_info.provider, routing_info.model)]
        if routing_info.fallback_provider and routing_info.fallback_model:
            candidates.append((routing_info.fallback_provider, routing_info.fallback_model))

        if settings.ENABLE_GEMINI:
            for mod in _provider_models(ProviderName.GEMINI, flash_first=(routing_info.provider == ProviderName.GROQ)):
                candidates.append((ProviderName.GEMINI, mod))
        if not multimodal_only:
            for mod in _provider_models(ProviderName.GROQ, fast_first=(task_type == TaskType.CLASSIFICATION)):
                candidates.append((ProviderName.GROQ, mod))

        seen = set()
        chain: List[Tuple[ProviderName, str]] = []
        for idx, pair in enumerate(candidates):
            if pair in seen:
                continue
            seen.add(pair)
            prov, mod = pair
            if prov == ProviderName.GEMINI and not settings.ENABLE_GEMINI:
                continue
            if idx > 0 and not self._model_available(prov, mod):
                continue
            chain.append(pair)
        return chain

    @staticmethod
    def _bounded_max_tokens(max_tokens: Optional[int]) -> int:
        """Cap output tokens per call, and by what is left in the request budget."""
        budget = current_budget()
        if budget is not None:
            budget.ensure_available()  # raises BudgetExceededError; never triggers fallback
        cap = _settings.LLM_MAX_OUTPUT_TOKENS_PER_CALL
        bounded = min(max_tokens or cap, cap)
        if budget is not None:
            bounded = min(bounded, max(budget.remaining, 1))
        return bounded

    @staticmethod
    def _observe(sp: Any, resp: LLMResponse, fallback: bool, started: float) -> None:
        cost = telemetry.record_llm_call(
            sp, resp.provider.value, resp.model, resp.prompt_tokens, resp.completion_tokens, resp.tokens_used,
            fallback=fallback, latency_s=time.perf_counter() - started,
        )
        budget = current_budget()
        if budget is not None:
            budget.charge_cost(cost)

    @staticmethod
    def _charge(messages: List[LLMMessage], tokens_used: Optional[int], output_text: str = "") -> None:
        budget = current_budget()
        if budget is None:
            return
        if tokens_used:
            budget.charge(tokens_used)
        else:
            budget.charge(sum(estimate_tokens(m.content) for m in messages) + estimate_tokens(output_text))

    @traceable(name="llm_router_execute", run_type="llm")
    async def execute_with_fallback(
        self,
        task_type: TaskType,
        messages: List[LLMMessage],
        complexity: ComplexityLevel = ComplexityLevel.LOW,
        context_length: int = 0,
        required_capabilities: Optional[List[Capability]] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        """
        Executes query with the selected provider, and falls back gracefully
        if the primary provider encounters an error. ``json_schema`` requests
        structured JSON output from whichever provider serves the call.
        """
        with telemetry.span("llm.call", llm__task_type=task_type.value) as sp:
            t0 = time.perf_counter()
            max_tokens = self._bounded_max_tokens(max_tokens)
            structured: Dict[str, Any] = {"json_schema": json_schema} if json_schema else {}
            routing_info = self.select_provider(
                task_type=task_type,
                complexity=complexity,
                context_length=context_length,
                required_capabilities=required_capabilities,
            )
            candidates = self._candidate_chain(routing_info, task_type, required_capabilities)
            failed_attempts: List[Tuple[ProviderName, str, BaseException]] = []
            last_error: Optional[BaseException] = None

            for idx, (prov, mod) in enumerate(candidates):
                if idx > 0:
                    if idx == 1:
                        self._metrics["fallback_events"] += 1
                    logger.info(f"Switching to fallback provider {prov.value} (model={mod})")
                client = self._client_for(prov, model=mod)
                call_timeout = routing_info.timeout_seconds if idx == 0 else _provider_timeout(prov)
                try:
                    # Every provider call is bounded here: a stalled request (seen live: 294 s) must
                    # time out and fall back, wherever in the graph it is made.
                    resp = await asyncio.wait_for(client.generate(
                        messages=messages,
                        model=mod,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=call_timeout,
                        **structured,
                    ), timeout=call_timeout)
                    self._record_attempt_failures(failed_attempts, succeeded_provider=prov)
                    self.record_success(prov.value, model=mod)
                    self._charge(messages, resp.tokens_used, resp.content)
                    self._observe(sp, resp, fallback=(idx > 0), started=t0)
                    return resp
                except Exception as err:
                    failed_attempts.append((prov, mod, err))
                    last_error = err
                    logger.warning(
                        f"Provider {prov.value} (model={mod}) failed: {err}. Evaluating fallback..."
                    )

            self._record_attempt_failures(failed_attempts, succeeded_provider=None)
            assert last_error is not None
            logger.error(f"All LLM candidates failed ({len(failed_attempts)} attempts): {last_error}")
            raise last_error

    async def stream_with_fallback(
        self,
        task_type: TaskType,
        messages: List[LLMMessage],
        complexity: ComplexityLevel = ComplexityLevel.LOW,
        context_length: int = 0,
        required_capabilities: Optional[List[Capability]] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ):
        """
        Asynchronously stream tokens with automatic provider routing and fallback.
        """
        max_tokens = self._bounded_max_tokens(max_tokens)
        streamed: List[str] = []
        provider, model = "", ""
        stream_state = {"fallback": False}
        with telemetry.span("llm.call", llm__task_type=task_type.value, llm__stream=True) as sp:
            t0 = time.perf_counter()
            try:
                async for item in self._stream_with_fallback_inner(
                    task_type, messages, complexity, context_length, required_capabilities,
                    temperature, max_tokens, stream_state,
                ):
                    streamed.append(item["token"])
                    provider, model = item.get("provider", provider), item.get("model", model)
                    yield item
            finally:
                self._charge(messages, None, "".join(streamed))
                if provider:
                    # Streams report no usage: tokens are estimated from the text.
                    prompt = sum(estimate_tokens(m.content) for m in messages)
                    completion = estimate_tokens("".join(streamed))
                    cost = telemetry.record_llm_call(sp, provider, model, prompt, completion, prompt + completion,
                                                     fallback=stream_state["fallback"], latency_s=time.perf_counter() - t0)
                    budget = current_budget()
                    if budget is not None:
                        budget.charge_cost(cost)

    async def _stream_with_fallback_inner(
        self,
        task_type: TaskType,
        messages: List[LLMMessage],
        complexity: ComplexityLevel,
        context_length: int,
        required_capabilities: Optional[List[Capability]],
        temperature: float,
        max_tokens: Optional[int],
        stream_state: Optional[Dict[str, bool]] = None,
    ):
        routing_info = self.select_provider(
            task_type=task_type,
            complexity=complexity,
            context_length=context_length,
            required_capabilities=required_capabilities,
        )
        candidates = self._candidate_chain(routing_info, task_type, required_capabilities)
        failed_attempts: List[Tuple[ProviderName, str, BaseException]] = []
        last_error: Optional[BaseException] = None

        for idx, (prov, mod) in enumerate(candidates):
            if idx > 0:
                if idx == 1:
                    self._metrics["fallback_events"] += 1
                if stream_state is not None:
                    stream_state["fallback"] = True
                logger.info(f"Switching streaming to fallback {prov.value} ({mod})")
            client = self._client_for(prov, model=mod)
            call_timeout = routing_info.timeout_seconds if idx == 0 else _provider_timeout(prov)
            tokens_yielded = 0
            try:
                async for token in _bounded_stream(client.stream_generate(
                    messages=messages,
                    model=mod,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=call_timeout,
                ), call_timeout):
                    tokens_yielded += 1
                    yield {
                        "token": token,
                        "provider": prov.value,
                        "model": mod,
                    }
                self._record_attempt_failures(failed_attempts, succeeded_provider=prov)
                self.record_success(prov.value, model=mod)
                return
            except Exception as err:
                failed_attempts.append((prov, mod, err))
                last_error = err
                logger.warning(
                    f"Streaming provider {prov.value} (model={mod}) failed: {err} (tokens_yielded={tokens_yielded})"
                )
                if tokens_yielded > 0:
                    # Mid-stream failure cannot cleanly replay already emitted tokens on another model.
                    break

        self._record_attempt_failures(failed_attempts, succeeded_provider=None)
        assert last_error is not None
        raise last_error

