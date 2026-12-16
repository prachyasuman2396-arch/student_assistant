import asyncio
import time
from typing import List, Optional, Dict, Any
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
from app.llm.groq_client import GroqClient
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
        self._metrics: Dict[str, Any] = {
            "total_requests": 0,
            "fallback_events": 0,
            "provider_requests": {"groq": 0, "gemini": 0},
            "errors": 0,
        }

    @property
    def _provider_health(self) -> Dict[str, bool]:
        return {p: self.breaker.available(p) for p in ("groq", "gemini")}

    def record_success(self, provider: str) -> None:
        p = provider.lower()
        self.breaker.record_success(p)
        if p in self._metrics["provider_requests"]:
            self._metrics["provider_requests"][p] += 1
        self._metrics["total_requests"] += 1

    def record_failure(self, provider: str, error: Optional[BaseException] = None) -> None:
        """Count a failure against the provider. Client errors (400, validation, our own
        budget) say nothing about provider health and do not count."""
        p = provider.lower()
        self._metrics["errors"] += 1
        if error is None or _counts_against_provider(error):
            self.breaker.record_failure(p)

    def get_metrics(self) -> Dict[str, Any]:
        return {**self._metrics, "provider_health": dict(self._provider_health),
                "circuit_state": self.breaker.snapshot()}

    def _client_for(self, provider: ProviderName) -> BaseLLMClient:
        self.breaker.begin(provider.value)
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
                model=settings.GEMINI_MODEL,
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
                    model=settings.GEMINI_MODEL,
                    timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
                    max_retries=settings.GEMINI_MAX_RETRIES,
                    fallback_provider=ProviderName.GROQ if groq_healthy else None,
                    fallback_model=settings.GROQ_MODEL if groq_healthy else None,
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
                fast_model = (
                    settings.GROQ_FAST_MODEL
                    if task_type == TaskType.CLASSIFICATION
                    else settings.GROQ_MODEL
                )
                return SelectedModelInfo(
                    provider=ProviderName.GROQ,
                    model=fast_model,
                    timeout_seconds=settings.GROQ_TIMEOUT_SECONDS,
                    max_retries=settings.GROQ_MAX_RETRIES,
                    fallback_provider=ProviderName.GEMINI if (settings.ENABLE_GEMINI and gemini_healthy) else None,
                    fallback_model=settings.GEMINI_FLASH_MODEL if (settings.ENABLE_GEMINI and gemini_healthy) else None,
                )

        # 4. Default provider fallback based on configuration
        if settings.DEFAULT_LLM_PROVIDER.lower() == "gemini" and settings.ENABLE_GEMINI and gemini_healthy:
            return SelectedModelInfo(
                provider=ProviderName.GEMINI,
                model=settings.GEMINI_MODEL,
                timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
                max_retries=settings.GEMINI_MAX_RETRIES,
                fallback_provider=ProviderName.GROQ if groq_healthy else None,
                fallback_model=settings.GROQ_MODEL if groq_healthy else None,
            )

        # Standard default is Groq
        if groq_healthy:
            return SelectedModelInfo(
                provider=ProviderName.GROQ,
                model=settings.GROQ_MODEL,
                timeout_seconds=settings.GROQ_TIMEOUT_SECONDS,
                max_retries=settings.GROQ_MAX_RETRIES,
                fallback_provider=ProviderName.GEMINI if (settings.ENABLE_GEMINI and gemini_healthy) else None,
                fallback_model=settings.GEMINI_FLASH_MODEL if (settings.ENABLE_GEMINI and gemini_healthy) else None,
            )
        elif settings.ENABLE_GEMINI and gemini_healthy:
            return SelectedModelInfo(
                provider=ProviderName.GEMINI,
                model=settings.GEMINI_FLASH_MODEL,
                timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
                max_retries=settings.GEMINI_MAX_RETRIES,
                fallback_provider=None,
                fallback_model=None,
            )
        else:
            raise RuntimeError("No healthy LLM provider is currently available.")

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

            primary_client = self._client_for(routing_info.provider)

            try:
                # Every provider call is bounded here: a stalled request (seen live: 294 s) must
                # time out and fall back, wherever in the graph it is made.
                resp = await asyncio.wait_for(primary_client.generate(
                    messages=messages,
                    model=routing_info.model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=routing_info.timeout_seconds,
                    **structured,
                ), timeout=routing_info.timeout_seconds)
                self.record_success(routing_info.provider.value)
                self._charge(messages, resp.tokens_used, resp.content)
                self._observe(sp, resp, fallback=False, started=t0)
                return resp
            except Exception as primary_error:
                self.record_failure(routing_info.provider.value, primary_error)
                logger.warning(
                    f"Primary provider {routing_info.provider.value} failed: {primary_error}. Evaluating fallback..."
                )

                if routing_info.fallback_provider and routing_info.fallback_model:
                    self._metrics["fallback_events"] += 1
                    fallback_client = self._client_for(routing_info.fallback_provider)
                    logger.info(
                        f"Switching to fallback provider {routing_info.fallback_provider.value} (model={routing_info.fallback_model})"
                    )
                    try:
                        fallback_resp = await asyncio.wait_for(fallback_client.generate(
                            messages=messages,
                            model=routing_info.fallback_model,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            **structured,
                        ), timeout=_provider_timeout(routing_info.fallback_provider))
                        self.record_success(routing_info.fallback_provider.value)
                        self._charge(messages, fallback_resp.tokens_used, fallback_resp.content)
                        self._observe(sp, fallback_resp, fallback=True, started=t0)
                        return fallback_resp
                    except Exception as fallback_error:
                        self.record_failure(routing_info.fallback_provider.value, fallback_error)
                        logger.error(
                            f"Fallback provider {routing_info.fallback_provider.value} also failed: {fallback_error}"
                        )
                        raise fallback_error
                else:
                    raise primary_error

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
        with telemetry.span("llm.call", llm__task_type=task_type.value, llm__stream=True) as sp:
            t0 = time.perf_counter()
            try:
                async for item in self._stream_with_fallback_inner(
                    task_type, messages, complexity, context_length, required_capabilities, temperature, max_tokens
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
                                                     fallback=False, latency_s=time.perf_counter() - t0)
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
    ):
        routing_info = self.select_provider(
            task_type=task_type,
            complexity=complexity,
            context_length=context_length,
            required_capabilities=required_capabilities,
        )

        primary_client = self._client_for(routing_info.provider)

        tokens_yielded = 0
        try:
            async for token in _bounded_stream(primary_client.stream_generate(
                messages=messages,
                model=routing_info.model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=routing_info.timeout_seconds,
            ), routing_info.timeout_seconds):
                tokens_yielded += 1
                yield {
                    "token": token,
                    "provider": routing_info.provider.value,
                    "model": routing_info.model,
                }
            self.record_success(routing_info.provider.value)
        except Exception as primary_error:
            self.record_failure(routing_info.provider.value, primary_error)
            logger.warning(
                f"Primary streaming provider {routing_info.provider.value} failed: {primary_error} (tokens_yielded={tokens_yielded})"
            )
            if tokens_yielded == 0 and routing_info.fallback_provider and routing_info.fallback_model:
                self._metrics["fallback_events"] += 1
                fallback_client = self._client_for(routing_info.fallback_provider)
                logger.info(
                    f"Switching streaming to fallback {routing_info.fallback_provider.value} ({routing_info.fallback_model})"
                )
                try:
                    async for token in _bounded_stream(fallback_client.stream_generate(
                        messages=messages,
                        model=routing_info.fallback_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ), _provider_timeout(routing_info.fallback_provider)):
                        yield {
                            "token": token,
                            "provider": routing_info.fallback_provider.value,
                            "model": routing_info.fallback_model,
                        }
                    self.record_success(routing_info.fallback_provider.value)
                except Exception as fallback_error:
                    self.record_failure(routing_info.fallback_provider.value, fallback_error)
                    raise fallback_error
            else:
                raise primary_error

