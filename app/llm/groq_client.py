import asyncio
import time
from typing import Any, Dict, List, Optional
from groq import AsyncGroq, APIError, RateLimitError, APITimeoutError
from app.llm.base import BaseLLMClient
from app.llm.schemas import LLMMessage, LLMResponse, ProviderName
from app.core.config import settings
from app.core.logging import logger


_QUOTA_MARKERS = ("per day", "(rpd)", "(tpd)", "tokens per day")


def _is_quota_exhausted(error: Exception) -> bool:
    """A 429 that short retries cannot fix: a daily request/token quota, or a Retry-After
    longer than a minute."""
    text = str(error).lower()
    if any(m in text for m in _QUOTA_MARKERS):
        return True
    response = getattr(error, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    try:
        return retry_after is not None and float(retry_after) > 60
    except ValueError:
        return False


def _is_reasoning_model(model: str) -> bool:
    return any(model.startswith(prefix) for prefix in settings.GROQ_REASONING_MODEL_PREFIXES)


class GroqClient(BaseLLMClient):
    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
        max_retries: Optional[int] = None,
        timeout: Optional[float] = None,
    ):
        self._api_key = api_key or settings.GROQ_API_KEY
        self._default_model = default_model or settings.GROQ_MODEL
        self._max_retries = max_retries or settings.GROQ_MAX_RETRIES
        self._timeout = timeout or settings.GROQ_TIMEOUT_SECONDS
        self._client: Optional[AsyncGroq] = None

    @property
    def provider_name(self) -> ProviderName:
        return ProviderName.GROQ

    def _get_client(self) -> AsyncGroq:
        if not self._client:
            if not self._api_key:
                raise ValueError("GROQ_API_KEY is not configured.")
            self._client = AsyncGroq(api_key=self._api_key, timeout=self._timeout)
        return self._client

    async def is_healthy(self) -> bool:
        if not self._api_key or self._api_key.startswith("gsk_placeholder"):
            return False
        try:
            client = self._get_client()
            # Lightweight health ping using fast model
            res = await client.chat.completions.create(
                model=settings.GROQ_FAST_MODEL,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=2,
            )
            return bool(res.choices)
        except Exception as e:
            logger.warning(f"Groq health check failed: {e}")
            return False

    async def generate(
        self,
        messages: List[LLMMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        client = self._get_client()
        # Groq's JSON mode guarantees syntactically valid JSON; the schema itself is in the
        # prompt and the caller validates the result.
        extra: Dict[str, Any] = {}
        if json_schema and set(json_schema) - {"type"}:
            # A real schema: Groq structured outputs enforce it (json_object mode only
            # guarantees *some* JSON; live, gpt-oss invented enum values).
            extra["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "output", "schema": json_schema, "strict": False}}
        elif json_schema:
            extra["response_format"] = {"type": "json_object"}
        target_model = model or self._default_model
        if _is_reasoning_model(target_model):
            # Hidden reasoning counts against the completion limit: without headroom, small
            # caps run out before any output (JSON mode then fails with json_validate_failed).
            extra["reasoning_effort"] = settings.GROQ_REASONING_EFFORT
            if max_tokens is not None:
                max_tokens = max_tokens + settings.GROQ_REASONING_TOKEN_HEADROOM
        req_timeout = timeout or self._timeout
        formatted_messages: Any = [{"role": m.role, "content": m.content} for m in messages]

        retries = 0
        backoff_delay = 1.0

        while retries <= self._max_retries:
            start_time = time.perf_counter()
            try:
                logger.info(
                    f"[Groq] Dispatching request model={target_model} retries={retries}/{self._max_retries}"
                )
                res = await client.chat.completions.create(
                    model=target_model,
                    messages=formatted_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=req_timeout,
                    **extra,
                )
                latency = (time.perf_counter() - start_time) * 1000.0
                choice = res.choices[0]
                tokens = res.usage.total_tokens if res.usage else None

                logger.info(
                    f"[Groq] Success model={target_model} latency={latency:.1f}ms tokens={tokens}"
                )
                return LLMResponse(
                    content=choice.message.content or "",
                    provider=self.provider_name,
                    model=target_model,
                    tokens_used=tokens,
                    prompt_tokens=getattr(res.usage, "prompt_tokens", None) if res.usage else None,
                    completion_tokens=getattr(res.usage, "completion_tokens", None) if res.usage else None,
                    latency_ms=latency,
                    finish_reason=choice.finish_reason,
                )

            except RateLimitError as e:
                if _is_quota_exhausted(e):
                    # A daily/long quota: retrying for seconds cannot succeed. Fail now so the
                    # router falls back to the other provider immediately.
                    logger.error(f"[Groq quota exhausted] model={target_model}: {e}")
                    raise
                retries += 1
                logger.warning(f"[Groq RateLimit] Attempt {retries}/{self._max_retries}: {e}")
                if retries > self._max_retries:
                    raise
                await asyncio.sleep(backoff_delay)
                backoff_delay *= 2.0

            except APITimeoutError as e:
                retries += 1
                logger.warning(f"[Groq Timeout] Attempt {retries}/{self._max_retries}: {e}")
                if retries > self._max_retries:
                    raise
                await asyncio.sleep(backoff_delay)
                backoff_delay *= 1.5

            except APIError as e:
                # 5xx errors can be retried
                if getattr(e, "status_code", 0) in (500, 502, 503, 504):
                    retries += 1
                    logger.warning(f"[Groq Server Error] Attempt {retries}/{self._max_retries}: {e}")
                    if retries > self._max_retries:
                        raise
                    await asyncio.sleep(backoff_delay)
                    backoff_delay *= 2.0
                else:
                    logger.error(f"[Groq Non-retryable API Error]: {e}")
                    raise

            except Exception as e:
                logger.error(f"[Groq Unexpected Error]: {e}")
                raise
        raise RuntimeError("unreachable: the retry loop returns or raises")

    async def stream_generate(
        self,
        messages: List[LLMMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ):
        """Asynchronously stream tokens from Groq API."""
        client = self._get_client()
        target_model = model or self._default_model
        req_timeout = timeout or self._timeout
        formatted_messages: Any = [{"role": m.role, "content": m.content} for m in messages]
        extra: Dict[str, Any] = {}
        if _is_reasoning_model(target_model):
            extra["reasoning_effort"] = settings.GROQ_REASONING_EFFORT
            if max_tokens is not None:
                max_tokens = max_tokens + settings.GROQ_REASONING_TOKEN_HEADROOM

        stream = await client.chat.completions.create(
            model=target_model,
            messages=formatted_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=req_timeout,
            stream=True,
            **extra,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

