"""Recorded LLM responses ("cassettes") for deterministic evaluation runs.

Modes:
  live    calls the real provider; nothing is recorded.
  record  calls the real provider and stores each response under a key derived from the
          request (provider, model, temperature, structured flag, messages).
  replay  serves stored responses only. A request with no recording is an error that names
          the prompt: a changed prompt must be re-recorded, never silently answered.

Keys ignore what is random per run: fence ids (app/prompts/fencing.py) and run-specific ids.
"""
import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from app.llm.base import BaseLLMClient
from app.llm.schemas import LLMMessage, LLMResponse, ProviderName

_VOLATILE = [
    (re.compile(r'id="[0-9a-f]{12}"'), 'id="*"'),  # fence nonces
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<uuid>"),
]


class CassetteMissError(RuntimeError):
    pass


class ReplayedProviderError(RuntimeError):
    """A provider error recorded during a live run, raised again on replay with the same
    status code, so routing, fallbacks and the circuit breaker behave as they did."""

    def __init__(self, message: str, code: Optional[int]):
        super().__init__(message)
        self.code = code
        self.status_code = code


def _normalize(text: str) -> str:
    for pattern, repl in _VOLATILE:
        text = pattern.sub(repl, text)
    return text


def request_key(provider: str, model: Optional[str], temperature: float, structured: bool,
                messages: List[LLMMessage]) -> str:
    payload = json.dumps({
        "provider": provider, "model": model, "temperature": round(float(temperature), 3), "structured": structured,
        "messages": [[m.role, _normalize(m.content)] for m in messages],
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


class Cassette:
    def __init__(self, path: Path, mode: str):
        if mode not in ("live", "record", "replay"):
            raise ValueError(mode)
        self.path, self.mode = path, mode
        self.entries: Dict[str, Dict[str, Any]] = {}
        if mode == "replay":
            if not path.exists():
                raise CassetteMissError(f"No cassette at {path}; record one with --mode record (needs API keys).")
            self.entries = json.loads(path.read_text())["entries"]
        self.used: set = set()

    def save(self) -> None:
        if self.mode != "record":
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = {"format": 1, "note": "Recorded LLM responses for evaluation replay. Re-record with "
                                     "`python -m evaluation.run_eval --mode record`.",
                "entries": dict(sorted(self.entries.items()))}
        self.path.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")


class CassetteClient(BaseLLMClient):
    """Wraps a provider client (or stands in for one in replay mode)."""

    def __init__(self, provider: ProviderName, cassette: Cassette, real: Optional[BaseLLMClient] = None):
        self._provider = provider
        self.cassette = cassette
        self.real = real
        if cassette.mode != "replay" and real is None:
            raise ValueError("live/record modes need the real client")

    @property
    def provider_name(self) -> ProviderName:
        return self._provider

    async def is_healthy(self) -> bool:
        return True

    async def generate(self, messages: List[LLMMessage], model: Optional[str] = None, temperature: float = 0.7,
                       max_tokens: Optional[int] = None, timeout: Optional[float] = None,
                       json_schema: Optional[Dict[str, Any]] = None) -> LLMResponse:
        key = request_key(self._provider.value, model, temperature, bool(json_schema), messages)
        if self.cassette.mode == "replay":
            entry = self.cassette.entries.get(key)
            if entry is None:
                preview = _normalize(messages[-1].content)[:160].replace("\n", " ")
                raise CassetteMissError(f"No recorded response for {self._provider.value}:{model} key={key} "
                                        f"(last message: {preview!r}). Re-record the cassette.")
            self.cassette.used.add(key)
            if "error" in entry:
                err = entry["error"]
                if err["type"] == "timeout":
                    raise asyncio.TimeoutError(f"replayed timeout ({self._provider.value}:{model})")
                raise ReplayedProviderError(err["message"], err.get("code"))
            return LLMResponse(**entry["response"])
        assert self.real is not None
        kwargs: Dict[str, Any] = {"json_schema": json_schema} if json_schema else {}
        request = {"provider": self._provider.value, "model": model,
                   "last_message": _normalize(messages[-1].content)[:300]}
        try:
            resp = await self.real.generate(messages=messages, model=model, temperature=temperature,
                                            max_tokens=max_tokens, timeout=timeout, **kwargs)
        except asyncio.CancelledError:
            # The router's per-call timeout cancelled us: replay it as a timeout.
            if self.cassette.mode == "record":
                self.cassette.entries[key] = {"request": request, "error": {"type": "timeout"}}
            raise
        except Exception as exc:
            if self.cassette.mode == "record":
                code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                self.cassette.entries[key] = {"request": request, "error": {
                    "type": "error", "message": str(exc)[:500], "code": code if isinstance(code, int) else None}}
            raise
        if self.cassette.mode == "record":
            self.cassette.entries[key] = {"request": request, "response": resp.model_dump(mode="json")}
        return resp

    async def stream_generate(self, messages: List[LLMMessage], model: Optional[str] = None,  # type: ignore[override]
                              temperature: float = 0.7, max_tokens: Optional[int] = None,
                              timeout: Optional[float] = None) -> AsyncIterator[str]:
        # Streams are recorded as one completion and replayed in word-sized pieces.
        resp = await self.generate(messages, model=model, temperature=temperature, max_tokens=max_tokens,
                                   timeout=timeout)
        for piece in re.findall(r"\S+\s*|\s+", resp.content):
            yield piece
