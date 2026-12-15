"""Progress and token events from inside graph nodes.

Nodes call ``emit``; when the graph runs with ``stream_mode`` including "custom" the
events reach the chat endpoint (and become SSE events), otherwise they are dropped.
Final-answer text is always produced through ``stream_text`` so a streamed and a
non-streamed run of the same turn go through the same code and produce the same answer.
"""
from typing import Any, Dict, Optional, Tuple

from langgraph.config import get_stream_writer


def emit(event: Dict[str, Any]) -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:  # called outside a graph run (unit tests, scripts)
        return
    writer(event)


async def stream_text(router: Any, **llm_kwargs: Any) -> Tuple[str, Optional[str], Optional[str]]:
    """Run an LLM call through the router's streaming path, emitting each token."""
    parts = []
    provider: Optional[str] = None
    model: Optional[str] = None
    async for chunk in router.stream_with_fallback(**llm_kwargs):
        token = chunk.get("token", "")
        provider = chunk.get("provider", provider)
        model = chunk.get("model", model)
        parts.append(token)
        emit({"type": "token", "token": token, "provider": provider, "model": model})
    return "".join(parts), provider, model
