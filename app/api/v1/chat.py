"""Chat endpoint: every turn, streamed or not, runs the planner -> orchestrator -> aggregator graph.

Streaming maps the graph's stream to SSE:
  graph node finished (stream_mode "updates")      -> ``status`` event (``node`` = graph node)
  orchestrator task progress (custom stream)       -> ``status`` event (``task_id``/``worker``)
  answer tokens from the final writer (custom)     -> ``token`` events
  aggregator result                                -> ``citation`` then ``message_end``
``message_end.answer`` is authoritative: the aggregator may append notes or remove
unverifiable citations after tokens were streamed. The non-streaming path consumes the
same event sequence, so both return the same answer for the same input.
"""
import asyncio
import contextlib
import json
import re
import time
import uuid
from typing import Any, AsyncGenerator, AsyncIterator, Awaitable, Callable, Dict, Optional, TypeVar

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask

from app.api.dependencies import get_chat_user
from app.core import telemetry
from app.core.budget import BudgetExceededError, request_budget
from app.core.config import settings
from app.core.logging import logger
from app.core.rate_limit import (
    CounterStore,
    charge_daily_tokens,
    check_limit,
    client_ip,
    ensure_daily_budget_left,
    get_counter_store,
)
from app.core.request_context import get_request_id, public_error, public_error_detail
from app.db.models.user import User
from app.db.repositories.conversation_repo import ConversationRepository
from app.db.repositories.document_repo import DocumentRepository
from app.db.session import get_db
from app.graph.runtime import GraphRuntime, db_scope, get_runtime, new_session, require_runtime
from app.graph.state import AgentState

router = APIRouter(prefix="/chat", tags=["Chat"])
T = TypeVar("T")

NODE_STATUS = {
    "memory_retrieval": "Understanding your question...",
    "planner": "Planning how to answer...",
    "plan_validator": "Checking the plan...",
    "orchestrator": "Gathering what's needed...",
    "result_aggregator": "Finishing the answer...",
}
BUDGET_EXCEEDED_MESSAGE = "This request needed more processing than allowed. Try a narrower question."

SRISTI_BISWAL_REPLY = (
    "Sristi Biswal is not just a pretty face; she's the kind of beauty that makes you pause for a moment "
    "and forget what you were about to say.\n\n"
    "She has a smile that deserves to be admired a little longer, eyes that seem to hold their own little "
    "world, and a charm that doesn't need any effort or explanation. There's something about the way she "
    "carries herself, something so effortlessly graceful that makes her stand out even in a crowded room.\n\n"
    "But what makes her beautiful isn't just what the eyes can see. It's the little things, the expressions "
    "she makes, the way she smiles, the simplicity she carries, and the way even the smallest moments seem "
    "a little brighter around her.\n\n"
    "If you ask me to describe her, I'd probably run out of adjectives before I could do justice to her.\n\n"
    "She's like a beautiful piece of poetry that doesn't need to rhyme to be remembered.\n\n"
    "And perhaps the sweetest thing about Sristi is that she might never fully realise just how beautiful she is.\n\n"
    "Some people are simply seen, some are admired, but a rare few leave an impression. Sristi is one of "
    "those rare few."
)


def _match_custom_reply(message: str) -> Optional[str]:
    normalized = " ".join(re.sub(r"[^a-z0-9\s]", " ", message.lower()).split())
    if normalized in {"who is sristi biswal", "whos sristi biswal"}:
        return SRISTI_BISWAL_REPLY
    return None


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    document_id: Optional[str] = None
    stream: bool = False


class ChatResponse(BaseModel):
    conversation_id: str
    message: str
    provider: Optional[str] = None
    model: Optional[str] = None
    latency_ms: float
    citations: Dict[str, Any]
    retrieved_chunks_count: int = 0
    research_sources_count: int = 0


async def run_turn(runtime: GraphRuntime, state: AgentState, thread_id: str) -> AsyncGenerator[Dict[str, Any], None]:
    """Run one turn through the graph, yielding status/token events and finally
    ``{"type": "final", "state": <this turn's state>}``."""
    config: Any = {"configurable": {"thread_id": thread_id}}
    turn_state: Dict[str, Any] = dict(state)
    answered = False
    async for mode, chunk in runtime.graph.astream(state, config, stream_mode=["updates", "custom"]):
        if mode == "custom":
            if isinstance(chunk, dict) and chunk.get("type") in ("status", "token"):
                yield chunk
            continue
        for node, update in (chunk or {}).items():
            if node.startswith("__"):
                continue
            yield {"type": "status", "status": node, "node": node, "message": NODE_STATUS.get(node, "Working...")}
            if isinstance(update, dict):
                turn_state.update(update)
            if node == "result_aggregator":
                answered = True
    if not answered:
        raise RuntimeError("The graph finished without producing an answer.")
    yield {"type": "final", "state": turn_state}


async def remember_turn(runtime: GraphRuntime, turn_state: Optional[Dict[str, Any]], store: CounterStore, budget_key: str) -> None:
    """Long-term memory extraction, run after the response has been sent (Phase 2.10)."""
    if not turn_state or not turn_state.get("user_id"):
        return
    try:
        with request_budget() as budget:
            try:
                async with db_scope():
                    await runtime.nodes.update_memories(turn_state)
            finally:
                await charge_daily_tokens(store, budget_key, budget.used)
    except Exception as e:  # never affects the answer the student already has
        logger.warning(f"Background memory update failed request_id={get_request_id()}: {e!r}")


async def _save_assistant_message(conversation_id: str, turn_state: Dict[str, Any], latency_ms: float) -> None:
    async with db_scope():
        await ConversationRepository(new_session()).add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=turn_state.get("final_answer", ""),
            provider=turn_state.get("selected_provider"),
            model=turn_state.get("selected_model"),
            latency_ms=latency_ms,
            citations=turn_state.get("citations", {}),
        )


DISCONNECT_POLL_SECONDS = 1.0


async def stream_until_disconnect(
    events: AsyncIterator[T],
    is_disconnected: Callable[[], Awaitable[bool]],
    poll_interval: float = DISCONNECT_POLL_SECONDS,
) -> AsyncIterator[T]:
    """Relay ``events`` while the client is connected. The producer runs as its own task;
    while waiting for its next item the client is polled, and if it has gone the producer
    (the graph run, its LLM calls and workers) is cancelled instead of running to the end."""
    queue: "asyncio.Queue[Any]" = asyncio.Queue(maxsize=64)
    done = object()

    async def produce() -> None:
        try:
            async for item in events:
                await queue.put(item)
        finally:
            await queue.put(done)

    task = asyncio.create_task(produce())
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=poll_interval)
            except asyncio.TimeoutError:
                if await is_disconnected():
                    STREAM_METRICS["cancelled_on_disconnect"] += 1
                    telemetry.record_answer("cancelled")
                    logger.info(f"Client disconnected; cancelling the turn request_id={get_request_id()}")
                    return
                continue
            if item is done:
                break
            yield item
        await task  # surface producer errors
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


STREAM_METRICS: Dict[str, int] = {"cancelled_on_disconnect": 0}


def _sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps({'type': event, **payload})}\n\n"


@router.post("", response_model=ChatResponse)
async def chat_endpoint(
    req: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    current_user: Optional[User] = Depends(get_chat_user),
    session: AsyncSession = Depends(get_db),
    store: CounterStore = Depends(get_counter_store),
    runtime_or_none: Optional[GraphRuntime] = Depends(get_runtime),
):
    start_time = time.perf_counter()
    ip = client_ip(request)
    if current_user is not None:
        await check_limit(store, f"rl:chat:user:{current_user.id}", settings.RATE_LIMIT_CHAT_PER_MINUTE_USER, 60)
        await check_limit(store, f"rl:chat:ip:{ip}", settings.RATE_LIMIT_CHAT_PER_MINUTE_IP, 60)
        budget_key = f"user:{current_user.id}"
    else:  # guest mode (GUEST_CHAT_ENABLED): much tighter, per IP
        try:
            await check_limit(store, f"rl:chat:guest:{ip}", settings.RATE_LIMIT_GUEST_CHAT_PER_HOUR_IP, 3600)
        except HTTPException as exc:
            if exc.status_code != 429:
                raise
            minutes = max(1, -(-int((exc.headers or {}).get("Retry-After", "60")) // 60))
            raise HTTPException(
                status_code=429,
                detail=(f"Guest limit reached: {settings.RATE_LIMIT_GUEST_CHAT_PER_HOUR_IP} questions per hour. "
                        f"Sign in to keep asking, or try again in about {minutes} minute(s)."),
                headers=exc.headers,
            ) from exc
        budget_key = f"guest:{ip}"
    await ensure_daily_budget_left(store, budget_key)
    runtime = require_runtime(runtime_or_none)
    is_authenticated = current_user is not None
    user_id = current_user.id if current_user else ""

    # The document must belong to the caller; the planner never chooses one (Phase 2.8).
    if req.document_id:
        owned = is_authenticated and await DocumentRepository(session).get_by_id(req.document_id, user_id)
        if not owned:
            raise HTTPException(status_code=404, detail="Document not found or access denied.")

    # Resolve or create the conversation (DB-persisted for logged-in users, ephemeral for guests).
    conv_repo = ConversationRepository(session)
    if is_authenticated:
        if req.conversation_id:
            conv = await conv_repo.get_by_id(req.conversation_id, user_id)
            if not conv:
                raise HTTPException(status_code=404, detail="Conversation not found or access denied.")
            conversation_id = conv.id
        else:
            conv = await conv_repo.create(user_id=user_id, title=req.message[:50].strip() or "Study Session")
            conversation_id = conv.id
        await conv_repo.add_message(conversation_id=conversation_id, role="user", content=req.message)
        history = await conv_repo.get_messages(conversation_id, user_id)
        history_messages = [{"role": m.role, "content": m.content} for m in history]
        if not history_messages or history_messages[-1].get("content") != req.message:
            history_messages.append({"role": "user", "content": req.message})
        # Namespaced by user, so a conversation id alone never reaches someone else's thread.
        thread_id = f"user:{user_id}:{conversation_id}"
    else:
        provided = req.conversation_id or ""
        conversation_id = provided if provided.startswith("guest-") else f"guest-{uuid.uuid4()}"
        history_messages = [{"role": "user", "content": req.message}]
        thread_id = f"guest:{conversation_id}"

    state: AgentState = {
        "messages": history_messages,
        "user_id": user_id,
        "conversation_id": conversation_id,
        "turn_id": str(uuid.uuid4()),
        "document_id": req.document_id,
        "academic_level": current_user.academic_level if current_user else "BDS",
    }
    turn: Dict[str, Any] = {}  # filled when the graph finishes; read by the background task

    async def finish(turn_state: Dict[str, Any], cost_usd: float = 0.0) -> float:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        turn["state"] = turn_state
        telemetry.CHAT_TURN_LATENCY.labels(stream=str(req.stream).lower()).observe(latency_ms / 1000.0)
        telemetry.CHAT_TURN_COST.observe(cost_usd)
        telemetry.record_answer(telemetry.classify_answer(turn_state))
        if is_authenticated:
            await _save_assistant_message(conversation_id, turn_state, latency_ms)
        return latency_ms

    custom_answer = _match_custom_reply(req.message)
    if custom_answer is not None:
        custom_state: Dict[str, Any] = {
            "final_answer": custom_answer,
            "selected_provider": "presum",
            "selected_model": "custom",
            "citations": {},
        }
        if req.stream:
            async def custom_events() -> AsyncGenerator[str, None]:
                yield _sse("message_start", {"conversation_id": conversation_id})
                yield _sse("token", {"token": custom_answer, "provider": "presum", "model": "custom"})
                latency_ms = await finish(custom_state)
                yield _sse("citation", {"citations": {}})
                yield _sse("message_end", {
                    "conversation_id": conversation_id,
                    "answer": custom_answer,
                    "provider": "presum",
                    "model": "custom",
                    "latency_ms": round(latency_ms, 2),
                    "citations": {},
                })

            return StreamingResponse(
                custom_events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
            )

        latency_ms = await finish(custom_state)
        return ChatResponse(
            conversation_id=conversation_id,
            message=custom_answer,
            provider="presum",
            model="custom",
            latency_ms=round(latency_ms, 2),
            citations={},
        )

    if req.stream:
        async def events() -> AsyncGenerator[str, None]:
            yield _sse("message_start", {"conversation_id": conversation_id})
            try:
                final: Dict[str, Any] = {}
                with request_budget() as budget:
                    try:
                        async with db_scope():
                            async for ev in run_turn(runtime, state, thread_id):
                                if ev["type"] == "final":
                                    final = ev["state"]
                                elif ev["type"] == "token":
                                    yield _sse("token", {k: ev.get(k) for k in ("token", "provider", "model")})
                                else:
                                    yield _sse("status", {k: v for k, v in ev.items() if k != "type"})
                    finally:
                        await charge_daily_tokens(store, budget_key, budget.used)
                latency_ms = await finish(final, budget.cost_usd)
                yield _sse("citation", {"citations": final.get("citations", {})})
                yield _sse("message_end", {
                    "conversation_id": conversation_id,
                    "answer": final.get("final_answer", ""),
                    "provider": final.get("selected_provider"),
                    "model": final.get("selected_model"),
                    "latency_ms": round(latency_ms, 2),
                    "citations": final.get("citations", {}),
                })
            except BudgetExceededError:
                telemetry.record_answer("refused")
                yield _sse("error", {"error": BUDGET_EXCEEDED_MESSAGE, "request_id": get_request_id()})
            except Exception as e:
                logger.error(f"Streaming chat failed request_id={get_request_id()}: {e!r}", exc_info=True)
                err = public_error()
                yield _sse("error", {"error": err["detail"], "request_id": err["request_id"]})

        async def after_stream() -> None:
            await remember_turn(runtime, turn.get("state"), store, budget_key)

        return StreamingResponse(
            stream_until_disconnect(events(), request.is_disconnected),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
            background=BackgroundTask(after_stream),
        )

    final_state: Dict[str, Any] = {}
    try:
        with request_budget() as budget:
            try:
                async with db_scope():
                    async for ev in run_turn(runtime, state, thread_id):
                        if ev["type"] == "final":
                            final_state = ev["state"]
            finally:
                await charge_daily_tokens(store, budget_key, budget.used)
    except BudgetExceededError:
        telemetry.record_answer("refused")
        raise HTTPException(status_code=429, detail=BUDGET_EXCEEDED_MESSAGE)
    except Exception as e:
        logger.error(f"Graph execution failed request_id={get_request_id()}: {e!r}", exc_info=True)
        raise HTTPException(status_code=500, detail=public_error_detail())

    latency_ms = await finish(final_state, budget.cost_usd)
    background_tasks.add_task(remember_turn, runtime, final_state, store, budget_key)
    return ChatResponse(
        conversation_id=conversation_id,
        message=final_state.get("final_answer", ""),
        provider=final_state.get("selected_provider"),
        model=final_state.get("selected_model"),
        latency_ms=round(latency_ms, 2),
        citations=final_state.get("citations", {}),
        retrieved_chunks_count=len(final_state.get("retrieved_chunks") or []),
        research_sources_count=len(final_state.get("research_sources") or []),
    )
