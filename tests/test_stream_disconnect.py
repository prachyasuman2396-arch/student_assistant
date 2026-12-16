"""Phase 7.1: when the student closes the tab mid-answer, the graph run is cancelled."""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

from app.api.dependencies import get_chat_user, get_current_user, get_db
from app.api.v1.chat import stream_until_disconnect
from app.db.models.conversation import Conversation
from app.db.repositories.conversation_repo import ConversationRepository
from app.graph.runtime import get_runtime
from app.main import app
from tests.test_streaming import make_runtime


async def test_helper_cancels_the_producer_when_the_client_is_gone():
    cancelled = asyncio.Event()

    async def slow_events():
        yield "first"
        try:
            await asyncio.sleep(30)  # e.g. a long planner/retrieval step with nothing to send
            yield "never"
        except asyncio.CancelledError:
            cancelled.set()
            raise

    gone = {"value": False}

    async def is_disconnected():
        return gone["value"]

    out = []
    async for item in stream_until_disconnect(slow_events(), is_disconnected, poll_interval=0.05):
        out.append(item)
        gone["value"] = True
    assert out == ["first"]
    assert cancelled.is_set()


async def test_helper_passes_everything_through_when_connected():
    async def events():
        for i in range(3):
            await asyncio.sleep(0.01)
            yield i

    async def connected():
        return False

    assert [i async for i in stream_until_disconnect(events(), connected, poll_interval=0.001)] == [0, 1, 2]


async def test_chat_stream_cancels_the_graph_and_saves_nothing_on_disconnect():
    graph_cancelled = asyncio.Event()

    async def astream(state, config, stream_mode=None):
        yield ("updates", {"memory_retrieval": {}})
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            graph_cancelled.set()
            raise
        yield ("updates", {"result_aggregator": {"final_answer": "late"}})

    graph = MagicMock()
    graph.astream = astream
    runtime = make_runtime(graph=graph)
    user = MagicMock(id="u-1", academic_level="BDS")
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_chat_user] = lambda: user
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    app.dependency_overrides[get_runtime] = lambda: runtime

    body = json.dumps({"message": "hi", "conversation_id": "c1", "stream": True}).encode()
    sent, disconnect = [], asyncio.Event()
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and b"memory_retrieval" in message.get("body", b""):
            disconnect.set()  # the student closes the tab after the first status event

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/api/v1/chat", "raw_path": b"/api/v1/chat",
             "query_string": b"", "root_path": "", "headers": [(b"content-type", b"application/json")],
             "client": ("127.0.0.1", 1), "server": ("test", 80)}
    conv = Conversation(id="c1", user_id="u-1", title="t")
    try:
        with patch.object(ConversationRepository, "get_by_id", AsyncMock(return_value=conv)), \
             patch.object(ConversationRepository, "add_message", AsyncMock()) as add_message, \
             patch.object(ConversationRepository, "get_messages", AsyncMock(return_value=[])), \
             patch("app.api.v1.chat.remember_turn", AsyncMock()) as remember:
            await asyncio.wait_for(app(scope, receive, send), timeout=10)
    finally:
        app.dependency_overrides.clear()

    assert graph_cancelled.is_set()
    roles = [c.kwargs["role"] for c in add_message.await_args_list]
    assert roles == ["user"]  # no assistant message for an abandoned turn
    assert remember.await_args.args[1] is None  # nothing to remember
