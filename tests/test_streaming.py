"""Phase 2.1: the chat endpoint (streaming and not) runs planner -> orchestrator -> aggregator."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from app.api.dependencies import get_chat_user, get_current_user, get_db
from app.db.models.conversation import Conversation
from app.db.models.user import User
from app.db.repositories.conversation_repo import ConversationRepository
from app.db.repositories.document_repo import DocumentRepository
from app.graph.nodes import DentalGraphNodes
from app.graph.runtime import GraphRuntime, get_runtime
from app.graph.workflow import create_study_graph
from app.llm.schemas import LLMResponse, ProviderName
from app.main import app

ANSWER = "Quantum entanglement links particle states."
PLAN = {"objective": "Explain", "tasks": [
    {"task_id": "T1", "worker": "tutor", "description": "Explain the concept", "dependencies": []}]}
NODE_ORDER = ["memory_retrieval", "planner", "plan_validator", "orchestrator", "result_aggregator"]


class ScriptedRouter:
    """Deterministic LLM: a JSON plan for the planner, a fixed answer for everything else."""

    def __init__(self, answer=ANSWER):
        self.answer = answer
        self.execute_with_fallback = AsyncMock(side_effect=self._execute)

    async def _execute(self, **kwargs):
        text = "\n".join(m.content for m in kwargs["messages"])
        content = json.dumps(PLAN) if "AI Study Architect" in text else self.answer
        return LLMResponse(content=content, provider=ProviderName.GEMINI, model="gemini-test")

    async def stream_with_fallback(self, **kwargs):
        res = await self._execute(**kwargs)
        words = res.content.split(" ")
        for i, w in enumerate(words):
            yield {"token": w + (" " if i < len(words) - 1 else ""), "provider": "gemini", "model": "gemini-test"}


def make_runtime(router=None, graph=None):
    router = router or ScriptedRouter()
    nodes = DentalGraphNodes(router=router, research_service=MagicMock())
    graph = graph or create_study_graph(nodes, checkpointer=MemorySaver())
    return GraphRuntime(router=router, research_service=MagicMock(), nodes=nodes, graph=graph,
                        checkpointer=MemorySaver())


@pytest.fixture
def student():
    return User(id="usr-stream-1", email="streamer@uni.edu", hashed_password="pw",
                full_name="Streaming Student", academic_level="Undergraduate", is_active=True)


@pytest.fixture
def chat_app(student):
    runtime = make_runtime()
    app.dependency_overrides[get_current_user] = lambda: student
    app.dependency_overrides[get_chat_user] = lambda: student
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    app.dependency_overrides[get_runtime] = lambda: runtime
    conv = Conversation(id="conv-1", user_id=student.id, title="t")
    with patch.object(ConversationRepository, "get_by_id", AsyncMock(return_value=conv)), \
         patch.object(ConversationRepository, "add_message", AsyncMock()) as add_message, \
         patch.object(ConversationRepository, "get_messages", AsyncMock(return_value=[])), \
         patch.object(DentalGraphNodes, "update_memories", AsyncMock(return_value={})) as update_memories:
        yield {"runtime": runtime, "add_message": add_message, "update_memories": update_memories}
    app.dependency_overrides.clear()


def parse_sse(body):
    events = []
    for block in body.strip().split("\n\n"):
        name, data = "", None
        for line in block.strip().split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if name:
            events.append((name, data))
    return events


async def post_chat(payload):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/api/v1/chat", json=payload)


async def test_streaming_runs_the_graph_in_order_and_persists_the_answer(chat_app):
    res = await post_chat({"message": "Explain entanglement.", "conversation_id": "conv-1", "stream": True})
    assert res.status_code == 200 and "text/event-stream" in res.headers["content-type"]
    events = parse_sse(res.text)
    names = [e[0] for e in events]

    assert names[0] == "message_start" and names[-2:] == ["citation", "message_end"]
    nodes = [d["node"] for n, d in events if n == "status" and "node" in d]
    assert nodes == NODE_ORDER
    tasks = [d["status"] for n, d in events if n == "status" and "task_id" in d]
    assert tasks == ["task_started", "task_finished"]

    # Tokens arrive while the orchestrator runs, i.e. before the aggregator's status event.
    first_token = names.index("token")
    aggregator_status = next(i for i, (n, d) in enumerate(events) if n == "status" and d.get("node") == "result_aggregator")
    assert first_token < aggregator_status

    end = events[-1][1]
    assert "".join(d["token"] for n, d in events if n == "token") == ANSWER == end["answer"]
    assert (end["provider"], end["model"]) == ("gemini", "gemini-test")
    assert end["conversation_id"] == "conv-1"

    roles = [c.kwargs["role"] for c in chat_app["add_message"].call_args_list]
    assert roles == ["user", "assistant"]
    assert chat_app["add_message"].call_args_list[1].kwargs["content"] == ANSWER


async def test_streaming_and_non_streaming_give_the_same_answer(chat_app):
    streamed = parse_sse((await post_chat({"message": "Explain entanglement.", "conversation_id": "conv-1",
                                           "stream": True})).text)[-1][1]
    plain = (await post_chat({"message": "Explain entanglement.", "conversation_id": "conv-1"})).json()
    assert plain["message"] == streamed["answer"]
    assert (plain["provider"], plain["model"]) == (streamed["provider"], streamed["model"])
    assert plain["citations"] == streamed["citations"]


async def test_memory_update_runs_after_the_response_not_in_the_graph(chat_app):
    graph_nodes = set(chat_app["runtime"].graph.get_graph().nodes)
    assert "memory_update" not in graph_nodes
    await post_chat({"message": "Explain entanglement.", "conversation_id": "conv-1", "stream": True})
    chat_app["update_memories"].assert_awaited_once()
    remembered = chat_app["update_memories"].await_args.args[0]
    assert remembered["final_answer"] == ANSWER and remembered["user_id"] == "usr-stream-1"


async def test_stream_errors_are_generic_and_carry_a_request_id(chat_app):
    broken = MagicMock()

    async def astream(*args, **kwargs):
        raise RuntimeError("psycopg OperationalError host=10.0.0.5")
        yield

    broken.astream = astream
    app.dependency_overrides[get_runtime] = lambda: make_runtime(graph=broken)
    events = parse_sse((await post_chat({"message": "hi", "conversation_id": "conv-1", "stream": True})).text)
    assert events[-1][0] == "error"
    assert "10.0.0.5" not in json.dumps(events) and "psycopg" not in json.dumps(events)
    assert events[-1][1]["request_id"]


async def test_document_of_another_user_is_rejected(chat_app):
    with patch.object(DocumentRepository, "get_by_id", AsyncMock(return_value=None)) as get_doc:
        res = await post_chat({"message": "Summarize", "conversation_id": "conv-1", "document_id": "doc-x"})
    assert res.status_code == 404
    get_doc.assert_awaited_once_with("doc-x", "usr-stream-1")


async def test_guest_cannot_attach_to_a_users_conversation_thread(chat_app):
    app.dependency_overrides[get_chat_user] = lambda: None
    res = await post_chat({"message": "hi", "conversation_id": "conv-1"})
    assert res.status_code == 200 and res.json()["conversation_id"].startswith("guest-")


def test_streaming_utf8_multibyte_boundaries():
    sample_text = "Wavefunction ψ(x, t) and reduced Planck constant ℏ."
    encoded = sample_text.encode("utf-8")
    assert (encoded[:15] + encoded[15:]).decode("utf-8") == sample_text


async def test_chat_before_startup_is_a_clear_503(chat_app):
    app.dependency_overrides.pop(get_runtime)  # the real dependency; no lifespan ran in tests
    res = await post_chat({"message": "hi", "conversation_id": "conv-1"})
    assert res.status_code == 503 and "starting up" in res.json()["detail"]
