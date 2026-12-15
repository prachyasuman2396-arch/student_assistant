"""A conversation thread survives an application restart (real Postgres checkpointer)."""
import uuid

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.graph.nodes import DentalGraphNodes
from app.graph.workflow import create_study_graph
from app.main import app, lifespan
from tests.test_streaming import ANSWER, ScriptedRouter

pytestmark = pytest.mark.integration


def _graph(checkpointer):
    nodes = DentalGraphNodes(router=ScriptedRouter(), research_service=None)
    return create_study_graph(nodes, checkpointer=checkpointer)


async def test_thread_resumes_after_the_app_is_recreated():
    config = {"configurable": {"thread_id": f"it:{uuid.uuid4()}"}}

    async with lifespan(app):
        saver = app.state.graph_runtime.checkpointer
        assert isinstance(saver, AsyncPostgresSaver)
        await _graph(saver).ainvoke(
            {"messages": [{"role": "user", "content": "Explain entanglement."}], "user_id": "",
             "conversation_id": "c", "turn_id": "t1"}, config)

    async with lifespan(app):  # a fresh process would build everything again
        state = await _graph(app.state.graph_runtime.checkpointer).aget_state(config)
    assert state.values["final_answer"] == ANSWER
    assert state.values["turn_id"] == "t1"
