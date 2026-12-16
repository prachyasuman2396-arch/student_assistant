from unittest.mock import AsyncMock, MagicMock
import pytest
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_current_user, get_db
from app.db.models.user import User
from app.main import app
from app.memory.retrieval import NormalizedMemoryRetriever


@pytest.mark.asyncio
async def test_api_memory_endpoint_enforces_jwt_user_isolation():
    user_a = User(
        id="tenant-user-A",
        email="a@dental.edu",
        hashed_password="pw",
        is_active=True,
    )
    mock_db = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = []
    mock_db.execute = AsyncMock(return_value=mock_res)

    app.dependency_overrides[get_current_user] = lambda: user_a
    app.dependency_overrides[get_db] = lambda: mock_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/v1/memory/semantic")
        assert res.status_code == 200
        assert res.json() == []

    app.dependency_overrides.clear()

    # Verify SQL statement filtered by semantic_memories.user_id
    stmt_sql = str(mock_db.execute.call_args.args[0])
    assert "semantic_memories.user_id" in stmt_sql


@pytest.mark.asyncio
async def test_memory_retriever_cross_tenant_returns_empty():
    mock_db = AsyncMock()
    mock_res = MagicMock()
    mock_res.all.return_value = []
    mock_db.execute = AsyncMock(return_value=mock_res)

    retriever = NormalizedMemoryRetriever(session=mock_db)
    ctx = await retriever.retrieve(user_id="tenant-user-B", query="pulpitis")

    assert ctx.semantic_memories == []
    assert ctx.procedural_memories == [] and ctx.episodic_memories == []
    assert mock_db.execute.call_count == 3  # semantic, episodic, procedural
    for call in mock_db.execute.call_args_list:
        sql = str(call.args[0])
        assert "user_id" in sql
