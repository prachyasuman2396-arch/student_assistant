import pytest
import io
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch, MagicMock
from app.main import app
from app.api.dependencies import get_chat_user, get_current_user, get_db
from app.db.models.user import User


@pytest.fixture
def test_user():
    return User(
        id="user-123",
        email="student@dental.edu",
        hashed_password="hashed_pw",
        full_name="Dental Student Alice",
        academic_level="BDS 3rd Year",
        is_active=True,
    )


@pytest.mark.asyncio
async def test_root_and_health_endpoints():
    mock_db = AsyncMock()
    # Mock scalar to return 1 synchronously
    mock_scalar_res = MagicMock()
    mock_scalar_res.scalar.return_value = 1
    mock_scalar_res.scalar_one_or_none.return_value = "vector"
    mock_db.execute = AsyncMock(return_value=mock_scalar_res)
    app.dependency_overrides[get_db] = lambda: mock_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Test Root
        root_res = await client.get("/")
        assert root_res.status_code == 200
        assert "Study & Research Assistant" in root_res.json()["message"]

        # Test Health
        health_res = await client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["database"] == "connected"
        assert health_res.json()["pgvector_extension"] == "installed"
        assert health_res.json()["models"]["embed_dimension"] == 1024

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_auth_me_protected_endpoint(test_user):
    app.dependency_overrides[get_current_user] = lambda: test_user
    mock_db = AsyncMock()
    app.dependency_overrides[get_db] = lambda: mock_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/v1/auth/me")
        assert res.status_code == 200
        data = res.json()
        assert data["email"] == "student@dental.edu"
        assert data["academic_level"] == "BDS 3rd Year"

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint_invocation(test_user):
    from app.graph.runtime import get_runtime
    from tests.test_streaming import make_runtime

    app.dependency_overrides[get_current_user] = lambda: test_user
    app.dependency_overrides[get_chat_user] = lambda: test_user
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    app.dependency_overrides[get_runtime] = lambda: make_runtime()

    with patch("app.api.v1.chat.ConversationRepository") as mock_repo_cls:
        mock_repo = MagicMock()
        mock_conv = MagicMock()
        mock_conv.id = "conv-123"
        mock_repo.get_by_id = AsyncMock(return_value=mock_conv)
        mock_repo.create = AsyncMock(return_value=mock_conv)
        mock_repo.add_message = AsyncMock()
        mock_repo.get_messages = AsyncMock(return_value=[])
        mock_repo_cls.return_value = mock_repo

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post("/api/v1/chat", json={"message": "What is the endodontic smear layer composed of?"})
            assert res.status_code == 200
            data = res.json()
            assert data["message"].startswith("Quantum entanglement")  # the scripted answer
            assert data["provider"] == "gemini"
            assert data["conversation_id"] == "conv-123"

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_document_upload_rejects_non_pdf(test_user):
    app.dependency_overrides[get_current_user] = lambda: test_user
    mock_db = AsyncMock()
    app.dependency_overrides[get_db] = lambda: mock_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("notes.txt", io.BytesIO(b"Dental notes in text"), "text/plain")}
        res = await client.post("/api/v1/documents/upload", files=files)
        assert res.status_code == 400
        assert "Only PDF files are supported" in res.json()["detail"]

    app.dependency_overrides.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    ["who is sristi biswal", "Who Is Sristi Biswal?", "WHO IS SRISTI BISWAL"],
)
async def test_custom_reply_sristi_biswal_case_insensitive(test_user, question):
    from app.api.v1.chat import SRISTI_BISWAL_REPLY
    from app.graph.runtime import get_runtime
    from tests.test_streaming import make_runtime

    app.dependency_overrides[get_current_user] = lambda: test_user
    app.dependency_overrides[get_chat_user] = lambda: test_user
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    app.dependency_overrides[get_runtime] = lambda: make_runtime()

    with patch("app.api.v1.chat.ConversationRepository") as mock_repo_cls, patch(
        "app.api.v1.chat._save_assistant_message", new_callable=AsyncMock
    ):
        mock_repo = MagicMock()
        mock_conv = MagicMock()
        mock_conv.id = "conv-sristi"
        mock_repo.create = AsyncMock(return_value=mock_conv)
        mock_repo.add_message = AsyncMock()
        mock_repo.get_messages = AsyncMock(return_value=[])
        mock_repo_cls.return_value = mock_repo

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post("/api/v1/chat", json={"message": question, "stream": False})
            assert res.status_code == 200
            assert res.json()["message"] == SRISTI_BISWAL_REPLY

            stream_res = await client.post("/api/v1/chat", json={"message": question, "stream": True})
            assert stream_res.status_code == 200
            assert SRISTI_BISWAL_REPLY.splitlines()[0] in stream_res.text

    app.dependency_overrides.clear()
