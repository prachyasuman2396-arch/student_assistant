import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.api.dependencies import get_current_user, get_db
from app.db.models.user import User
from app.db.models.profile import UserProfile
from app.db.models.memory.semantic import SemanticMemory
from app.db.repositories.profile_repo import ProfileRepository


@pytest.fixture
def student_user_1():
    return User(
        id="usr-stud-001",
        email="alex@university.edu",
        hashed_password="pw",
        full_name="Alex Rivera",
        academic_level="Undergraduate",
        is_active=True,
    )


@pytest.fixture
def student_user_2():
    return User(
        id="usr-stud-002",
        email="sam@university.edu",
        hashed_password="pw",
        full_name="Sam Patel",
        academic_level="Graduate",
        is_active=True,
    )


@pytest.mark.asyncio
async def test_profile_repository_create_and_update():
    session = AsyncMock()

    # Simulate no existing profile first
    mock_res_empty = MagicMock()
    mock_res_empty.scalar_one_or_none.return_value = None
    session.execute = AsyncMock(return_value=mock_res_empty)

    repo = ProfileRepository(session)
    profile = await repo.create_or_update(
        user_id="usr-stud-001",
        preferred_name="Alex",
        academic_institution="State University",
        academic_discipline="Computer Science",
        current_level="Senior",
        explanation_style="concise with code examples",
        learning_goals=["Master distributed algorithms", "Pass finals"],
    )

    assert profile.user_id == "usr-stud-001"
    assert profile.preferred_name == "Alex"
    assert profile.academic_discipline == "Computer Science"
    assert len(profile.learning_goals) == 2
    session.add.assert_called_once()
    session.commit.assert_called_once()

    # Simulate existing profile for update
    existing_prof = UserProfile(
        id="prof-1",
        user_id="usr-stud-001",
        preferred_name="Alex",
        academic_discipline="Computer Science",
        current_level="Senior",
        explanation_style="concise",
        learning_goals=["Master algorithms"],
    )
    mock_res_existing = MagicMock()
    mock_res_existing.scalar_one_or_none.return_value = existing_prof
    session.execute = AsyncMock(return_value=mock_res_existing)

    updated_prof = await repo.create_or_update(
        user_id="usr-stud-001",
        current_level="Master's Student",
    )
    assert updated_prof.current_level == "Master's Student"
    assert updated_prof.preferred_name == "Alex"  # preserved


@pytest.mark.asyncio
async def test_profile_api_endpoints(student_user_1):
    app.dependency_overrides[get_current_user] = lambda: student_user_1
    mock_db = AsyncMock()
    app.dependency_overrides[get_db] = lambda: mock_db

    fake_profile = UserProfile(
        id="prof-1",
        user_id=student_user_1.id,
        preferred_name="Alex",
        academic_institution="Global Tech Institute",
        academic_discipline="Data Science",
        current_level="3rd Year",
        explanation_style="Socratic",
        learning_goals=["Deep Learning", "Transformers"],
    )

    with patch.object(ProfileRepository, "get_by_user_id", new_callable=AsyncMock) as mock_get, \
         patch.object(ProfileRepository, "create_or_update", new_callable=AsyncMock) as mock_update:

        mock_get.return_value = fake_profile
        mock_update.return_value = fake_profile

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # GET /api/v1/profile
            get_res = await client.get("/api/v1/profile")
            assert get_res.status_code == 200
            assert get_res.json()["preferred_name"] == "Alex"
            assert get_res.json()["academic_discipline"] == "Data Science"

            # PUT /api/v1/profile
            put_res = await client.put(
                "/api/v1/profile",
                json={
                    "preferred_name": "Alex R.",
                    "explanation_style": "Step-by-step with analogies",
                },
            )
            assert put_res.status_code == 200

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_memories_api_endpoints(student_user_1):
    from datetime import datetime, timezone

    from app.memory import admin

    app.dependency_overrides[get_current_user] = lambda: student_user_1
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    now = datetime.now(timezone.utc)
    sample = SemanticMemory(id="mem-999", user_id=student_user_1.id, memory_type="profile_fact",
                            content="Remember prior and posterior distributions formulas",
                            content_summary="Prior and posterior formulas", confidence=0.9, is_active=True,
                            recall_count=0, created_at=now, updated_at=now)

    with patch.object(admin, "list_tier", AsyncMock(return_value=[sample])) as mock_list, \
         patch("app.memory.update.NormalizedMemoryUpdater.add_semantic_memory", AsyncMock(return_value="mem-999")) as mock_add, \
         patch.object(admin, "delete_one", AsyncMock(return_value=True)) as mock_del, \
         patch.object(admin, "delete_all_user_memory", AsyncMock(return_value={"semantic_memories": 1})) as mock_all:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            data = (await client.get("/api/v1/memories")).json()
            assert data[0]["topic"] == "Prior and posterior formulas" and data[0]["importance"] == 3

            # "remember this": legacy type names still accepted
            post_res = await client.post("/api/v1/memories",
                                         json={"memory_type": "saved_topic", "content": sample.content})
            assert post_res.status_code == 201 and post_res.json()["id"] == "mem-999"
            assert mock_add.await_args.kwargs["memory_type"] == "profile_fact"

            del_res = await client.delete("/api/v1/memories/mem-999")
            assert del_res.status_code == 200 and del_res.json()["deleted"] is True
            mock_del.assert_awaited_with(mock_del.await_args.args[0], student_user_1.id, "semantic", "mem-999")

            assert (await client.delete("/api/v1/memories/episodic/ev-1")).status_code == 204
            assert mock_del.await_args.args[2:] == ("episodic", "ev-1")

            assert (await client.delete("/api/v1/memories?confirm=yes")).status_code == 400
            mock_all.assert_not_awaited()
            ok = await client.delete("/api/v1/memories?confirm=delete-all-my-memories")
            assert ok.status_code == 200 and ok.json()["deleted"] == {"semantic_memories": 1}
            mock_all.assert_awaited_once()
            assert mock_list.await_args.args[1] == student_user_1.id

    app.dependency_overrides.clear()
