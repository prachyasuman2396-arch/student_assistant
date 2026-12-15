"""Short-lived access tokens, rotating refresh cookie, revocation and CORS."""
from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from jose import jwt
from pydantic import ValidationError

from app.api.dependencies import get_db
from app.core.config import Settings, settings
from app.core.security import create_access_token, create_refresh_token, get_password_hash
from app.db.models.user import User
from app.db.repositories.user_repo import UserRepository
from app.main import app

PASSWORD = "correct horse battery staple"
COOKIE = settings.REFRESH_COOKIE_NAME


@pytest.fixture
def alice():
    return User(id="u-1", email="alice@dental.edu", hashed_password=get_password_hash(PASSWORD),
                full_name="Alice", academic_level="BDS", is_active=True, token_version=0)


@pytest.fixture
async def client(alice):
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    with patch.object(UserRepository, "get_by_email", AsyncMock(return_value=alice)), \
         patch.object(UserRepository, "get_by_id", AsyncMock(return_value=alice)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    app.dependency_overrides.clear()


async def login(client):
    res = await client.post("/api/v1/auth/login", json={"email": "alice@dental.edu", "password": PASSWORD})
    assert res.status_code == 200, res.text
    return res


async def test_login_returns_short_lived_access_token_and_httponly_refresh_cookie(client):
    res = await login(client)
    body = res.json()
    claims = jwt.get_unverified_claims(body["access_token"])
    assert claims["type"] == "access" and claims["exp"] - claims["iat"] == 15 * 60
    assert body["expires_in"] == 900

    cookie = res.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE}=")
    assert "HttpOnly" in cookie and "Path=/api/v1/auth" in cookie and "SameSite=strict" in cookie
    assert body["access_token"] not in cookie


async def test_refresh_rotates_and_reuse_revokes_everything(client, alice):
    first = await login(client)
    old_refresh = first.cookies[COOKIE]

    rotated = await client.post("/api/v1/auth/refresh")
    assert rotated.status_code == 200
    new_refresh = rotated.cookies[COOKIE]
    assert new_refresh != old_refresh

    # Replay the already-used refresh token: treated as theft, all sessions revoked.
    client.cookies.set(COOKIE, old_refresh, path="/api/v1/auth")
    replay = await client.post("/api/v1/auth/refresh")
    assert replay.status_code == 401
    assert alice.token_version == 1

    # Neither the rotated refresh token nor the earlier access token works now.
    client.cookies.set(COOKIE, new_refresh, path="/api/v1/auth")
    assert (await client.post("/api/v1/auth/refresh")).status_code == 401
    me = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {rotated.json()['access_token']}"})
    assert me.status_code == 401


async def test_refresh_without_cookie_is_401(client):
    assert (await client.post("/api/v1/auth/refresh")).status_code == 401


async def test_logout_all_revokes_access_tokens(client, alice):
    token = (await login(client)).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert (await client.get("/api/v1/auth/me", headers=headers)).status_code == 200
    assert (await client.post("/api/v1/auth/logout-all", headers=headers)).status_code == 204
    assert (await client.get("/api/v1/auth/me", headers=headers)).status_code == 401


async def test_logout_burns_the_refresh_token(client):
    res = await login(client)
    refresh = res.cookies[COOKIE]
    assert (await client.post("/api/v1/auth/logout")).status_code == 204
    client.cookies.set(COOKIE, refresh, path="/api/v1/auth")
    assert (await client.post("/api/v1/auth/refresh")).status_code == 401


async def test_refresh_token_is_not_a_bearer_credential(client, alice):
    refresh, _, _ = create_refresh_token(alice.id, 0)
    res = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {refresh}"})
    assert res.status_code == 401


async def test_legacy_untyped_and_expired_tokens_rejected(client):
    legacy = jwt.encode({"sub": "u-1"}, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)
    expired = create_access_token({"sub": "u-1"}, expires_delta=timedelta(seconds=-1))
    for tok in (legacy, expired):
        res = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert res.status_code == 401


async def test_refresh_cookie_is_secure_outside_development(client, monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    res = await login(client)
    assert "Secure" in res.headers["set-cookie"]


def test_wildcard_cors_origin_is_rejected():
    with pytest.raises(ValidationError, match="CORS_ORIGINS"):
        Settings(_env_file=None, CORS_ORIGINS="*")


async def test_cors_only_echoes_configured_origins():
    allowed = settings.CORS_ORIGINS[0]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        ok = await c.options("/api/v1/auth/login", headers={
            "Origin": allowed, "Access-Control-Request-Method": "POST"})
        evil = await c.options("/api/v1/auth/login", headers={
            "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert ok.headers["access-control-allow-origin"] == allowed
    assert ok.headers["access-control-allow-credentials"] == "true"
    assert "access-control-allow-origin" not in evil.headers
