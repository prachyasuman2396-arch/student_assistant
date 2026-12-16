"""Startup refuses insecure secrets outside development; clients never see internals."""
import pytest
from fastapi import APIRouter
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.core.config import INSECURE_DEFAULT_SECRETS, Settings

STRONG = "k" * 48
DB_PW = "p" * 24
SECURE_INFRA = {
    "DATABASE_URL": f"postgresql+asyncpg://app:{DB_PW}@db:5432/x",
    "DATABASE_SYNC_URL": f"postgresql+psycopg://app:{DB_PW}@db:5432/x",
    "REDIS_URL": "redis://:r3dis-pass@redis:6379/0",
    "CELERY_BROKER_URL": "redis://:r3dis-pass@redis:6379/1",
    "CELERY_RESULT_BACKEND": "redis://:r3dis-pass@redis:6379/2",
    "EMBED_BACKEND": "model",
    "RERANK_BACKEND": "model",
}


@pytest.mark.parametrize("env", ["production", "staging", "prod"])
@pytest.mark.parametrize("secret", sorted(INSECURE_DEFAULT_SECRETS) + ["short-but-custom-secret"])
def test_non_development_refuses_default_or_short_jwt_secret(env, secret):
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(_env_file=None, ENVIRONMENT=env, JWT_SECRET_KEY=secret)


def test_non_development_accepts_strong_secret():
    s = Settings(_env_file=None, ENVIRONMENT="production", JWT_SECRET_KEY=STRONG, **SECURE_INFRA)
    assert s.JWT_SECRET_KEY == STRONG


def test_development_tolerates_default_secret():
    Settings(_env_file=None, ENVIRONMENT="development")


def test_debug_defaults_to_false():
    assert Settings(_env_file=None).DEBUG is False


async def test_unhandled_error_returns_request_id_not_internals():
    from app.main import app

    router = APIRouter()

    @router.get("/__boom")
    async def boom():
        raise RuntimeError("password=hunter2 at db-internal:5432")

    app.include_router(router)
    try:
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.get("/__boom", headers={"X-Request-ID": "req-abc-123"})
    finally:
        app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", "") != "/__boom"]

    assert res.status_code == 500
    body = res.json()
    assert body["request_id"] == "req-abc-123" == res.headers["x-request-id"]
    assert "error_type" not in body
    assert "hunter2" not in res.text and "RuntimeError" not in res.text


async def test_request_id_is_generated_and_unsafe_ids_replaced():
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        plain = await client.get("/")
        hostile = await client.get("/", headers={"X-Request-ID": "x\r\nSet-Cookie: a=b" + "y" * 200})
    assert len(plain.headers["x-request-id"]) >= 16
    assert "set-cookie" not in hostile.headers
    assert "Set-Cookie" not in hostile.headers["x-request-id"]


def test_aggregator_failure_message_hides_worker_errors():
    from app.graph.aggregator import ResultAggregator
    from app.graph.state import TaskResult, TaskStatus

    results = [
        TaskResult(
            task_id="T1", worker="tutor", status=TaskStatus.FAILED,
            error="asyncpg.exceptions.ConnectionDoesNotExistError: db-internal:5432",
        )
    ]
    text = ResultAggregator.render_failure_text(results)
    assert "asyncpg" not in text and "db-internal" not in text
    assert "couldn't" in text.lower() or "could not" in text.lower()


@pytest.mark.parametrize("field,value", [("EMBED_BACKEND", "hash"), ("RERANK_BACKEND", "lexical")])
def test_production_refuses_test_model_backends(field, value):
    with pytest.raises(ValueError, match="tests only"):
        Settings(_env_file=None, ENVIRONMENT="production", JWT_SECRET_KEY=STRONG, **{**SECURE_INFRA, field: value})
