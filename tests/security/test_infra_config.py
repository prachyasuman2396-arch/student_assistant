"""Infrastructure settings: no default DB passwords or password-less Redis outside
development, no unauthenticated object storage, server-generated upload paths."""
import os

import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.documents.ingestion_service import UploadStorage
from tests.security.test_config_and_errors import SECURE_INFRA, STRONG

PROD = {"_env_file": None, "ENVIRONMENT": "production", "JWT_SECRET_KEY": STRONG}


@pytest.mark.parametrize("password", ["postgrespassword", "postgres", "short-pass"])
def test_production_refuses_weak_database_password(password):
    infra = {**SECURE_INFRA, "DATABASE_URL": f"postgresql+asyncpg://postgres:{password}@db:5432/x"}
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(**PROD, **infra)


@pytest.mark.parametrize("name", ["REDIS_URL", "CELERY_BROKER_URL", "CELERY_RESULT_BACKEND"])
def test_production_refuses_redis_without_password(name):
    with pytest.raises(ValidationError, match=name):
        Settings(**PROD, **{**SECURE_INFRA, name: "redis://redis:6379/0"})


def test_development_allows_local_defaults():
    Settings(_env_file=None, ENVIRONMENT="development")


@pytest.mark.parametrize("env", ["development", "production"])
def test_object_storage_settings_refuse_startup_everywhere(env):
    with pytest.raises(ValidationError, match="object storage is not supported"):
        Settings(**{**PROD, "ENVIRONMENT": env}, **SECURE_INFRA, S3_ENDPOINT_URL="http://minio:9000", S3_BUCKET="b")


async def test_upload_storage_uses_server_generated_names(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_STORAGE_DIR", str(tmp_path))
    first = await UploadStorage.save_bytes(b"%PDF-1.4 a")
    second = await UploadStorage.save_bytes(b"%PDF-1.4 b")
    assert first != second
    for path in (first, second):
        assert os.path.dirname(path) == str(tmp_path)
        assert os.path.basename(path).endswith(".pdf") and len(os.path.basename(path)) == 36
