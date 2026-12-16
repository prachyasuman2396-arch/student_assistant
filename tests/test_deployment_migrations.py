"""Phase 6.5: migrations run once, as their own compose service; never from app startup."""
import inspect
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_migrate_runs_once_and_everything_waits_for_it():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    migrate = services["migrate"]
    assert "alembic upgrade head" in " ".join(migrate["command"]) if isinstance(migrate["command"], list) else migrate["command"]
    assert migrate["restart"] == "no"
    assert migrate["depends_on"]["db"]["condition"] == "service_healthy"
    for name in ("backend", "celery_worker", "celery_consolidation", "celery_beat"):
        assert services[name]["depends_on"]["migrate"]["condition"] == "service_completed_successfully", name


def test_app_startup_does_not_change_the_schema():
    from app import main

    source = inspect.getsource(main.lifespan)
    assert "init_vector_extension" not in source and "alembic" not in source
