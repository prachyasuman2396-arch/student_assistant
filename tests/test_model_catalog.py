"""Phase 7.4: configured LLM model IDs are checked against the providers at startup."""
import httpx
import pytest

from app.core.config import Settings, settings
from app.llm import catalog


def _transport(groq_ids, gemini_ids, seen):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.groq.com":
            return httpx.Response(200, json={"data": [{"id": i} for i in groq_ids]})
        return httpx.Response(200, json={"models": [{"name": f"models/{i}"} for i in gemini_ids]})
    return httpx.MockTransport(handler)


def _configured():
    return {settings.GROQ_MODEL, settings.GROQ_FAST_MODEL}, {settings.GEMINI_MODEL, settings.GEMINI_FLASH_MODEL,
                                                              settings.GEMINI_VISION_MODEL}


def test_env_example_and_defaults_agree():
    text = (catalog.ROOT / ".env.example").read_text()
    fresh = Settings(_env_file=None)
    for name in ("GROQ_MODEL", "GROQ_FAST_MODEL", "GEMINI_MODEL", "GEMINI_FLASH_MODEL", "GEMINI_VISION_MODEL"):
        assert f'{name}="{getattr(fresh, name)}"' in text, name


def test_readme_names_the_configured_models():
    readme = (catalog.ROOT / "README.md").read_text()
    fresh = Settings(_env_file=None)
    for name in ("GROQ_MODEL", "GROQ_FAST_MODEL", "GEMINI_MODEL", "GEMINI_FLASH_MODEL", "GEMINI_VISION_MODEL"):
        assert getattr(fresh, name) in readme, name


async def test_all_configured_models_found(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "gm_test")
    monkeypatch.setattr(settings, "ENABLE_GEMINI", True)
    groq, gemini = _configured()
    seen = []
    report = await catalog.verify_models(transport=_transport(groq, gemini, seen))
    assert report["missing"] == []
    assert all("key=" not in str(r.url) for r in seen)  # API keys go in headers, never URLs


async def test_missing_model_fails_in_production_and_warns_elsewhere(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    groq, _ = _configured()
    transport = _transport(groq - {settings.GROQ_FAST_MODEL}, [], [])
    report = await catalog.verify_models(transport=transport)
    assert report["missing"] == [("groq", settings.GROQ_FAST_MODEL)]
    assert report["skipped"] == ["gemini"]  # no key: nothing to check

    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    with pytest.raises(RuntimeError, match=settings.GROQ_FAST_MODEL):
        await catalog.check_models_at_startup(transport=transport)
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    await catalog.check_models_at_startup(transport=transport)  # warns only


async def test_provider_unreachable_is_reported_not_fatal_outside_production(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")

    def down(request):
        raise httpx.ConnectError("no route")

    report = await catalog.verify_models(transport=httpx.MockTransport(down))
    assert report["unreachable"] == ["groq"]
