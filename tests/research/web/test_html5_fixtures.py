"""Phase 4.1: real-world HTML5 pages validate; parseability is judged on extraction quality."""
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.research.web.credibility import CredibilityScorer
from app.research.web.schemas import FetchedPage
from app.research.web.validator import ValidationRejectedError, WebValidator

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "web"
PAGES = json.loads((FIXTURES / "pages.json").read_text())
CONTENT_PAGES = [f for f in PAGES if f != "thin_spa_shell.html"]
NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)
QUERY = "fluoride varnish tooth decay children"


def page(name: str) -> FetchedPage:
    url = PAGES[name]
    return FetchedPage(url=url, final_url=url, status=200, raw_html=(FIXTURES / name).read_text())


def validator() -> WebValidator:
    """Parsing/extraction under test. Relevance is checked with the real model in
    tests/integration/test_web_fixtures_relevance.py (the hash test embedder is not semantic)."""
    async def age(_domain):
        return 10.0

    same_vector = MagicMock(aembed_texts=AsyncMock(return_value=[[1.0, 0.0], [1.0, 0.0]]))
    return WebValidator(credibility_scorer=CredibilityScorer(rdap_lookup=age), embedder=same_vector)


@pytest.mark.parametrize("name", CONTENT_PAGES)
async def test_html5_pages_with_sectioning_elements_validate(name):
    v = await validator().validate(page(name), query=QUERY, user_id="u1", now=NOW)
    assert "fluoride varnish" in v.main_content.lower()
    assert "reduces tooth decay in children" in v.main_content.lower()
    # Boilerplate stays out of the evidence the LLM sees.
    for chrome in ("We use cookies", "Skip to main content", "Privacy Policy", "Sign in"):
        assert chrome not in v.main_content


async def test_shell_page_is_rejected_for_thin_content_not_for_its_markup():
    with pytest.raises(ValidationRejectedError) as exc:
        await validator().validate(page("thin_spa_shell.html"), query=QUERY, user_id="u1", now=NOW)
    assert exc.value.layer == "extraction"
    assert "Unparseable" not in exc.value.reason


async def test_published_date_comes_from_json_ld_in_html5_pages():
    v = await validator().validate(page("ada_fluoride_varnish.html"), query=QUERY, user_id="u1", now=NOW)
    assert v.published_at == datetime(2026, 3, 10, 9, 0, tzinfo=timezone.utc)
    assert v.content_type == "article" or v.content_type == "guideline"
