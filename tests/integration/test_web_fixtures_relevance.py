"""The HTML5 fixture pages pass the relevance layer with the real embedding model."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.documents.embedder import BgeM3Embedder
from app.research.web.credibility import CredibilityScorer
from app.research.web.schemas import FetchedPage
from app.research.web.validator import ValidationRejectedError, WebValidator
from tests.integration.test_retrieval_quality import _models_cached

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not _models_cached(), reason="model weights not cached: run `make models`")]

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "web"
PAGES = json.loads((FIXTURES / "pages.json").read_text())
NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def validator():
    async def age(_d):
        return 10.0

    embedder = BgeM3Embedder(backend="model")
    embedder.load()
    return WebValidator(credibility_scorer=CredibilityScorer(rdap_lookup=age), embedder=embedder)


@pytest.mark.parametrize("name", [n for n in PAGES if n != "thin_spa_shell.html"])
async def test_fixture_pages_are_relevant_to_the_question(validator, name):
    page = FetchedPage(url=PAGES[name], final_url=PAGES[name], status=200, raw_html=(FIXTURES / name).read_text())
    v = await validator.validate(page, query="Does fluoride varnish prevent cavities in kids?", user_id="u1", now=NOW)
    assert v.relevance_score >= 0.55


async def test_fixture_pages_are_rejected_for_an_unrelated_question(validator):
    name = "ada_fluoride_varnish.html"
    page = FetchedPage(url=PAGES[name], final_url=PAGES[name], status=200, raw_html=(FIXTURES / name).read_text())
    with pytest.raises(ValidationRejectedError) as exc:
        await validator.validate(page, query="Roman aqueduct construction", user_id="u1", now=NOW)
    assert exc.value.layer == "relevance"
