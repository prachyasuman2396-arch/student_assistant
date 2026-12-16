"""Phase 4 done-when: the study graph, fed recorded HTML5 pages, produces corroborated web
evidence cards whose sources are cited in the final answer.

Everything below the LLM and the network is real: SafeHttpClient (with a recorded-page
transport), robots.txt, the fetcher's limits, the 7-layer validator, the compressor, the
corroborator, the orchestrator, the tutor and the aggregator's grounding check. The
embedder is a topic stub (the hash test backend is not semantic); real-model relevance on
these pages is covered by tests/integration/test_web_fixtures_relevance.py.
"""
import json
import re
import socket
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import httpx

from app.core.safe_http import SafeHttpClient
from app.graph.nodes import DentalGraphNodes
from app.graph.workflow import create_study_graph
from app.llm.schemas import LLMResponse, ProviderName
from app.research.web.cache import WebCache
from app.research.web.compressor import WebCompressor
from app.research.web.corroborator import WebCorroborator
from app.research.web.credibility import CredibilityScorer
from app.research.web.fetcher import WebFetcher
from app.research.web.schemas import WebSearchHit
from app.research.web.validator import WebValidator
from app.research.web.worker import WebWorker
from tests.fakes import InMemoryCounterStore

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "web"
PAGES = json.loads((FIXTURES / "pages.json").read_text())
BY_URL = {url: name for name, url in PAGES.items()}
ADA, NIDCR, MEDLINE, SHELL = (PAGES[n] for n in (
    "ada_fluoride_varnish.html", "nidcr_fluoride_children.html", "medlineplus_fluoride.html", "thin_spa_shell.html"))

PLAN = {
    "objective": "Answer with current web guidance",
    "tasks": [
        {"task_id": "T1", "worker": "web", "description": "Find current guidance on fluoride varnish for children",
         "dependencies": [], "input_mapping": {"query": "Does fluoride varnish prevent cavities in children?",
                                                "sub_queries": ["fluoride varnish children caries",
                                                                "fluoride varnish recommendation"]}},
        {"task_id": "T2", "worker": "tutor", "description": "Explain using the web evidence", "dependencies": ["T1"]},
    ],
}
CLAIM = "Fluoride varnish applied regularly by a professional reduces tooth decay in children."
# One verbatim sentence per page: the compressor must keep only quotes that are on the page.
QUOTES = {
    "www.ada.org": "Professionally applied fluoride varnish reduces tooth decay in children.",
    "www.nidcr.nih.gov": "Research shows that fluoride varnish applied regularly by a health professional reduces tooth decay in children.",
    "medlineplus.gov": "Studies show that fluoride varnish reduces tooth decay in children when it is applied two or more times a year.",
}
FABRICATED = "Fluoride varnish cures existing cavities in a single visit."
ANSWER = (
    "Yes. Fluoride varnish applied every three to six months reduces tooth decay in children "
    f"({ADA}; {MEDLINE}; {NIDCR}). Some sites claim more ({'https://made-up.example/varnish-miracle'})."
)


def topic_vector(text: str):
    t = text.lower()
    return [1.0 if ("fluoride" in t or "varnish" in t or "decay" in t or "caries" in t) else 0.0, 0.05]


def topic_embedder():
    e = MagicMock(model_id="topic-stub")
    e.aembed_texts = AsyncMock(side_effect=lambda texts: [topic_vector(t) for t in texts])
    e.aembed_query = AsyncMock(side_effect=lambda text: topic_vector(text))
    return e


class ScriptedLLM:
    def __init__(self):
        self.compress_calls = []
        self.execute_with_fallback = AsyncMock(side_effect=self._execute)

    async def _execute(self, **kwargs):
        text = "\n".join(m.content for m in kwargs["messages"])
        if "AI Study Architect" in text:
            return LLMResponse(content=json.dumps(PLAN), provider=ProviderName.GROQ, model="planner")
        if "SOURCE TEXT" in text:
            domain = re.search(r"Source Domain: (\S+)", text).group(1)
            self.compress_calls.append(domain)
            cards = [{"claim": CLAIM, "supporting_quote": QUOTES[domain], "confidence": 0.9, "content_type": "guideline"}]
            if domain == "www.ada.org":
                cards.append({"claim": FABRICATED, "supporting_quote": "Varnish cures cavities in one visit.",
                              "confidence": 0.9, "content_type": "guideline"})
            return LLMResponse(content=json.dumps({"cards": cards}), provider=ProviderName.GROQ, model="compressor")
        return LLMResponse(content=ANSWER, provider=ProviderName.GEMINI, model="tutor")

    async def stream_with_fallback(self, **kwargs):
        res = await self._execute(**kwargs)
        yield {"token": res.content, "provider": res.provider.value, "model": res.model}


def recorded_web(request: httpx.Request) -> httpx.Response:
    host, path = request.headers["host"], request.url.path
    if path == "/robots.txt":
        return httpx.Response(200, text="User-agent: *\nAllow: /")
    name = BY_URL.get(f"https://{host}{path}")
    if name is None:
        return httpx.Response(404, text="not found", headers={"content-type": "text/html"})
    return httpx.Response(200, text=(FIXTURES / name).read_text(), headers={"content-type": "text/html; charset=utf-8"})


def public_dns(host, port, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


async def test_web_evidence_from_html5_pages_is_corroborated_and_cited():
    llm = ScriptedLLM()
    embedder = topic_embedder()

    async def domain_age(_domain):
        return 20.0

    search = MagicMock()
    search.search = AsyncMock(return_value=[WebSearchHit(url=u, title="t", snippet="s") for u in (ADA, NIDCR, MEDLINE, SHELL)])
    worker = WebWorker(
        router=llm,
        search_provider=search,
        fetcher=WebFetcher(safe_http=SafeHttpClient(transport=httpx.MockTransport(recorded_web))),
        validator=WebValidator(credibility_scorer=CredibilityScorer(rdap_lookup=domain_age), embedder=embedder),
        compressor=WebCompressor(router=llm),
        corroborator=WebCorroborator(embedder=embedder),
        cache=WebCache(embedder=embedder),
        counter_store=InMemoryCounterStore(),
    )
    memory = MagicMock()
    memory.trim_messages = MagicMock(side_effect=lambda msgs, max_messages=12: msgs)
    memory.retrieve_memories_for_query = AsyncMock(return_value={"profile": {}, "memories": [], "episodic_events": []})
    nodes = DentalGraphNodes(router=llm, research_service=MagicMock(), memory_service=memory, web_worker=worker)

    with patch("socket.getaddrinfo", side_effect=public_dns):
        final = await create_study_graph(nodes).ainvoke({
            "messages": [{"role": "user", "content": "Does fluoride varnish prevent cavities in children?"}],
            "user_id": "e2e-user", "conversation_id": "e2e-conv", "turn_id": "t1",
        })

    web_result = next(r for r in final["task_results"] if r["worker"] == "web")
    summary = web_result["output"]["web_evidence_result"]["fetch_summary"]
    rejected = {r["url"]: r["layer"] for r in summary["urls_rejected"]}
    assert rejected == {SHELL: "extraction"}  # the JS app shell is rejected for thin content
    assert summary["urls_validated"] == 3 and summary["timed_out"] is False

    # Corroborated across three independent domains; the fabricated quote never became a card.
    sources = final["citations"]["web_sources"]
    assert {urlsplit(s["url"]).hostname for s in sources} == {"www.ada.org", "www.nidcr.nih.gov", "medlineplus.gov"}
    assert all(s["corroborated"] for s in sources)
    cards = web_result["output"]["cards"]
    assert len(cards) == 3 and all(c["claim"] == CLAIM for c in cards)
    assert all(c["supporting_quote"] == QUOTES[urlsplit(c["source_url"]).hostname] for c in cards)

    # The answer cites the real sources; the made-up URL is removed by the grounding check.
    answer = final["final_answer"]
    for url in (ADA, NIDCR, MEDLINE):
        assert url in answer
    assert "made-up.example" not in answer and "[unverified citation removed]" in answer
    assert final["selected_provider"] == "gemini"


async def test_compressor_drops_cards_whose_quote_is_not_on_the_page():
    from app.research.web.schemas import ValidatedPage

    llm = ScriptedLLM()
    page = ValidatedPage(url=ADA, final_url=ADA, domain="www.ada.org", publisher="ADA", title="t",
                         main_content="Intro.  PROFESSIONALLY applied fluoride varnish\nreduces tooth decay in children. More.",
                         content_type="guideline", source_credibility=9.0, relevance_score=0.9)
    cards = await WebCompressor(router=llm).compress(page, query="q", sub_query="sq")
    assert [c.claim for c in cards] == [CLAIM]  # verbatim (case/whitespace-insensitive) kept, invented dropped
