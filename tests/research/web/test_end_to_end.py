import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.graph.workflow import create_study_graph
from app.graph.nodes import DentalGraphNodes
from app.llm.schemas import LLMResponse, ProviderName
from app.research.web import worker as worker_mod
from app.research.web.cache import WebCache
from app.research.web.compressor import WebCompressor
from app.research.web.corroborator import WebCorroborator
from app.research.web.credibility import CredibilityScorer
from app.research.web.schemas import FetchedPage, WebSearchHit
from app.research.web.validator import WebValidator
from app.research.web.worker import WebWorker


XFAIL_HTML5 = pytest.mark.xfail(
    strict=True,
    reason="Known bug, fixed in Phase 4.1: validator parses with lxml recover=False and rejects HTML5 tags "
    "(<main>, <article>, ...). See docs/FOLLOWUPS.md.",
)


@XFAIL_HTML5
@pytest.mark.asyncio
async def test_end_to_end_study_graph_with_web_worker():
    worker_mod._DAILY_INVOCATIONS.clear()

    plan_json = {
        "objective": "Answer latest ADA guideline query using web evidence",
        "is_direct": False,
        "final_response_strategy": "synthesize",
        "tasks": [
            {
                "task_id": "T1",
                "worker": "web",
                "description": "Search latest ADA guidelines on antibiotic prophylaxis",
                "dependencies": [],
                "expected_output": "Corroborated web evidence cards",
                "input_mapping": {
                    "query": "latest ADA guidelines on antibiotic prophylaxis",
                    "sub_queries": [
                        "ADA antibiotic prophylaxis guidelines",
                        "AHA infective endocarditis dental prophylaxis",
                    ],
                },
            },
            {
                "task_id": "T2",
                "worker": "tutor",
                "description": "Synthesize web evidence for the student",
                "dependencies": ["T1"],
                "expected_output": "Clear cited clinical summary",
                "input_mapping": {},
            },
        ],
    }

    compressed_cards_json = json.dumps(
        {
            "cards": [
                {
                    "claim": "Prophylactic antibiotics are recommended only for patients with highest-risk cardiac conditions.",
                    "supporting_quote": "Antibiotic prophylaxis is reasonable only for patients with the highest risk of infective endocarditis.",
                    "confidence": 0.94,
                    "content_type": "guideline",
                }
            ]
        }
    )

    router = MagicMock()

    async def _generate(messages, **kwargs):
        system_text = messages[0].content if messages else ""
        if "Study Architect and Planner" in system_text:
            return LLMResponse(content=json.dumps(plan_json), model="mock-planner", provider=ProviderName.GROQ)
        if "Evidence Extractor" in system_text:
            return LLMResponse(content=compressed_cards_json, model="llama-3.1-8b-instant", provider=ProviderName.GROQ)
        return LLMResponse(
            content="Current ADA guidance restricts antibiotic prophylaxis to highest-risk cardiac patients.",
            model="mock-tutor",
            provider=ProviderName.GROQ,
        )

    router.execute_with_fallback = AsyncMock(side_effect=_generate)

    search_provider = MagicMock()
    search_provider.provider_name = "mock_tavily"
    search_provider.search = AsyncMock(
        return_value=[
            WebSearchHit(
                url="https://www.ada.org/resources/ada-library/oral-health-topics/antibiotic-prophylaxis",
                title="ADA Antibiotic Prophylaxis",
                snippet="Official ADA guideline on infective endocarditis prophylaxis.",
            ),
            WebSearchHit(
                url="https://www.cdc.gov/oralhealth/infectioncontrol/antibiotic-prophylaxis.html",
                title="CDC Oral Health Antibiotic Prophylaxis",
                snippet="CDC alignment with AHA/ADA prophylaxis guidance.",
            ),
        ]
    )

    long_body = (
        "Antibiotic prophylaxis is reasonable only for patients with the highest risk of infective endocarditis "
        "undergoing dental procedures involving manipulation of gingival tissue or the periapical region of teeth. "
    ) * 15

    async def _mock_fetch(url: str, **kwargs) -> FetchedPage:
        domain = "ada.org" if "ada.org" in url else "cdc.gov"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return FetchedPage(
            url=url,
            final_url=url,
            status=200,
            raw_html=(
                f'<html><head><title>{domain}</title>'
                f'<meta property="article:published_time" content="{now_iso}">'
                f'</head><body><main><article><p>{long_body}</p></article></main></body></html>'
            ),
            fetched_at=datetime.now(timezone.utc),
            fetch_method="httpx",
        )

    fetcher = MagicMock()
    fetcher.fetch = AsyncMock(side_effect=_mock_fetch)

    fake_embedder = MagicMock()
    fake_embedder.encode_query = MagicMock(return_value=([1.0, 0.0, 0.0, 0.0], {}))
    fake_embedder.encode_passage = MagicMock(return_value=([1.0, 0.0, 0.0, 0.0], {}))
    fake_embedder.encode_batch = MagicMock(
        side_effect=lambda items: ([[1.0, 0.0, 0.0, 0.0] for _ in items], {})
    )

    validator = WebValidator(
        credibility_scorer=CredibilityScorer(rdap_lookup=lambda _: 4000),
        embedder=fake_embedder,
    )
    compressor = WebCompressor(router=router)
    corroborator = WebCorroborator(embedder=fake_embedder)
    cache = WebCache(session=None, redis_client=None)

    web_worker = WebWorker(
        router=router,
        search_provider=search_provider,
        fetcher=fetcher,
        validator=validator,
        compressor=compressor,
        corroborator=corroborator,
        cache=cache,
    )

    episodic_repo = MagicMock()
    episodic_repo.add_episode = AsyncMock(return_value=None)

    memory_service = MagicMock()
    memory_service.trim_messages = MagicMock(side_effect=lambda msgs, max_messages=12: msgs)
    memory_service.retrieve_memories_for_query = AsyncMock(
        return_value={"profile": {}, "memories": [], "episodic_events": []}
    )
    memory_service.episodic_repo = episodic_repo
    memory_service.extract_and_update_memories = AsyncMock(return_value={})

    nodes = DentalGraphNodes(router=router, memory_service=memory_service)
    nodes.workers["web"] = web_worker
    nodes.orchestrator.workers["web"] = web_worker

    graph = create_study_graph(nodes)
    initial_state = {
        "user_id": "e2e-user-1",
        "conversation_id": "e2e-conv-1",
        "messages": [
            {"role": "user", "content": "What are the latest ADA guidelines on antibiotic prophylaxis?"}
        ],
        "preferred_language": "en",
        "document_id": None,
    }

    final_state = await graph.ainvoke(initial_state)

    final_answer = final_state.get("final_answer") or final_state.get("answer", "")
    assert "Current ADA guidance" in final_answer
    citations = final_state.get("citations") or {}
    web_sources = citations.get("web_sources", [])
    assert len(web_sources) >= 1
    labels = " ".join(w.get("citation_label", "") for w in web_sources)
    assert "American Dental Association" in labels or "CDC" in labels or "ada.org" in labels
    assert "retrieved" in labels or any(w.get("published_at") for w in web_sources)

    logged_types = [call.kwargs.get("event_type") for call in episodic_repo.add_episode.await_args_list]
    assert "web_research_performed" in logged_types
