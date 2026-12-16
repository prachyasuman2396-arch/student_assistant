"""Cassettes: record -> replay round trip, volatile ids ignored, unrecorded prompts fail loudly."""
import json
from unittest.mock import AsyncMock, MagicMock

import pymupdf
import pytest

from app.llm.schemas import LLMMessage, LLMResponse, ProviderName
from app.prompts.fencing import fence
from evaluation import pipeline
from evaluation.cassette import Cassette, CassetteClient, CassetteMissError


def _real(content="answer"):
    c = MagicMock()
    c.generate = AsyncMock(return_value=LLMResponse(content=content, provider=ProviderName.GROQ, model="m",
                                                    prompt_tokens=10, completion_tokens=5, tokens_used=15))
    return c


async def test_record_then_replay_round_trip(tmp_path):
    path = tmp_path / "c.json"
    rec = Cassette(path, "record")
    client = CassetteClient(ProviderName.GROQ, rec, _real("recorded answer"))
    # fence() draws a fresh random id each call; the key must not depend on it.
    await client.generate([LLMMessage(role="user", content=fence("q", "What is EDTA?"))], model="m", temperature=0.2)
    rec.save()

    play = Cassette(path, "replay")
    replayed = await CassetteClient(ProviderName.GROQ, play).generate(
        [LLMMessage(role="user", content=fence("q", "What is EDTA?"))], model="m", temperature=0.2)
    assert replayed.content == "recorded answer" and replayed.prompt_tokens == 10
    streamed = "".join([p async for p in CassetteClient(ProviderName.GROQ, play).stream_generate(
        [LLMMessage(role="user", content=fence("q", "What is EDTA?"))], model="m", temperature=0.2)])
    assert streamed == "recorded answer"


async def test_changed_prompt_is_a_loud_miss(tmp_path):
    path = tmp_path / "c.json"
    rec = Cassette(path, "record")
    await CassetteClient(ProviderName.GROQ, rec, _real()).generate([LLMMessage(role="user", content="v1")], model="m")
    rec.save()
    with pytest.raises(CassetteMissError, match="Re-record"):
        await CassetteClient(ProviderName.GROQ, Cassette(path, "replay")).generate(
            [LLMMessage(role="user", content="v2 of the prompt")], model="m")


def test_replay_without_a_cassette_says_how_to_record(tmp_path):
    with pytest.raises(CassetteMissError, match="--mode record"):
        Cassette(tmp_path / "missing.json", "replay")


def test_fixture_pdfs_put_each_passage_on_its_labelled_page(tmp_path):
    corpus = {"documents": {"a.pdf": {"title": "T", "pages": [{"page": 3, "id": "x", "text": "Sodium hypochlorite dissolves tissue."}]}}}
    path = pipeline.build_pdfs(corpus, tmp_path)["a.pdf"]
    doc = pymupdf.open(str(path))
    assert doc.page_count == 3 and "hypochlorite" in doc[2].get_text() and doc[0].get_text().strip() == ""


def test_summary_and_trend():
    rows = [
        {"kind": "in_corpus", "recall_at_5": 1.0, "mrr": 1.0, "planner_workers_ok": True, "planner_edges_ok": True,
         "citations": 2, "citations_existing": 2, "citations_supported": 1, "faithfulness": 5, "outcome": "grounded",
         "latency_s": 2.0, "cost_usd": 0.001, "tokens": 900},
        {"kind": "out_of_corpus", "out_of_corpus_ok": False, "outcome": "grounded", "citations": 0,
         "citations_existing": 0, "citations_supported": 0, "latency_s": 4.0, "cost_usd": 0.0, "tokens": 300},
    ]
    s = pipeline.summarize(rows)
    assert s["citations.support_rate"] == 0.5 and s["refusal.out_of_corpus_pass_rate"] == 0.0
    assert s["latency.p95_s"] == 4.0 and s["faithfulness.pass_rate"] == 1.0
    t = pipeline.trend(s, {"retrieval.recall_at_5": 0.8})
    assert t["retrieval.recall_at_5"]["delta"] == pytest.approx(0.2)
    assert "FAILED" in pipeline.markdown({"subset": "ci", "mode": "replay", "started_at": "now", "judge_model": "j",
                                          "summary": s, "trend": t, "thresholds": {}, "failures": ["x"]})


def test_cases_reference_pages_that_exist_in_the_corpus():
    corpus = json.loads((pipeline.ROOT / "corpus.json").read_text())
    cases = json.loads((pipeline.ROOT / "cases.json").read_text())["cases"]
    pages = {(f, p["page"]) for f, d in corpus["documents"].items() for p in d["pages"]}
    for case in cases:
        for f, p in case.get("gold", []):
            assert (f, p) in pages, case["id"]
    assert any("ci" in c["subsets"] for c in cases) and {c["kind"] for c in cases} >= {"in_corpus", "out_of_corpus", "injection", "planner"}


async def test_provider_failures_are_recorded_and_replayed(tmp_path):
    """Found live: Gemini timed out during recording; without storing that, replay asked the
    'gemini' cassette entry, found none, and could not reproduce the fallback."""
    import asyncio

    class Overloaded(Exception):
        code = 503

    path = tmp_path / "c.json"
    rec = Cassette(path, "record")
    slow = MagicMock()

    async def hang(**kw):
        await asyncio.sleep(30)

    slow.generate = AsyncMock(side_effect=hang)
    failing = MagicMock(generate=AsyncMock(side_effect=Overloaded("503 UNAVAILABLE")))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(CassetteClient(ProviderName.GEMINI, rec, slow).generate(
            [LLMMessage(role="user", content="slow one")], model="g"), timeout=0.05)
    with pytest.raises(Overloaded):
        await CassetteClient(ProviderName.GEMINI, rec, failing).generate([LLMMessage(role="user", content="503 one")], model="g")
    rec.save()

    play = Cassette(path, "replay")
    with pytest.raises(asyncio.TimeoutError):
        await CassetteClient(ProviderName.GEMINI, play).generate([LLMMessage(role="user", content="slow one")], model="g")
    with pytest.raises(Exception) as exc:
        await CassetteClient(ProviderName.GEMINI, play).generate([LLMMessage(role="user", content="503 one")], model="g")
    assert "503" in str(exc.value) and getattr(exc.value, "code", None) == 503


def test_errored_cases_are_reported_and_fail_the_gate():
    """Found live: a Groq 429 (daily limit) in the judge crashed the whole run and no report
    was written. Errors are now per case: counted, listed, and gated (max 0)."""
    from evaluation import metrics

    rows = [{"kind": "in_corpus", "recall_at_5": 1.0, "mrr": 1.0, "outcome": "grounded", "citations": 1,
             "citations_existing": 1, "citations_supported": 1, "faithfulness": 5, "latency_s": 1.0,
             "cost_usd": 0.0, "tokens": 10},
            {"id": "IN-02", "kind": "in_corpus", "error": "RateLimitError: 429 daily limit"}]
    s = pipeline.summarize(rows)
    assert s["cases.errored"] == 1 and s["cases"] == 2
    assert s["retrieval.recall_at_5"] == 1.0  # scored cases still summarised
    gates = json.loads((pipeline.ROOT / "thresholds.json").read_text())
    for subset in ("ci", "full"):
        assert metrics.check_thresholds(s, {"cases.errored": gates[subset]["cases.errored"]}) == \
            ["cases.errored = 1 > max 0"]


async def test_run_case_errors_do_not_abort_the_run():
    async def boom(*a, **k):
        raise RuntimeError("429 Too Many Requests")

    row = await pipeline._safe_case(boom, {"id": "X", "kind": "in_corpus", "query": "q"})
    assert row["error"].startswith("RuntimeError") and row["id"] == "X"
