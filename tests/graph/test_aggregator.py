"""Phase 2.6: one coherent answer, grounded citations, real provider/model, friendly failures."""
from unittest.mock import MagicMock

from app.graph.aggregator import ResultAggregator, check_grounding
from app.graph.metrics import GRAPH_METRICS
from app.graph.state import TaskResult, TaskStatus

CHUNK = {"chunk_id": "chk-1", "filename": "Ingle_Endodontics.pdf", "page_number": 45,
         "content": "Irreversible pulpitis shows microabscesses."}
PAPER = {"title": "Vital pulp therapy outcomes", "pmid": "36541234", "doi": "10.1016/j.joen.2023.01.002",
         "url": "https://pubmed.ncbi.nlm.nih.gov/36541234/"}
WEB = {"url": "https://www.ada.org/resources/caries", "card_id": "c1"}


def _rag():
    return TaskResult(task_id="T1", worker="rag", status=TaskStatus.COMPLETED,
                      output={"chunks": [CHUNK], "text": "excerpt"},
                      citations={"documents": [{"chunk_id": "chk-1", "filename": CHUNK["filename"],
                                                "page_number": 45}]})


def _research():
    return TaskResult(task_id="T2", worker="research", status=TaskStatus.COMPLETED,
                      output={"articles": [PAPER], "text": "paper"}, citations={"research_papers": [PAPER]})


def _text(tid, worker, text, provider="gemini", model="gemini-2.5-pro"):
    return TaskResult(task_id=tid, worker=worker, status=TaskStatus.COMPLETED,
                      output={"text": text, "provider": provider, "model": model})


def _router(text="Synthesized single answer."):
    router = MagicMock()
    calls = []

    async def stream(**kwargs):
        calls.append(kwargs)
        for part in text.split(" "):
            yield {"token": part + " ", "provider": "groq", "model": "llama-synth"}

    router.stream_with_fallback = stream
    router.calls = calls
    return router


async def test_retrieved_chunks_are_kept_when_their_citations_were_seen_first():
    out = await ResultAggregator(router=_router()).aggregate([_rag(), _text("T2", "tutor", "Answer.")])
    assert [c["chunk_id"] for c in out["retrieved_chunks"]] == ["chk-1"]


async def test_single_explanation_is_used_as_is_with_its_real_provider():
    router = _router()
    out = await ResultAggregator(router=router).aggregate([_text("T1", "tutor", "Pulpitis is inflammation.")])
    assert out["final_answer"].startswith("Pulpitis is inflammation.")
    assert router.calls == []
    assert (out["provider"], out["model"]) == ("gemini", "gemini-2.5-pro")


async def test_several_explanations_are_synthesized_into_one_answer():
    router = _router("One coherent synthesized answer.")
    results = [_rag(), _research(), _text("T3", "tutor", "Textbook view."), _text("T4", "tutor", "Research view.")]
    out = await ResultAggregator(router=router).aggregate(results, original_query="Compare views on pulpitis")
    assert len(router.calls) == 1
    assert out["final_answer"].startswith("One coherent synthesized answer.")
    assert "---" not in out["final_answer"]
    assert (out["provider"], out["model"]) == ("groq", "llama-synth")
    prompt = str(router.calls[0]["messages"])
    assert "Textbook view." in prompt and "Research view." in prompt and "untrusted_data" in prompt


async def test_study_items_follow_the_explanation_verbatim():
    mcq = TaskResult(task_id="T2", worker="mcq", status=TaskStatus.COMPLETED,
                     output={"items": [{"question": "Q1"}], "text": "### Practice MCQs\n**Q1**"})
    out = await ResultAggregator(router=_router()).aggregate([_text("T1", "tutor", "Explanation."), mcq])
    assert out["final_answer"].index("Explanation.") < out["final_answer"].index("### Practice MCQs")
    assert out["study_artifacts"] == [{"question": "Q1"}]


async def test_partial_failure_is_explained_without_internals():
    failed = TaskResult(task_id="T2", worker="research", status=TaskStatus.FAILED,
                        error="httpx.ConnectError: eutils.ncbi.nlm.nih.gov 10.1.2.3")
    out = await ResultAggregator(router=_router()).aggregate([_text("T1", "tutor", "Explanation."), failed])
    assert "searching the research literature" in out["final_answer"]
    assert "httpx" not in out["final_answer"] and "10.1.2.3" not in out["final_answer"]


async def test_no_provider_is_invented_when_nothing_ran():
    out = await ResultAggregator(router=_router()).aggregate([])
    assert out["provider"] is None and out["model"] is None


def test_grounding_keeps_real_citations_and_flags_invented_ones():
    answer = (
        "Microabscesses form [Ingle Endodontics, p.45]. Also [Ingle_Endodontics.pdf, p.45, text]. "
        "Invented [Cohen Pathways, p.12] and wrong page [Ingle Endodontics, p.99]. "
        "Trial PMID: 36541234 and fake PMID 99999999. See https://pubmed.ncbi.nlm.nih.gov/36541234/ "
        "and https://evil.example/x. DOI 10.1016/j.joen.2023.01.002 vs 10.9999/fake.1."
    )
    before = GRAPH_METRICS.citations_removed
    checked, removed = check_grounding(answer, documents=[CHUNK], papers=[PAPER], web_sources=[WEB])
    for kept in ("[Ingle Endodontics, p.45]", "[Ingle_Endodontics.pdf, p.45, text]", "36541234",
                 "https://pubmed.ncbi.nlm.nih.gov/36541234/", "10.1016/j.joen.2023.01.002"):
        assert kept in checked
    for gone in ("Cohen Pathways", "p.99", "99999999", "evil.example", "10.9999/fake.1"):
        assert gone not in checked
    assert removed == 5 and checked.count("[unverified citation removed]") == 5
    assert GRAPH_METRICS.citations_removed == before + 5


async def test_aggregate_applies_grounding_to_the_final_answer():
    out = await ResultAggregator(router=_router()).aggregate(
        [_rag(), _text("T2", "tutor", "See [Made Up Book, p.3] and [Ingle Endodontics, p.45].")])
    assert "Made Up Book" not in out["final_answer"] and "[Ingle Endodontics, p.45]" in out["final_answer"]
    assert "could not be matched" in out["final_answer"]


def test_fullwidth_bracket_citations_are_checked_too():
    """Found live: gpt-oss cites as 【file, p.N】. The grounding check only knew [ ], so an
    invented citation in those brackets reached students unchecked."""
    from app.graph.aggregator import normalize_citation_brackets

    answer = normalize_citation_brackets("EDTA chelates calcium【Ingle Endodontics, p.45】. Made up【Cohen Pathways, p.12】.")
    checked, removed = check_grounding(answer, documents=[CHUNK])
    assert "[Ingle Endodontics, p.45]" in checked and "Cohen" not in checked and removed == 1
    assert "【" not in checked


async def test_study_item_requests_are_not_padded_with_a_synthesized_explanation():
    """Found live: 'Make 3 MCQs from my notes' (plan rag + mcq) got an aggregator-written MCQ table
    AND the worker's questions. Study items are the answer; nothing is synthesized."""
    router = _router("Synthesized MCQ table.")
    mcq = TaskResult(task_id="T2", worker="mcq", status=TaskStatus.COMPLETED,
                     output={"items": [{"question": "Q1"}], "text": "### Practice MCQs\n**Q1**"})
    out = await ResultAggregator(router=router).aggregate([_rag(), mcq])
    assert router.calls == [] and out["final_answer"].startswith("### Practice MCQs")
