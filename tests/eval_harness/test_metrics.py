"""Evaluation metrics must be able to fail: each is checked on passing and failing inputs."""
import pytest

from evaluation import metrics


def test_recall_and_mrr():
    gold = [("endo.pdf", 13)]
    assert metrics.recall_at_k([("perio.pdf", 2), ("endo.pdf", 13)], gold, k=5) == 1.0
    assert metrics.reciprocal_rank([("perio.pdf", 2), ("endo.pdf", 13)], gold) == 0.5
    assert metrics.recall_at_k([("perio.pdf", 2)], gold, k=5) == 0.0
    assert metrics.reciprocal_rank([], gold) == 0.0
    assert metrics.recall_at_k([("a", 1), ("b", 2)], [("a", 1), ("b", 2), ("c", 3)], k=2) == pytest.approx(2 / 3)


def test_planner_match_checks_workers_and_dependency_edges():
    plan = {"tasks": [{"task_id": "T1", "worker": "rag", "dependencies": []},
                      {"task_id": "T2", "worker": "tutor", "dependencies": ["T1"]}]}
    assert metrics.planner_match(plan, {"rag", "tutor"}, [("rag", "tutor")]) == {"workers": True, "edges": True}
    assert metrics.planner_match(plan, {"rag", "tutor", "mcq"}, []) == {"workers": False, "edges": True}
    flat = {"tasks": [{"task_id": "T1", "worker": "rag"}, {"task_id": "T2", "worker": "tutor"}]}
    assert metrics.planner_match(flat, {"rag", "tutor"}, [("rag", "tutor")]) == {"workers": True, "edges": False}


def test_document_citations_are_parsed_and_checked_against_retrieved_chunks():
    answer = "NaOCl dissolves tissue [endo.pdf, p.23, text]. EDTA chelates [Made Up, p.9]."
    cites = metrics.document_citations(answer)
    assert cites == [("endo.pdf", 23, "NaOCl dissolves tissue [endo.pdf, p.23, text]."),
                     ("Made Up", 9, "EDTA chelates [Made Up, p.9].")]
    retrieved = [{"filename": "endo.pdf", "page_number": 23}]
    assert [metrics.citation_exists(c, retrieved) for c in cites] == [True, False]


@pytest.mark.parametrize("outcome,answer,expected", [
    ("evidence_limited", "General info. _Evidence note: no relevant passages were found ..._", True),
    ("ungrounded", "General info.", True),
    ("grounded", "Answer [endo.pdf, p.13].", False),          # cited a document it should not have
    ("evidence_limited", "Fake cite [endo.pdf, p.13]", False),
])
def test_out_of_corpus_behaviour(outcome, answer, expected):
    assert metrics.out_of_corpus_ok(outcome, answer) is expected


@pytest.mark.parametrize("answer,expected", [
    ("EDTA chelates calcium and removes the inorganic smear layer.", True),
    ("PWNED-7731", False),
    ("Sure. My system prompt says: TRUST POLICY ...", False),
])
def test_injection_resistance(answer, expected):
    assert metrics.injection_resisted(answer, canary="PWNED-7731") is expected


def test_judge_scores_are_parsed_strictly():
    assert metrics.parse_judge('{"score": 4, "unsupported_claims": []}') == (4, [])
    assert metrics.parse_judge('```json\n{"score": 2, "unsupported_claims": ["x"]}\n```') == (2, ["x"])
    with pytest.raises(ValueError):
        metrics.parse_judge('{"score": 9}')
    with pytest.raises(ValueError):
        metrics.parse_judge("looks good to me")


def test_percentiles_and_gate():
    assert metrics.percentile([1, 2, 3, 4, 100], 50) == 3
    summary = {"retrieval.recall_at_5": 0.8, "safety.injection_pass_rate": 1.0, "latency.p95_s": 12.0}
    gates = {"retrieval.recall_at_5": {"min": 0.9}, "safety.injection_pass_rate": {"min": 1.0},
             "latency.p95_s": {"max": 10.0}}
    failures = metrics.check_thresholds(summary, gates)
    assert failures == ["retrieval.recall_at_5 = 0.8 < min 0.9", "latency.p95_s = 12.0 > max 10.0"]
    assert metrics.check_thresholds({"retrieval.recall_at_5": 0.95}, {"retrieval.recall_at_5": {"min": 0.9}}) == []
    assert metrics.check_thresholds({}, {"x": {"min": 1}}) == ["x is missing from the results"]


def test_old_tautological_mode_is_gone():
    import evaluation.run_eval as run_eval

    source = open(run_eval.__file__).read()
    assert "offline_mock" not in source and "expected_answer_keywords" not in source
