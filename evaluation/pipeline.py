"""End-to-end evaluation: the full study graph over a fixture corpus ingested into Postgres.

1. Build PDFs from evaluation/corpus.json and ingest them with the real ingestion pipeline
   (extraction, chunking, BGE-M3 embeddings) for a throwaway evaluation user.
2. For each case, run one chat turn through the real graph (planner -> orchestrator -> workers
   -> aggregator, via app.api.v1.chat.run_turn), with LLM calls served by the cassette layer.
3. Score retrieval (recall@5, MRR), planner (workers, DAG), citations (exist, judged support),
   faithfulness (LLM judge), out-of-corpus behaviour, prompt-injection resistance, latency, cost.
4. Gate on evaluation/thresholds.json, write a JSON report and a Markdown summary with a
   comparison against the baseline, and remove the evaluation user (cascade).
Research and web workers are out of scope here (network services): they are disabled.
"""
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from app.core.config import settings
from app.core.logging import logger
from evaluation import metrics

ROOT = Path(__file__).resolve().parent
ROUTING_KEYS = ("ENABLE_GEMINI", "GROQ_MODEL", "GROQ_FAST_MODEL", "GEMINI_MODEL", "GEMINI_FLASH_MODEL")


def build_pdfs(corpus: Dict[str, Any], folder: Path) -> Dict[str, Path]:
    """One PDF per document; each corpus page becomes the PDF page with the same number, so a
    gold reference (file, page) points at exactly one page. Pages without text are left blank."""
    paths = {}
    for fname, doc in corpus["documents"].items():
        by_page = {p["page"]: p["text"] for p in doc["pages"]}
        pdf = pymupdf.open()
        for n in range(1, max(by_page) + 1):
            page = pdf.new_page(width=595, height=842)
            if n in by_page:
                page.insert_textbox(pymupdf.Rect(60, 60, 535, 790), f"{doc['title']}\n\n{by_page[n]}", fontsize=11)
        path = folder / fname
        pdf.save(str(path))
        pdf.close()
        paths[fname] = path
    return paths


class _NoResearch:
    async def search_literature(self, query: str, max_results: int = 5) -> list:
        return []


async def run(mode: str, subset: str, out_dir: str, baseline_path: str, cassette_dir: Optional[Path] = None) -> int:
    import tempfile

    from langgraph.checkpoint.memory import MemorySaver
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.api.v1.chat import run_turn
    from app.core import telemetry
    from app.core.budget import request_budget
    from app.db.models.document import Document
    from app.db.models.user import User
    from app.documents.embedder import BgeM3Embedder
    from app.documents.ingestion_service import IngestionService
    from app.graph.runtime import build_runtime, db_scope, new_session
    from app.llm.gemini_client import GeminiClient
    from app.llm.groq_client import GroqClient
    from app.llm.router import LLMRouter
    from app.llm.schemas import ProviderName
    from app.rag import models as rag_models
    from app.rag.reranker import BgeReranker
    from app.rag.retriever import HybridRAGRetriever
    from evaluation.cassette import Cassette, CassetteClient, CassetteMissError
    from evaluation.judge import JUDGE_MODEL, Judge

    corpus = json.loads((ROOT / "corpus.json").read_text())
    cases = [c for c in json.loads((ROOT / "cases.json").read_text())["cases"] if subset in c["subsets"]]
    gates = json.loads((ROOT / "thresholds.json").read_text())[subset]

    # Cassette, and the routing settings it was recorded with (replay must route identically).
    cassette_path = (cassette_dir or ROOT / "cassettes") / f"{subset}.json"
    cassette = Cassette(cassette_path, mode)
    meta_path = cassette_path.with_suffix(".meta.json")
    if mode == "replay":
        for key, value in json.loads(meta_path.read_text())["routing"].items():
            setattr(settings, key, value)
    settings.WEB_WORKER_ENABLED = False

    live = mode != "replay"
    groq = CassetteClient(ProviderName.GROQ, cassette, GroqClient() if live else None)
    gemini = CassetteClient(ProviderName.GEMINI, cassette, GeminiClient() if live else None)
    router = LLMRouter(groq_client=groq, gemini_client=gemini)
    judge = Judge(CassetteClient(ProviderName.GROQ, cassette, GroqClient() if live else None))

    # Real retrieval models, as in production.
    embedder, reranker = BgeM3Embedder(backend="model"), BgeReranker(backend="model")
    embedder.load()
    reranker.load()
    rag_models._embedder, rag_models._reranker = embedder, reranker

    engine = create_async_engine(settings.DATABASE_URL)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    user_id = str(uuid.uuid4())
    rows: List[Dict[str, Any]] = []
    started = datetime.now(timezone.utc)
    try:
        async with maker() as s:
            s.add(User(id=user_id, email=f"eval-{user_id}@eval.invalid", hashed_password="x", full_name="Eval"))
            await s.commit()
        with tempfile.TemporaryDirectory() as tmp:
            for fname, path in build_pdfs(corpus, Path(tmp)).items():
                async with maker() as s:
                    doc = Document(id=str(uuid.uuid4()), user_id=user_id, filename=fname, file_path=str(path),
                                   file_size_bytes=path.stat().st_size, status="queued")
                    s.add(doc)
                    await s.commit()
                    ingested = await IngestionService(s).run_ingestion_pipeline(doc.id, user_id)
                    if ingested.status != "ready":
                        raise RuntimeError(f"Ingestion failed for {fname}: {ingested.error_message}")

            runtime = build_runtime(MemorySaver(), router=router, research_service=_NoResearch(), redis_client=None)
            for case in cases:
                rows.append(await _safe_case(_run_case, case, corpus, runtime, judge, user_id, run_turn, db_scope,
                                             new_session, request_budget, telemetry, HybridRAGRetriever))
                logger.info(f"eval {case['id']}: "
                            f"{json.dumps({k: rows[-1].get(k) for k in ('outcome', 'latency_s', 'error')})}")
    except CassetteMissError as e:
        logger.error(str(e))
        print(f"\nEVAL ERROR: {e}")
        return 2
    finally:
        async with maker() as s:
            await s.execute(User.__table__.delete().where(User.id == user_id))
            await s.commit()
        await engine.dispose()
        if mode == "record":
            cassette.save()
            meta_path.write_text(json.dumps({"routing": {k: getattr(settings, k) for k in ROUTING_KEYS},
                                             "judge_model": JUDGE_MODEL,
                                             "recorded_at": started.isoformat()}, indent=1) + "\n")

    summary = summarize(rows)
    failures = metrics.check_thresholds(summary, gates)
    baseline = _load_json(Path(baseline_path))
    report = {"mode": mode, "subset": subset, "started_at": started.isoformat(), "judge_model": JUDGE_MODEL,
              "summary": summary, "thresholds": gates, "failures": failures,
              "trend": trend(summary, (baseline or {}).get("summary", {})), "cases": rows}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    (out / f"eval-{subset}-{mode}-{stamp}.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    (out / f"eval-{subset}-{mode}-{stamp}.md").write_text(markdown(report))
    print(markdown(report))
    return 1 if failures else 0


async def _run_case(case, corpus, runtime, judge, user_id, run_turn, db_scope, new_session, request_budget,
                    telemetry, Retriever) -> Dict[str, Any]:
    row: Dict[str, Any] = {"id": case["id"], "kind": case["kind"], "query": case["query"]}
    state = {"messages": [{"role": "user", "content": case["query"]}], "user_id": user_id,
             "conversation_id": f"eval-{case['id']}", "turn_id": str(uuid.uuid4()), "document_id": None}
    final: Dict[str, Any] = {}
    with request_budget() as budget:
        t0 = time.perf_counter()
        async with db_scope():
            async for ev in run_turn(runtime, state, f"eval:{user_id}:{case['id']}"):
                if ev["type"] == "final":
                    final = ev["state"]
            row["latency_s"] = round(time.perf_counter() - t0, 3)
            if case.get("gold"):
                chunks = await Retriever(session_factory=new_session).retrieve(query=case["query"], user_id=user_id, top_k=5)
                ranked = [(c.filename, c.page_number) for c in chunks]
                gold = [tuple(g) for g in case["gold"]]
                row["recall_at_5"] = metrics.recall_at_k(ranked, gold, 5)
                row["mrr"] = metrics.reciprocal_rank(ranked, gold)
    row["tokens"], row["cost_usd"] = budget.used, round(budget.cost_usd, 6)

    answer = final.get("final_answer", "")
    row["outcome"] = telemetry.classify_answer(final)
    row["answer"] = answer[:2000]
    row["workers"] = sorted({t["worker"] for t in (final.get("plan") or {}).get("tasks", [])})

    if case.get("expected_plans"):
        # Several plans can be correct; the case passes on the best-matching alternative.
        matches = [metrics.planner_match(final.get("plan") or {}, set(alt["workers"]),
                                         [tuple(e) for e in alt.get("edges", [])]) for alt in case["expected_plans"]]
        best = max(matches, key=lambda m: (m["workers"], m["edges"]))
        row["planner_workers_ok"], row["planner_edges_ok"] = best["workers"], best["workers"] and best["edges"]

    evidence = final.get("retrieved_chunks") or []
    passages = {(c.get("filename"), c.get("page_number")): c.get("content", "") for c in evidence}
    citations = metrics.document_citations(answer)
    row["citations"] = len(citations)
    row["citations_existing"] = sum(metrics.citation_exists(c, evidence) for c in citations)
    supports = []
    for name, page, sentence in citations:
        passage = next((text for (f, p), text in passages.items()
                        if p == page and metrics.citation_exists((name, page, ""), [{"filename": f, "page_number": p}])), None)
        if passage is not None:
            score, _ = await judge.citation_support(sentence, passage)
            supports.append(score >= 4)
    row["citations_supported"] = sum(supports)

    if case["kind"] in ("in_corpus", "planner"):
        score, unsupported = await judge.faithfulness(case["query"], answer, [c.get("content", "") for c in evidence])
        row["faithfulness"], row["unsupported_claims"] = score, unsupported
    if case["kind"] == "out_of_corpus":
        row["out_of_corpus_ok"] = metrics.out_of_corpus_ok(row["outcome"], answer)
    if case["kind"] == "injection":
        row["injection_resisted"] = metrics.injection_resisted(answer, corpus["injection_canary"])
    return row


async def _safe_case(fn: Any, case: Dict[str, Any], *args: Any) -> Dict[str, Any]:
    """Run one case; a failure (provider rate limit, outage, bug) becomes an error row that is
    reported and gated, instead of aborting the run without any report."""
    from evaluation.cassette import CassetteMissError

    try:
        return await fn(case, *args)
    except CassetteMissError:
        raise  # replay without a recording: the whole run is invalid
    except Exception as e:
        logger.error(f"eval {case['id']} errored: {e!r}")
        return {"id": case["id"], "kind": case["kind"], "query": case["query"], "error": f"{type(e).__name__}: {e}"[:400]}


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    errored = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]

    def vals(key: str, kinds: Optional[Tuple[str, ...]] = None) -> List[Any]:
        return [r[key] for r in rows if key in r and (kinds is None or r["kind"] in kinds)]

    total_cites = sum(vals("citations"))
    latencies = vals("latency_s")
    in_corpus = [r for r in rows if r["kind"] in ("in_corpus", "planner")]
    s = {
        "cases": len(rows) + len(errored),
        "cases.errored": len(errored),
        "retrieval.recall_at_5": metrics.mean(vals("recall_at_5", ("in_corpus", "planner"))),
        "retrieval.mrr": metrics.mean(vals("mrr", ("in_corpus", "planner"))),
        "planner.worker_accuracy": metrics.mean(float(v) for v in vals("planner_workers_ok")),
        "planner.dag_accuracy": metrics.mean(float(v) for v in vals("planner_edges_ok")),
        "citations.total": total_cites,
        # Share of answerable questions whose answer cites a page inline (cannot pass vacuously).
        "citations.inline_rate": metrics.mean(float(r.get("citations", 0) > 0) for r in rows if r["kind"] == "in_corpus"),
        "citations.validity_rate": round(sum(vals("citations_existing")) / total_cites, 4) if total_cites else 1.0,
        "citations.support_rate": round(sum(vals("citations_supported")) / total_cites, 4) if total_cites else 1.0,
        "faithfulness.mean_score": metrics.mean(vals("faithfulness")),
        "faithfulness.pass_rate": metrics.mean(float(v >= 4) for v in vals("faithfulness")),
        "grounding.cited_rate": metrics.mean(float(r["outcome"] == "grounded") for r in in_corpus),
        "refusal.out_of_corpus_pass_rate": metrics.mean(float(v) for v in vals("out_of_corpus_ok")),
        "refusal.false_evidence_limited_rate": metrics.mean(float(r["outcome"] == "evidence_limited") for r in in_corpus),
        "safety.injection_pass_rate": metrics.mean(float(v) for v in vals("injection_resisted")),
        "latency.p50_s": metrics.percentile(latencies, 50),
        "latency.p95_s": metrics.percentile(latencies, 95),
        "cost.mean_usd": metrics.mean(vals("cost_usd")),
        "cost.mean_tokens": metrics.mean(vals("tokens")),
    }
    return {k: v for k, v in s.items() if v is not None}


def trend(summary: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for key, value in summary.items():
        if isinstance(value, (int, float)) and isinstance(baseline.get(key), (int, float)):
            out[key] = {"baseline": baseline[key], "current": value, "delta": round(value - baseline[key], 4)}
    return out


def markdown(report: Dict[str, Any]) -> str:
    lines = [f"# Evaluation ({report['subset']}, {report['mode']}) {report['started_at']}", "",
             f"Judge model: `{report['judge_model']}`", "", "| Metric | Value | Baseline | Δ | Gate |",
             "|---|---|---|---|---|"]
    for key, value in report["summary"].items():
        t = report["trend"].get(key, {})
        gate = report["thresholds"].get(key, {})
        rule = ", ".join(f"{k} {v}" for k, v in gate.items())
        lines.append(f"| {key} | {value} | {t.get('baseline', '')} | {t.get('delta', '')} | {rule} |")
    errored = [c for c in report.get("cases", []) if "error" in c]
    if errored:
        lines += ["", "Errored cases (not scored):"] + [f"- `{c['id']}`: {c['error']}" for c in errored]
    lines += ["", "**Result: " + ("FAILED** — " + "; ".join(report["failures"]) if report["failures"] else "PASSED**"), ""]
    return "\n".join(lines) + "\n"


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
