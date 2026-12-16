import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.logging import logger
from app.graph.metrics import GRAPH_METRICS
from app.graph.state import ExecutionPlan, TaskResult, TaskStatus
from app.graph.streaming import emit, stream_text
from app.llm.schemas import ComplexityLevel, LLMMessage, TaskType
from app.prompts.fencing import fence, with_trust_policy

_WORKER_LABELS = {
    "rag": "searching your documents",
    "research": "searching the research literature",
    "web": "searching trusted web sources",
    "tutor": "writing the explanation",
    "direct_answer": "writing the answer",
    "mcq": "creating practice questions",
    "flashcard": "creating flashcards",
}
EXPLANATORY_WORKERS = ("tutor", "direct_answer")
EVIDENCE_WORKERS = ("rag", "research", "web")
STUDY_WORKERS = ("mcq", "flashcard")

UNVERIFIED = "[unverified citation removed]"

SYNTHESIS_SYSTEM_PROMPT = """You are the final writer for a student study assistant.
Several steps have already run: explanations written by other assistants, and evidence from the
student's documents, research papers and trusted web sources. Write ONE coherent, well-structured
answer to the student's question from that material.

Rules:
- Use only facts supported by the material provided. If the material does not cover something, say so.
- Do not repeat yourself and do not mention the internal steps, tasks or assistants.
- Cite document excerpts as [filename, p.N] exactly as labelled, papers by PMID or DOI, and web
  sources by URL, only when that source appears in the material.
- Do not include practice questions or flashcards; they are appended separately."""


def pick_final_writer(plan: Optional[ExecutionPlan]) -> Optional[str]:
    """The task whose text is the answer, streamed as it is written: the plan's only
    explanatory task. With several (or none) the aggregator writes the answer itself."""
    if not plan:
        return None
    explanatory = [t.task_id for t in plan.tasks if t.worker in EXPLANATORY_WORKERS]
    return explanatory[0] if len(explanatory) == 1 else None


# ---------------------------------------------------------------------------------------------
# Grounding: every citation in the answer must point at evidence that was actually retrieved.
# ---------------------------------------------------------------------------------------------
_DOC_CITE = re.compile(r"\[([^\[\]\n]{1,200}?),\s*p(?:age)?\.?\s*(\d{1,5})(?:,[^\[\]\n]{0,60})?\]", re.IGNORECASE)
_PMID = re.compile(r"\bPMID[:\s#]*(\d{4,9})\b", re.IGNORECASE)
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\]\)>,;\"']+)")
_URL = re.compile(r"https?://[^\s\]\)>\"']+")


def _norm_name(name: str) -> str:
    name = re.sub(r"\.(pdf|docx?|pptx?)$", "", name.strip().lower())
    return re.sub(r"[\s_\-]+", " ", name).strip()


def _norm_url(url: str) -> str:
    return url.rstrip(".,;:").rstrip("/").lower()


def normalize_citation_brackets(text: str) -> str:
    """Some models cite with CJK lenticular brackets (gpt-oss: 【file, p.N】). Rewrite them as
    [file, p.N] so every citation goes through the same grounding check and display."""
    return re.sub(r"【([^【】\n]{1,260})】", r"[\1]", text)


def check_grounding(
    answer: str,
    documents: Sequence[Dict[str, Any]] = (),
    papers: Sequence[Dict[str, Any]] = (),
    web_sources: Sequence[Dict[str, Any]] = (),
) -> Tuple[str, int]:
    """Replace citations that do not match the evidence with a visible marker.
    Returns (checked answer, number of citations removed)."""
    doc_pages = {(_norm_name(str(d.get("filename") or "")), str(d.get("page_number"))) for d in documents}
    pmids = {str(p.get("pmid")) for p in papers if p.get("pmid")}
    dois = {str(p.get("doi")).lower().rstrip(".") for p in papers if p.get("doi")}
    urls = {_norm_url(str(s.get("url"))) for s in [*papers, *web_sources] if s.get("url")}
    urls |= {_norm_url(f"https://doi.org/{d}") for d in dois}
    removed = 0

    def doc_ok(name: str, page: str) -> bool:
        cited = _norm_name(name)
        return any(page == p and cited and (cited == f or cited in f or f in cited) for f, p in doc_pages if f)

    def sub(pattern: "re.Pattern[str]", valid) -> None:
        nonlocal answer, removed

        def repl(m: "re.Match[str]") -> str:
            nonlocal removed
            if valid(m):
                return m.group(0)
            removed += 1
            return UNVERIFIED

        answer = pattern.sub(repl, answer)

    sub(_DOC_CITE, lambda m: doc_ok(m.group(1), m.group(2)))
    sub(_URL, lambda m: _norm_url(m.group(0)) in urls)
    sub(_PMID, lambda m: m.group(1) in pmids)
    sub(_DOI, lambda m: m.group(1).lower().rstrip(".") in dois)
    if removed:
        GRAPH_METRICS.citations_removed += removed
    return answer, removed


class ResultAggregator:
    """
    Turns task results into one answer: the explanation (the final writer's text, or an
    LLM synthesis when there are several explanations or only evidence), then study items
    verbatim, then short student-facing notes. Every citation is checked against the
    evidence, and the reported provider/model is the one that wrote the explanation.
    """

    def __init__(self, router: Any = None):
        self.router = router

    @staticmethod
    def render_failure_text(failed_tasks) -> str:
        """Student-facing failure message. Worker errors stay in the server logs."""
        return (
            "Sorry, I couldn't finish your request: something went wrong while "
            + ", ".join(ResultAggregator._failed_steps(failed_tasks))
            + ".\n\nPlease try again in a moment, or ask for one thing at a time."
        )

    @staticmethod
    def _failed_steps(failed_tasks) -> List[str]:
        steps: List[str] = []
        for f in failed_tasks:
            logger.warning(f"Task {f.task_id} ({f.worker}) failed: {f.error}")
            label = _WORKER_LABELS.get(f.worker, "one of the steps")
            if label not in steps:
                steps.append(label)
        return steps

    async def aggregate(
        self,
        task_results: List[TaskResult],
        plan: Optional[ExecutionPlan] = None,
        original_query: str = "",
        final_writer_task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        doc_citations: List[Dict[str, Any]] = []
        paper_citations: List[Dict[str, Any]] = []
        web_citations: List[Dict[str, Any]] = []
        retrieved_chunks: List[Dict[str, Any]] = []
        research_sources: List[Dict[str, Any]] = []
        study_artifacts: List[Dict[str, Any]] = []
        explanations: List[TaskResult] = []
        evidence: List[TaskResult] = []
        study_texts: List[str] = []
        seen_citation_ids, seen_chunk_ids, seen_papers, seen_urls = set(), set(), set(), set()

        completed = [r for r in task_results if r.status == TaskStatus.COMPLETED and r.output]
        failed = [r for r in task_results if r.status in (TaskStatus.FAILED, TaskStatus.BLOCKED)]

        for res in completed:
            for d in (res.citations or {}).get("documents", []):
                cid = d.get("chunk_id") or f"{d.get('filename')}-{d.get('page_number')}"
                if cid not in seen_citation_ids:
                    seen_citation_ids.add(cid)
                    doc_citations.append(d)
            for p in (res.citations or {}).get("research_papers", []):
                pid = p.get("pmid") or p.get("doi") or p.get("title")
                if pid not in seen_papers:
                    seen_papers.add(pid)
                    paper_citations.append(p)
            for w in (res.citations or {}).get("web_sources", []):
                wid = w.get("url") or w.get("card_id")
                if wid not in seen_urls:
                    seen_urls.add(wid)
                    web_citations.append(w)

            output: Dict[str, Any] = res.output if isinstance(res.output, dict) else {"text": str(res.output)}
            for c in output.get("chunks") or []:
                cid = c.get("chunk_id") or f"{c.get('filename')}-{c.get('page_number')}"
                if cid not in seen_chunk_ids:  # separate from citation ids (they overlap by design)
                    seen_chunk_ids.add(cid)
                    retrieved_chunks.append(c)
            research_sources.extend(output.get("articles") or [])

            if res.worker in EXPLANATORY_WORKERS and output.get("text"):
                explanations.append(res)
            elif res.worker in EVIDENCE_WORKERS:
                evidence.append(res)
            elif res.worker in STUDY_WORKERS:
                study_artifacts.extend(output.get("items") or [])
                if output.get("text"):
                    study_texts.append(output["text"])

        provider: Optional[str] = None
        model: Optional[str] = None
        body = ""
        if len(explanations) == 1:
            out = explanations[0].output
            body = out.get("text", "")
            provider, model = out.get("provider"), out.get("model")
            if explanations[0].task_id != final_writer_task_id:
                emit({"type": "token", "token": body, "provider": provider, "model": model})
        elif explanations or (evidence and not study_texts):
            # Evidence with only study items (e.g. "make 3 MCQs from my notes"): the items are the
            # answer; synthesizing an explanation as well duplicated them (seen live).
            body, provider, model = await self._synthesize(original_query, explanations, evidence)
        if provider is None:
            for res in completed:  # e.g. a study-only turn: report who wrote the items
                if isinstance(res.output, dict) and res.output.get("provider"):
                    provider, model = res.output["provider"], res.output.get("model")
                    break

        sections = [s for s in [body.strip(), *[t.strip() for t in study_texts]] if s]
        if not sections:
            final_text = (
                self.render_failure_text(failed) if failed
                else "I couldn't produce an answer for that. Could you rephrase or add a little more detail?"
            )
        else:
            for text in (t.strip() for t in study_texts if t.strip()):
                prefix = "\n\n" if body.strip() or text != sections[0] else ""
                emit({"type": "token", "token": prefix + text, "provider": provider, "model": model})
            final_text = "\n\n".join(sections)
            if failed:
                final_text += (
                    "\n\n_Note: I couldn't complete every step ("
                    + ", ".join(self._failed_steps(failed))
                    + "), so this answer may be incomplete._"
                )

        if any(r.worker in EVIDENCE_WORKERS for r in task_results) and not (
            doc_citations or paper_citations or web_citations
        ):
            final_text += (
                "\n\n_Evidence note: no relevant passages were found in your documents, the research "
                "literature or trusted web sources for this question, so this answer is not source-backed._"
            )

        final_text = normalize_citation_brackets(final_text)
        final_text, removed = check_grounding(final_text, doc_citations or retrieved_chunks, paper_citations, web_citations)
        if removed:
            final_text += (
                f"\n\n_{removed} citation(s) could not be matched to the sources that were retrieved "
                "and were removed._"
            )

        return {
            "final_answer": final_text,
            "answer": final_text,  # Backward compatibility
            "citations": {"documents": doc_citations, "research_papers": paper_citations, "web_sources": web_citations},
            "study_artifacts": study_artifacts,
            "retrieved_chunks": retrieved_chunks,
            "research_sources": research_sources,
            "provider": provider,
            "model": model,
        }

    async def _synthesize(
        self, query: str, explanations: List[TaskResult], evidence: List[TaskResult]
    ) -> Tuple[str, Optional[str], Optional[str]]:
        if self.router is None:  # no LLM available: present the material in order
            parts = [r.output.get("text", "") for r in explanations] or [r.output.get("text", "") for r in evidence]
            text = "\n\n".join(p for p in parts if p)
            emit({"type": "token", "token": text, "provider": None, "model": None})
            return text, None, None

        blocks = [fence(f"{r.worker}_draft", r.output.get("text", ""), source=f"task {r.task_id}") for r in explanations]
        blocks += [fence(f"{r.worker}_evidence", r.output.get("text", ""), source=f"task {r.task_id}") for r in evidence]
        messages = [
            LLMMessage(role="system", content=with_trust_policy(SYNTHESIS_SYSTEM_PROMPT)),
            LLMMessage(role="user", content=f"Student question: {query}\n\nMaterial:\n" + "\n\n".join(blocks)),
        ]
        context_length = sum(len(b) for b in blocks)
        return await stream_text(
            self.router,
            task_type=TaskType.RESEARCH_SYNTHESIS,
            messages=messages,
            complexity=ComplexityLevel.HIGH,
            context_length=context_length,
            temperature=0.4,
        )
