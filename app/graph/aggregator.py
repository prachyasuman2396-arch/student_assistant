from typing import Dict, Any, List, Optional
from app.graph.state import TaskResult, TaskStatus, ExecutionPlan


_WORKER_LABELS = {
    "rag": "searching your documents",
    "research": "searching the research literature",
    "web": "searching trusted web sources",
    "tutor": "writing the explanation",
    "direct_answer": "writing the answer",
    "mcq": "creating practice questions",
    "flashcard": "creating flashcards",
}


class ResultAggregator:
    """
    ResultAggregator collects, merges, and formats outputs from all completed tasks.
    Preserves task IDs, deduplicates citation metadata, compiles study artifacts,
    and produces the final grounded answer.
    """

    @staticmethod
    def render_failure_text(failed_tasks) -> str:
        """Student-facing failure message. Worker errors stay in the server logs."""
        from app.core.logging import logger

        steps = []
        for f in failed_tasks:
            logger.warning(f"Task {f.task_id} ({f.worker}) failed: {f.error}")
            label = _WORKER_LABELS.get(f.worker, "one of the steps")
            if label not in steps:
                steps.append(label)
        return (
            "Sorry, I couldn't finish your request: something went wrong while "
            + ", ".join(steps)
            + ".\n\nPlease try again in a moment, or ask for one thing at a time."
        )

    def aggregate(
        self,
        task_results: List[TaskResult],
        plan: Optional[ExecutionPlan] = None,
        original_query: str = "",
    ) -> Dict[str, Any]:
        """
        Aggregates task outputs into a unified response structure.
        """
        text_outputs: List[str] = []
        doc_citations: List[Dict[str, Any]] = []
        paper_citations: List[Dict[str, Any]] = []
        web_citations: List[Dict[str, Any]] = []
        study_artifacts: List[Dict[str, Any]] = []
        retrieved_chunks: List[Dict[str, Any]] = []
        research_sources: List[Dict[str, Any]] = []
        completed_workers = set()

        seen_chunk_ids = set()
        seen_paper_ids = set()
        seen_web_urls = set()

        for res in task_results:
            if res.status != TaskStatus.COMPLETED or not res.output:
                continue

            completed_workers.add(res.worker)

            # Extract citations
            if res.citations:
                for d in res.citations.get("documents", []):
                    cid = d.get("chunk_id") or f"{d.get('filename')}-{d.get('page_number')}"
                    if cid not in seen_chunk_ids:
                        seen_chunk_ids.add(cid)
                        doc_citations.append(d)

                for p in res.citations.get("research_papers", []):
                    pid = p.get("pmid") or p.get("doi") or p.get("title")
                    if pid not in seen_paper_ids:
                        seen_paper_ids.add(pid)
                        paper_citations.append(p)

                for w in res.citations.get("web_sources", []):
                    wurl = w.get("url") or w.get("card_id")
                    if wurl not in seen_web_urls:
                        seen_web_urls.add(wurl)
                        web_citations.append(w)

            # Worker-specific output extraction
            if isinstance(res.output, dict):
                # RAG chunks
                if "chunks" in res.output and isinstance(res.output["chunks"], list):
                    for c in res.output["chunks"]:
                        cid = c.get("chunk_id") or f"{c.get('filename')}-{c.get('page_number')}"
                        if cid not in seen_chunk_ids:
                            retrieved_chunks.append(c)

                # Research articles
                if "articles" in res.output and isinstance(res.output["articles"], list):
                    for a in res.output["articles"]:
                        research_sources.append(a)

                # Study artifacts
                if "items" in res.output and res.worker in ("mcq", "flashcard"):
                    study_artifacts.extend(res.output["items"])

                # Text output
                text = res.output.get("text", "")
                if text:
                    # If this is a primary explanatory worker (tutor or direct_answer)
                    if res.worker in ("tutor", "direct_answer"):
                        text_outputs.append(text)
                    # For study workers, include their rendered cards
                    elif res.worker in ("mcq", "flashcard"):
                        text_outputs.append(text)
            elif isinstance(res.output, str):
                text_outputs.append(res.output)

        # Check if all tasks failed or produced no text
        if not text_outputs:
            failed_tasks = [r for r in task_results if r.status in (TaskStatus.FAILED, TaskStatus.BLOCKED)]
            if failed_tasks:
                final_text = self.render_failure_text(failed_tasks)
            else:
                final_text = "I have processed your query, but no substantive answer could be generated."
        else:
            final_text = "\n\n---\n\n".join(text_outputs)

        # Check evidence limitation notice
        has_retrieval_task = any(r.worker in ("rag", "research", "web") for r in task_results)
        if has_retrieval_task and not doc_citations and not paper_citations and not web_citations:
            final_text = (
                "**Evidence Limitation Notice:**\n"
                "No relevant passages were found in your uploaded documents, peer-reviewed queries, or web sources for this specific search.\n\n"
                + final_text
            )

        citations = {
            "documents": doc_citations,
            "research_papers": paper_citations,
            "web_sources": web_citations,
        }

        return {
            "final_answer": final_text,
            "answer": final_text,  # Backward compatibility
            "citations": citations,
            "study_artifacts": study_artifacts,
            "retrieved_chunks": retrieved_chunks,
            "research_sources": research_sources,
        }
