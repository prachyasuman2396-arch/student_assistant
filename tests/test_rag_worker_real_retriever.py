"""RAGWorker must work with real (non-mock) retrievers.

Regression: a function-local `import asyncio` made `asyncio` a local name for the
whole of RAGWorker.execute, so any retriever whose `retrieve` was not an AsyncMock
hit `UnboundLocalError` and the task silently came back FAILED.
"""
from app.graph.state import Task, TaskStatus
from app.graph.workers.rag_worker import RAGWorker
from app.rag.vector_store import RetrievedChunk


class PlainRetriever:
    """A production-shaped retriever: a plain class with an async pipeline_retrieve."""

    async def pipeline_retrieve(self, query, user_id, document_id=None, top_k=5):
        return [
            RetrievedChunk(
                chunk_id="c1",
                document_id="doc-1",
                filename="endo.pdf",
                page_number=12,
                content="Irreversible pulpitis presents with lingering pain to cold.",
                similarity_score=0.9,
            )
        ]


async def test_rag_worker_runs_with_plain_async_retriever():
    worker = RAGWorker(retriever_factory=PlainRetriever)
    task = Task(
        task_id="T1",
        worker="rag",
        description="Find pulpitis passages",
        expected_output="chunks",
        input_mapping={"query": "irreversible pulpitis"},
    )

    result = await worker.execute(task, {"user_id": "u1"})

    assert result.status == TaskStatus.COMPLETED, result.error
    assert result.output["chunks"][0]["chunk_id"] == "c1"
    assert result.citations["documents"][0]["citation_label"] == "[endo.pdf, p.12, text]"
