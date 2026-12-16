"""Phase 6: ingestion is idempotent, recoverable and cleans up after itself (real Postgres)."""
import uuid
from pathlib import Path

import pymupdf
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.db.models.user import User
from app.documents.ingestion_service import IngestionService

pytestmark = pytest.mark.integration


def pdf_bytes(pages=2) -> bytes:
    doc = pymupdf.open()
    for p in range(1, pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 780),
                            f"Page {p}. " + "Irreversible pulpitis shows lingering pain to cold. " * 40, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
async def world(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "USE_ASYNC_INGESTION", False)
    engine = create_async_engine(settings.DATABASE_URL)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    user_id = str(uuid.uuid4())
    async with maker() as s:
        s.add(User(id=user_id, email=f"ing-{user_id}@test.invalid", hashed_password="x", full_name="I"))
        await s.commit()
    yield {"maker": maker, "user_id": user_id, "dir": Path(tmp_path)}
    async with maker() as s:
        await s.execute(User.__table__.delete().where(User.id == user_id))
        await s.commit()
    await engine.dispose()


async def chunk_ids(maker, doc_id):
    async with maker() as s:
        return sorted((await s.execute(select(DocumentChunk.id).where(DocumentChunk.document_id == doc_id))).scalars())


async def make_doc(maker, user_id, path):
    async with maker() as s:
        doc = Document(id=str(uuid.uuid4()), user_id=user_id, filename="t.pdf", file_path=str(path),
                       file_size_bytes=path.stat().st_size, status="queued")
        s.add(doc)
        await s.commit()
        return doc.id


async def test_reingesting_a_document_replaces_its_chunks_with_the_same_ids(world):
    maker, uid = world["maker"], world["user_id"]
    path = world["dir"] / "a.pdf"
    path.write_bytes(pdf_bytes())
    doc_id = await make_doc(maker, uid, path)

    async with maker() as s:
        await IngestionService(s).run_ingestion_pipeline(doc_id, uid)
    first = await chunk_ids(maker, doc_id)
    async with maker() as s:  # a retry, or a re-run after a crash
        doc = await IngestionService(s).run_ingestion_pipeline(doc_id, uid)
    second = await chunk_ids(maker, doc_id)

    assert first and first == second  # deterministic ids, no duplicates
    assert doc.status == "ready" and doc.chunk_count == len(second)
