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

def _client_ip():
    """A fresh address per test client: the per-IP rate limits live in the shared real Redis,
    so every integration test calling from 127.0.0.1 would share (and exhaust) one budget."""
    return f"10.{uuid.uuid4().int % 250}.{uuid.uuid4().int % 250}.{uuid.uuid4().int % 250 + 1}"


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


async def test_failed_document_can_be_retried_by_reupload_and_by_endpoint(world):
    import io

    from httpx import ASGITransport, AsyncClient

    from app.api.dependencies import get_current_user, get_db
    from app.main import app

    maker, uid = world["maker"], world["user_id"]
    data = pdf_bytes()

    async def db():
        async with maker() as s:
            yield s

    app.dependency_overrides[get_current_user] = lambda: User(id=uid, email="x@test.invalid", hashed_password="x",
                                                             is_active=True, token_version=0)
    app.dependency_overrides[get_db] = db
    try:
        async with AsyncClient(transport=ASGITransport(app=app, client=(_client_ip(), 4000)), base_url="http://test") as c:
            up = (await c.post("/api/v1/documents/upload",
                               files={"file": ("t.pdf", io.BytesIO(data), "application/pdf")})).json()
            async with maker() as s:  # ingestion failed for good
                doc = await s.get(Document, up["id"])
                doc.status, doc.error_message, doc.ingestion_attempts = "failed", "boom", 2
                await s.commit()

            again = (await c.post("/api/v1/documents/upload",
                                  files={"file": ("t.pdf", io.BytesIO(data), "application/pdf")})).json()
            assert again["id"] == up["id"] and again["status"] == "queued"  # same doc, retried

            assert (await c.post(f"/api/v1/documents/{up['id']}/retry")).status_code == 409  # queued, not stuck
            async with maker() as s:
                doc = await s.get(Document, up["id"])
                doc.status = "failed"
                await s.commit()
            retried = await c.post(f"/api/v1/documents/{up['id']}/retry")
            assert retried.status_code == 200 and retried.json()["status"] == "queued"
    finally:
        app.dependency_overrides.clear()
    async with maker() as s:
        assert (await s.get(Document, up["id"])).ingestion_attempts == 0


async def test_reconciler_requeues_stuck_documents_then_gives_up(world):
    from datetime import datetime, timedelta, timezone

    from app.documents.lifecycle import reconcile_stuck

    maker, uid = world["maker"], world["user_id"]
    path = world["dir"] / "s.pdf"
    path.write_bytes(pdf_bytes())
    doc_id = await make_doc(maker, uid, path)
    sent = []
    later = datetime.now(timezone.utc) + timedelta(minutes=settings.DOC_STUCK_TTL_MINUTES + 1)

    for attempt in range(1, settings.DOC_MAX_RECOVERY_ATTEMPTS + 1):
        async with maker() as s:
            out = await reconcile_stuck(s, now=later + timedelta(hours=attempt), send=lambda d, u: sent.append(d))
        assert doc_id in out["requeued"]
    async with maker() as s:
        out = await reconcile_stuck(s, now=later + timedelta(days=1), send=lambda d, u: sent.append(d))
        doc = await s.get(Document, doc_id)
    assert doc_id in out["failed"] and doc.status == "failed" and doc.last_error["error"] == "stuck"
    assert sent.count(doc_id) == settings.DOC_MAX_RECOVERY_ATTEMPTS


async def test_dead_letter_marks_the_document_failed(world):
    from app.documents.lifecycle import mark_dead_lettered

    maker, uid = world["maker"], world["user_id"]
    path = world["dir"] / "d.pdf"
    path.write_bytes(pdf_bytes())
    doc_id = await make_doc(maker, uid, path)
    async with maker() as s:
        assert await mark_dead_lettered(s, doc_id, {"error": "x", "error_type": "RuntimeError"}, attempts=4)
        doc = await s.get(Document, doc_id)
    assert doc.status == "failed" and doc.last_error["dead_lettered"] is True and doc.last_error["attempts"] == 4


class StreamOnlyUpload:
    """An UploadFile that refuses to be read whole: uploads must be streamed."""

    def __init__(self, data: bytes, filename="t.pdf"):
        self.filename = filename
        self._data = data
        self._pos = 0

    async def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            raise AssertionError("upload read into memory in one piece")
        chunk = self._data[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk


async def test_upload_is_streamed_validated_and_quota_checked(world, monkeypatch):
    from fastapi import HTTPException

    maker, uid, folder = world["maker"], world["user_id"], world["dir"]
    async with maker() as s:
        doc = await IngestionService(s).enqueue_upload(StreamOnlyUpload(pdf_bytes()), uid)
    assert doc.status == "queued" and Path(doc.file_path).exists()
    assert not list(folder.glob("*.part"))

    # Too big: rejected while streaming, nothing left behind.
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 0)
    async with maker() as s:
        with pytest.raises(HTTPException) as exc:
            await IngestionService(s).enqueue_upload(StreamOnlyUpload(pdf_bytes(3)), uid)
    assert exc.value.status_code == 413
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 50)

    # Encrypted PDF: rejected before anything is queued.
    enc = pymupdf.open(stream=pdf_bytes(), filetype="pdf").tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    async with maker() as s:
        with pytest.raises(HTTPException) as exc:
            await IngestionService(s).enqueue_upload(StreamOnlyUpload(enc), uid)
    assert exc.value.status_code == 400

    # Storage quota.
    monkeypatch.setattr(settings, "USER_STORAGE_QUOTA_MB", 0)
    async with maker() as s:
        with pytest.raises(HTTPException) as exc:
            await IngestionService(s).enqueue_upload(StreamOnlyUpload(pdf_bytes(4)), uid)
    assert exc.value.status_code == 403 and "storage" in exc.value.detail.lower()

    assert sorted(p.name for p in folder.iterdir()) == [Path(doc.file_path).name]  # only the accepted file
    async with maker() as s:
        assert len((await s.execute(select(Document.id).where(Document.user_id == uid))).all()) == 1


async def test_deleting_a_document_removes_its_file_and_vectors(world):
    from httpx import ASGITransport, AsyncClient

    from app.api.dependencies import get_current_user, get_db
    from app.main import app

    maker, uid = world["maker"], world["user_id"]
    path = world["dir"] / "del.pdf"
    path.write_bytes(pdf_bytes())
    doc_id = await make_doc(maker, uid, path)
    async with maker() as s:
        await IngestionService(s).run_ingestion_pipeline(doc_id, uid)
    assert await chunk_ids(maker, doc_id)

    async def db():
        async with maker() as s:
            yield s

    app.dependency_overrides[get_current_user] = lambda: User(id=uid, email="x@test.invalid", hashed_password="x",
                                                             is_active=True, token_version=0)
    app.dependency_overrides[get_db] = db
    try:
        async with AsyncClient(transport=ASGITransport(app=app, client=(_client_ip(), 4000)), base_url="http://test") as c:
            assert (await c.delete(f"/api/v1/documents/{doc_id}")).status_code == 204
    finally:
        app.dependency_overrides.clear()
    assert not path.exists()
    assert await chunk_ids(maker, doc_id) == []
    async with maker() as s:
        assert await s.get(Document, doc_id) is None
