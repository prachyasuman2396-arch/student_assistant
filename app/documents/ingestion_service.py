import hashlib
import os
import uuid
from typing import List, Tuple, Union

import anyio
import anyio.to_thread
import aiofiles
from fastapi import HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import logger
from app.core.observability import traceable
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.db.repositories.document_repo import DocumentRepository
from app.documents.embedder import AdaptiveChunker
from app.rag.models import get_embedder
from app.documents.extractors import ExtractionCoordinator
from app.documents.triage import PageTriager


UPLOAD_CHUNK_BYTES = 1024 * 1024


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(f"Could not remove {path}: {e!r}")


class UploadStorage:
    """Stores raw uploads in UPLOAD_STORAGE_DIR, a volume shared by the API and the
    ingestion worker (which opens ``Document.file_path`` as a local file).

    File names are server-generated; the user's filename is kept only in the database.
    """

    @staticmethod
    def adopt(tmp_path: str) -> str:
        """Give a streamed temporary upload its final, server-generated name."""
        dest_path = os.path.join(settings.UPLOAD_STORAGE_DIR, f"{uuid.uuid4().hex}.pdf")
        os.replace(tmp_path, dest_path)
        return dest_path

    @staticmethod
    def remove(path: str) -> None:
        _remove_quietly(path)

    @staticmethod
    async def save_bytes(data: bytes) -> str:
        os.makedirs(settings.UPLOAD_STORAGE_DIR, exist_ok=True)
        dest_path = os.path.join(settings.UPLOAD_STORAGE_DIR, f"{uuid.uuid4().hex}.pdf")
        async with aiofiles.open(dest_path, "xb") as out_f:
            await out_f.write(data)
        return dest_path


CHUNK_ID_NAMESPACE = uuid.UUID("5b1e9d0c-1b5f-4d6a-9a0e-6f1c2d3e4f50")


def chunk_id_for(document_id: str, page_number: int, index: int) -> str:
    """Deterministic chunk id: the same document, page and position always map to the same id."""
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, f"{document_id}:{page_number}:{index}"))


class IngestionService:
    """
    Production async ingestion service:
      1. Fast upload endpoint (<500ms): validate, dedup via sha256(file_bytes)+user_id,
         persist raw bytes, create `documents` row with status="queued", enqueue Celery job.
      2. Worker pipeline: triage -> extract -> chunk -> embed -> store -> status="ready".
    """

    def __init__(self, session: AsyncSession):
        self.session = session
        self.repo = DocumentRepository(session)
        self.triager = PageTriager()
        self.extractor = ExtractionCoordinator()
        self.chunker = AdaptiveChunker()
        self.embedder = get_embedder()

    @staticmethod
    def compute_dedup_key(file_bytes: bytes, user_id: str) -> str:
        raw_hash = hashlib.sha256(file_bytes).hexdigest()
        return hashlib.sha256(f"{raw_hash}:{user_id}".encode("utf-8")).hexdigest()

    @staticmethod
    def validate_pdf_structure(source: Union[bytes, str]) -> int:
        """Open the PDF in memory before queueing: reject unreadable, encrypted or
        over-long files so they never reach extraction or paid vision calls."""
        import pymupdf

        try:
            doc = pymupdf.open(source, filetype="pdf") if isinstance(source, str) else pymupdf.open(stream=source, filetype="pdf")
        except Exception:
            raise HTTPException(status_code=400, detail="This file isn't a readable PDF.")
        try:
            if doc.needs_pass or doc.is_encrypted:
                raise HTTPException(status_code=400, detail="Password-protected PDFs aren't supported.")
            pages = doc.page_count
        finally:
            doc.close()
        if pages < 1:
            raise HTTPException(status_code=400, detail="This PDF has no pages.")
        if pages > settings.MAX_UPLOAD_PAGES:
            raise HTTPException(
                status_code=413,
                detail=f"PDFs can have at most {settings.MAX_UPLOAD_PAGES} pages (this one has {pages}).",
            )
        return pages

    async def _stream_to_disk(self, file: UploadFile) -> Tuple[str, int, str]:
        """Copy the upload to a temporary file in 1 MB pieces, hashing as it goes.
        Returns (temp path, size, sha256). Never holds the whole file in memory."""
        max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        os.makedirs(settings.UPLOAD_STORAGE_DIR, exist_ok=True)
        tmp_path = os.path.join(settings.UPLOAD_STORAGE_DIR, f".upload-{uuid.uuid4().hex}.part")
        hasher = hashlib.sha256()
        size = 0
        try:
            async with aiofiles.open(tmp_path, "xb") as out:
                while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                    if size == 0 and not chunk[:5].startswith(b"%PDF-"):
                        raise HTTPException(status_code=400, detail="Invalid PDF file signature or corrupted file.")
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB.",
                        )
                    hasher.update(chunk)
                    await out.write(chunk)
            if size == 0:
                raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        except BaseException:
            _remove_quietly(tmp_path)
            raise
        return tmp_path, size, hasher.hexdigest()

    async def _check_quota(self, user_id: str, new_bytes: int) -> None:
        used, count = await self.repo.storage_usage(user_id)
        if count >= settings.USER_MAX_DOCUMENTS:
            raise HTTPException(status_code=403, detail=f"Document limit reached ({settings.USER_MAX_DOCUMENTS}). "
                                                       "Delete a document to upload another.")
        if used + new_bytes > settings.USER_STORAGE_QUOTA_MB * 1024 * 1024:
            raise HTTPException(status_code=403, detail=f"Storage quota of {settings.USER_STORAGE_QUOTA_MB} MB "
                                                       "reached. Delete a document to upload another.")

    async def enqueue_upload(self, file: UploadFile, user_id: str) -> Document:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        tmp_path, file_size, raw_hash = await self._stream_to_disk(file)
        keep = False
        try:
            # Structure check (readable, not encrypted, page limit) before anything is queued.
            page_count = await anyio.to_thread.run_sync(self.validate_pdf_structure, tmp_path)
            logger.info(f"Upload accepted for validation: {page_count} pages")

            dedup_hash = hashlib.sha256(f"{raw_hash}:{user_id}".encode("utf-8")).hexdigest()
            existing_doc = await self.repo.find_by_content_hash(user_id=user_id, content_hash=dedup_hash)
            if existing_doc:
                from app.documents.lifecycle import can_retry, requeue

                if can_retry(existing_doc):
                    # Uploading the same file again after a failed or stuck ingestion retries it,
                    # instead of returning the failed record forever.
                    if not os.path.exists(existing_doc.file_path):
                        existing_doc.file_path = UploadStorage.adopt(tmp_path)
                        keep = True
                    logger.info(f"Re-upload of failed/stuck doc {existing_doc.id}: requeued")
                    return await requeue(self.session, existing_doc, "re-uploaded", reset_attempts=True)
                logger.info(f"Idempotent upload hit for user={user_id}: returning existing doc {existing_doc.id}")
                return existing_doc

            await self._check_quota(user_id, file_size)
            stored_path = UploadStorage.adopt(tmp_path)
            keep = True
            try:
                doc_record = await self.repo.create(
                    user_id=user_id,
                    filename=file.filename,
                    file_path=stored_path,
                    file_size_bytes=file_size,
                    status="queued",
                    content_hash=dedup_hash,
                    mime_type="application/pdf",
                    embedding_model=self.embedder.model_id,
                    embedding_dimension=self.embedder.dimension,
                )
            except BaseException:
                _remove_quietly(stored_path)
                raise
        finally:
            if not keep:
                _remove_quietly(tmp_path)

        from app.documents.lifecycle import enqueue

        enqueue(doc_record.id, user_id)
        return doc_record

    @traceable(name="ingest_document_pipeline", run_type="chain")
    async def run_ingestion_pipeline(self, document_id: str, user_id: str, final_attempt: bool = True) -> Document:
        """
        Full multi-extractor ingestion pipeline:
          triage -> extract -> chunk -> embed -> store -> status="ready"
        """
        doc = await self.repo.get_by_id(document_id=document_id, user_id=user_id)
        if not doc:
            from app.documents.lifecycle import DocumentNotFoundError

            raise DocumentNotFoundError(f"Document {document_id} not found for user {user_id}")

        await self.repo.update_status(document_id=document_id, status="processing")
        stage = "triage"

        try:
            # 1. Page-level triage (whole document first)
            triage_res = self.triager.triage_pdf(doc.file_path)

            # 2. Routed extraction
            stage = "extract"
            extracted_chunks = await self.extractor.extract_document(
                file_path=doc.file_path,
                doc_id=doc.id,
                triage_result=triage_res,
            )

            # 3. Adaptive chunking
            stage = "chunk"
            chunked = self.chunker.chunk_extracted(extracted_chunks)

            # 4. Bi-encoder embedding (BAAI/bge-m3 dense + sparse)
            stage = "embed"
            embedded_chunks = await self.embedder.aembed_extracted_chunks(chunked)

            # 5. Store in pgvector
            stage = "store"
            orm_chunks: List[DocumentChunk] = []
            for idx, ec in enumerate(embedded_chunks):
                orm_chunks.append(
                    DocumentChunk(
                        id=chunk_id_for(doc.id, ec.page_number, idx),
                        document_id=doc.id,
                        user_id=user_id,
                        chunk_index=idx,
                        page_number=ec.page_number,
                        parent_chunk_id=ec.parent_chunk_id,
                        section_title=ec.heading_path,
                        page_start=ec.page_number,
                        page_end=ec.page_number,
                        bbox=list(ec.bbox) if ec.bbox else None,
                        chunk_type=ec.chunk_type,
                        extractor=ec.extractor,
                        content=ec.content,
                        content_hash=ec.content_hash,
                        dense_embedding=ec.dense_embedding,
                        embedding_model=self.embedder.model_id,
                        embedding_dim=len(ec.dense_embedding),
                        sparse_values={str(k): v for k, v in ec.sparse_values.items()},
                        heading_path=ec.heading_path,
                        extraction_meta=ec.extraction_meta,
                        chunk_metadata={
                            "filename": doc.filename,
                            "page": ec.page_number,
                            "chunk_type": ec.chunk_type,
                            "extractor": ec.extractor,
                            "heading_path": ec.heading_path,
                        },
                    )
                )

            # One transaction: replace whatever an earlier (partial or complete) run stored,
            # then mark the document ready. A retry never duplicates chunks.
            updated = await self.repo.replace_chunks_and_mark_ready(
                document_id=doc.id,
                chunks=orm_chunks,
                page_count=triage_res.total_pages,
                triage_summary=triage_res.triage_summary,
            )
            if updated is None:
                logger.info(f"Document {doc.id} was deleted during ingestion; its chunks were not stored.")
                return doc
            logger.info(
                f"Document {doc.id} ready: {triage_res.total_pages} pages, "
                f"{len(orm_chunks)} chunks, triage={triage_res.triage_summary}"
            )
            return updated or doc

        except Exception as e:
            logger.error(f"Ingestion failed at stage '{stage}' for doc {document_id}: {e}", exc_info=True)
            # Between retries the document is still queued; only the last attempt marks it failed.
            await self.repo.update_status(
                document_id=document_id,
                status="failed" if final_attempt else "queued",
                error_message=str(e),
                last_error={"stage": stage, "error": str(e), "error_type": type(e).__name__},
            )
            raise
