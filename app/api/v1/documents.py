from typing import Any, Dict, List, Optional
from datetime import datetime
from app.core.rate_limit import RateLimit
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.session import get_db
from app.db.repositories.document_repo import DocumentRepository
from app.documents.ingestion_service import IngestionService, UploadStorage
from app.api.dependencies import get_current_user
from app.db.models.user import User

router = APIRouter(prefix="/documents", tags=["Documents & Textbooks"])


class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_size_bytes: int
    page_count: int
    chunk_count: int = 0
    status: str
    triage_summary: Optional[Dict[str, int]] = None
    last_error: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: datetime


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(RateLimit("upload", per_user="RATE_LIMIT_UPLOAD_PER_HOUR_USER", window_seconds=3600))],
)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = IngestionService(session)
    doc = await service.enqueue_upload(file=file, user_id=current_user.id)
    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        file_size_bytes=doc.file_size_bytes,
        page_count=doc.page_count,
        chunk_count=getattr(doc, "chunk_count", 0) or 0,
        status=doc.status,
        triage_summary=getattr(doc, "triage_summary", None),
        last_error=getattr(doc, "last_error", None),
        error_message=doc.error_message,
        created_at=doc.created_at,
    )


@router.get("", response_model=List[DocumentResponse])
async def list_documents(
    limit: int = 50,
    offset: int = 0,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    repo = DocumentRepository(session)
    docs = await repo.list_by_user(user_id=current_user.id, limit=limit, offset=offset)
    return [
        DocumentResponse(
            id=d.id,
            filename=d.filename,
            file_size_bytes=d.file_size_bytes,
            page_count=d.page_count,
            chunk_count=getattr(d, "chunk_count", 0) or 0,
            status=d.status,
            triage_summary=getattr(d, "triage_summary", None),
            last_error=getattr(d, "last_error", None),
            error_message=d.error_message,
            created_at=d.created_at,
        )
        for d in docs
    ]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(document_id=document_id, user_id=current_user.id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found or access denied.")

    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        file_size_bytes=doc.file_size_bytes,
        page_count=doc.page_count,
        chunk_count=getattr(doc, "chunk_count", 0) or 0,
        status=doc.status,
        triage_summary=getattr(doc, "triage_summary", None),
        last_error=getattr(doc, "last_error", None),
        error_message=doc.error_message,
        created_at=doc.created_at,
    )


@router.post("/{document_id}/retry", response_model=DocumentResponse)
async def retry_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Retry ingestion of a failed document, or one stuck in queued/processing."""
    from app.documents.lifecycle import can_retry, requeue

    doc = await DocumentRepository(session).get_by_id(document_id=document_id, user_id=current_user.id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found or access denied.")
    if not can_retry(doc):
        raise HTTPException(status_code=409, detail=f"Document is {doc.status}; only failed or stuck documents can be retried.")
    doc = await requeue(session, doc, "manual retry", reset_attempts=True)
    return DocumentResponse.model_validate(doc, from_attributes=True)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Delete the document, its chunks (vectors) and the stored file. Rows go first, in one
    transaction; the file is removed after the commit, so a failed delete never leaves a
    document without its file. An in-flight ingestion notices and stores nothing."""
    path = await DocumentRepository(session).delete(document_id=document_id, user_id=current_user.id)
    if path is None:
        raise HTTPException(status_code=404, detail="Document not found or access denied.")
    UploadStorage.remove(path)
    return None
