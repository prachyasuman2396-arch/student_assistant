from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc, and_
from sqlalchemy import delete as sa_delete
from app.db.models.document import Document
from app.db.models.chunk import DocumentChunk


class DocumentRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        user_id: str,
        filename: str,
        file_path: str,
        file_size_bytes: int = 0,
        page_count: int = 0,
        status: str = "pending",
        content_hash: Optional[str] = None,
        mime_type: Optional[str] = "application/pdf",
        embedding_model: Optional[str] = None,
        embedding_dimension: Optional[int] = None,
    ) -> Document:
        doc = Document(
            user_id=user_id,
            filename=filename,
            file_path=file_path,
            file_size_bytes=file_size_bytes,
            page_count=page_count,
            status=status,
            content_hash=content_hash,
            mime_type=mime_type,
            embedding_model=embedding_model,
            embedding_dimension=embedding_dimension,
        )
        self.session.add(doc)
        await self.session.commit()
        await self.session.refresh(doc)
        return doc

    async def find_by_content_hash(self, user_id: str, content_hash: str) -> Optional[Document]:
        """Detect duplicate file uploads for this student."""
        # Failed documents count too: re-uploading the same file retries that document instead
        # of creating a duplicate. Newest first, since older code could leave several rows.
        stmt = (
            select(Document)
            .where(and_(Document.user_id == user_id, Document.content_hash == content_hash))
            .order_by(desc(Document.created_at))
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id(self, document_id: str, user_id: str) -> Optional[Document]:
        stmt = select(Document).where(
            and_(
                Document.id == document_id,
                Document.user_id == user_id,
            )
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_user(self, user_id: str, limit: int = 50, offset: int = 0) -> List[Document]:
        stmt = (
            select(Document)
            .where(Document.user_id == user_id)
            .order_by(desc(Document.created_at))
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update_status(
        self,
        document_id: str,
        status: str,
        page_count: Optional[int] = None,
        chunk_count: Optional[int] = None,
        error_message: Optional[str] = None,
        last_error: Optional[dict] = None,
        triage_summary: Optional[dict] = None,
        content_hash: Optional[str] = None,
    ) -> Optional[Document]:
        stmt = select(Document).where(Document.id == document_id)
        result = await self.session.execute(stmt)
        doc = result.scalar_one_or_none()
        if not doc:
            return None
        doc.status = status
        if page_count is not None:
            doc.page_count = page_count
        if chunk_count is not None:
            doc.chunk_count = chunk_count
        if error_message is not None:
            doc.error_message = error_message
        if last_error is not None:
            doc.last_error = last_error
        if triage_summary is not None:
            doc.triage_summary = triage_summary
        if content_hash is not None:
            doc.content_hash = content_hash
        await self.session.commit()
        await self.session.refresh(doc)
        return doc

    async def delete(self, document_id: str, user_id: str) -> bool:
        doc = await self.get_by_id(document_id, user_id)
        if not doc:
            return False
        await self.session.delete(doc)
        await self.session.commit()
        return True

    async def replace_chunks_and_mark_ready(
        self,
        document_id: str,
        chunks: List[DocumentChunk],
        page_count: int,
        triage_summary: Optional[dict] = None,
    ) -> Optional[Document]:
        """Atomically replace a document's chunks and mark it ready. Returns None (and stores
        nothing) if the document was deleted meanwhile."""
        doc = (await self.session.execute(
            select(Document).where(Document.id == document_id).with_for_update()
        )).scalar_one_or_none()
        if doc is None:
            await self.session.rollback()
            return None
        await self.session.execute(sa_delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
        self.session.add_all(chunks)
        doc.status = "ready"
        doc.page_count = page_count
        doc.chunk_count = len(chunks)
        doc.error_message = None
        if triage_summary is not None:
            doc.triage_summary = triage_summary
        await self.session.commit()
        await self.session.refresh(doc)
        return doc

    async def get_chunks_by_document(self, document_id: str, user_id: str) -> List[DocumentChunk]:
        stmt = (
            select(DocumentChunk)
            .where(
                and_(
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.user_id == user_id,
                )
            )
            .order_by(DocumentChunk.chunk_index.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_parent_chunk(self, parent_chunk_id: str, user_id: str) -> Optional[DocumentChunk]:
        """Fetch parent section chunk for context expansion."""
        stmt = select(DocumentChunk).where(
            and_(
                DocumentChunk.id == parent_chunk_id,
                DocumentChunk.user_id == user_id,
            )
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()
