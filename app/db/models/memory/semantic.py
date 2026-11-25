import uuid
from datetime import datetime
from typing import Optional, List
from sqlalchemy import String, ForeignKey, Integer, Float, Boolean, Text, DateTime, Index, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector
from app.db.base import Base, TimestampMixin
from app.core.config import settings


class SemanticMemory(Base, TimestampMixin):
    """Normalized semantic facts about the user (preferences, goals, knowledge_state, learning_style, profile_fact)."""
    __tablename__ = "semantic_memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    memory_type: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_summary: Mapped[str] = mapped_column(String(280), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.7, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_recalled_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    recall_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    embedding_record: Mapped[Optional["SemanticMemoryEmbedding"]] = relationship(
        "SemanticMemoryEmbedding", back_populates="memory", uselist=False, cascade="all, delete-orphan"
    )
    sources: Mapped[List["SemanticMemorySource"]] = relationship(
        "SemanticMemorySource", back_populates="memory", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_sem_mem_user_type_active_upd", "user_id", "memory_type", "is_active", "updated_at"),
        Index("ix_sem_mem_user_summary", "user_id", "content_summary"),
    )


class SemanticMemoryEmbedding(Base):
    """Separate embedding table so model upgrades never mutate semantic_memories content."""
    __tablename__ = "semantic_memory_embeddings"

    memory_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("semantic_memories.id", ondelete="CASCADE"), primary_key=True
    )
    embedding: Mapped[list] = mapped_column(Vector(settings.EMBED_DIMENSION), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(64), default=settings.EMBED_MODEL, nullable=False)
    embedded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    memory: Mapped["SemanticMemory"] = relationship("SemanticMemory", back_populates="embedding_record")


class SemanticMemorySource(Base):
    """Provenance tracking for each semantic memory."""
    __tablename__ = "semantic_memory_sources"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    memory_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("semantic_memories.id", ondelete="CASCADE"), index=True, nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    source_id: Mapped[str] = mapped_column(String(36), nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    memory: Mapped["SemanticMemory"] = relationship("SemanticMemory", back_populates="sources")


class SemanticMemoryRelation(Base):
    """Lightweight knowledge graph edges between semantic memories."""
    __tablename__ = "semantic_memory_relations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    subject_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("semantic_memories.id", ondelete="CASCADE"), nullable=False
    )
    relation: Mapped[str] = mapped_column(String(64), nullable=False)
    object_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("semantic_memories.id", ondelete="CASCADE"), nullable=False
    )
    weight: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)


class ArchivedSemanticMemory(Base):
    """Cold-archive table for decayed/inactive semantic memories (never hard-deleted except GDPR)."""
    __tablename__ = "archived_semantic_memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    memory_type: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_summary: Mapped[str] = mapped_column(String(280), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    recall_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_recalled_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    archived_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
