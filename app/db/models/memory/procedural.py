import uuid
from datetime import datetime
from typing import Optional, Dict, Any, List
from sqlalchemy import String, ForeignKey, Integer, Float, Boolean, Text, DateTime, JSON, Index, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector
from app.db.base import Base, TimestampMixin
from app.core.config import settings


class ProceduralMemory(Base, TimestampMixin):
    """Normalized procedural memory: how-to study strategies, explanation styles, error-correction routines."""
    __tablename__ = "procedural_memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    procedure_type: Mapped[str] = mapped_column(String(32), nullable=False)
    trigger: Mapped[str] = mapped_column(Text, nullable=False)
    trigger_struct: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    action_struct: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    preconditions: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    postconditions: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    success_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    success_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    learned_from: Mapped[str] = mapped_column(String(32), default="consolidation_job", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    embedding_record: Mapped[Optional["ProceduralMemoryEmbedding"]] = relationship(
        "ProceduralMemoryEmbedding", back_populates="memory", uselist=False, cascade="all, delete-orphan"
    )
    steps: Mapped[List["ProceduralMemoryStep"]] = relationship(
        "ProceduralMemoryStep", back_populates="memory", cascade="all, delete-orphan", order_by="ProceduralMemoryStep.step_number"
    )
    invocations: Mapped[List["ProceduralMemoryInvocation"]] = relationship(
        "ProceduralMemoryInvocation", back_populates="memory", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_proc_mem_user_type_active_used", "user_id", "procedure_type", "is_active", "last_used_at"),
        Index("ix_proc_mem_user_success", "user_id", "success_rate"),
    )


class ProceduralMemoryEmbedding(Base):
    __tablename__ = "procedural_memory_embeddings"

    memory_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("procedural_memories.id", ondelete="CASCADE"), primary_key=True
    )
    embedding: Mapped[list] = mapped_column(Vector(settings.EMBED_DIMENSION), nullable=False)
    embedded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    memory: Mapped["ProceduralMemory"] = relationship("ProceduralMemory", back_populates="embedding_record")


class ProceduralMemoryStep(Base):
    __tablename__ = "procedural_memory_steps"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    memory_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("procedural_memories.id", ondelete="CASCADE"), index=True, nullable=False
    )
    step_number: Mapped[int] = mapped_column(Integer, nullable=False)
    instruction: Mapped[str] = mapped_column(Text, nullable=False)
    expected_state: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    memory: Mapped["ProceduralMemory"] = relationship("ProceduralMemory", back_populates="steps")


class ProceduralMemoryInvocation(Base):
    __tablename__ = "procedural_memory_invocations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    memory_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("procedural_memories.id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    invoked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    context_snapshot: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    outcome: Mapped[str] = mapped_column(String(16), default="neutral", nullable=False)
    outcome_meta: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    memory: Mapped["ProceduralMemory"] = relationship("ProceduralMemory", back_populates="invocations")


class ArchivedProceduralMemory(Base):
    __tablename__ = "archived_procedural_memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    procedure_type: Mapped[str] = mapped_column(String(32), nullable=False)
    trigger: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    success_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    success_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    archived_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ProceduralTemplate(Base, TimestampMixin):
    """System-wide templates copied into a user's procedural_memories on first use."""
    __tablename__ = "procedural_templates"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    procedure_type: Mapped[str] = mapped_column(String(32), nullable=False)
    trigger: Mapped[str] = mapped_column(Text, nullable=False)
    trigger_struct: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    action_struct: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
