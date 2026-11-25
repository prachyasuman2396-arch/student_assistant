import uuid
from datetime import datetime
from typing import Optional, Dict, Any
from sqlalchemy import String, ForeignKey, DateTime, JSON, Index, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector
from app.db.base import Base
from app.core.config import settings


class EpisodicEvent(Base):
    """Raw episodic learning event stream; input to background consolidation jobs."""
    __tablename__ = "episodic_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    conversation_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    quiz_attempt_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    embedding_record: Mapped[Optional["EpisodicEventEmbedding"]] = relationship(
        "EpisodicEventEmbedding", back_populates="event", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_ep_events_user_occurred", "user_id", "occurred_at"),
        Index("ix_ep_events_user_type_occurred", "user_id", "event_type", "occurred_at"),
    )


class EpisodicEventEmbedding(Base):
    """Vector embedding for episodic event summaries."""
    __tablename__ = "episodic_event_embeddings"

    event_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("episodic_events.id", ondelete="CASCADE"), primary_key=True
    )
    embedding: Mapped[list] = mapped_column(Vector(settings.EMBED_DIMENSION), nullable=False)
    embedded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    event: Mapped["EpisodicEvent"] = relationship("EpisodicEvent", back_populates="embedding_record")
