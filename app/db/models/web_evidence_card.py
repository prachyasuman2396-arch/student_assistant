import uuid
from datetime import datetime
from typing import Optional, Dict, Any, List
from sqlalchemy import String, ForeignKey, Float, Boolean, Text, DateTime, JSON, Index, func
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector
from app.db.base import Base
from app.core.config import settings


class WebEvidenceCard(Base):
    """
    Compressed, validated, and corroborated web evidence card stored per user.
    Raw HTML is never persisted in Postgres; only structured evidence cards + embeddings.
    """
    __tablename__ = "web_evidence_cards"

    card_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    conversation_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=True
    )
    message_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("messages.id", ondelete="SET NULL"), nullable=True
    )
    sub_query: Mapped[str] = mapped_column(Text, nullable=False)
    claim: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_quote: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    source_domain: Mapped[str] = mapped_column(String(255), nullable=False)
    source_publisher: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    source_credibility: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    content_type: Mapped[str] = mapped_column(String(32), default="article", nullable=False)
    published_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    confidence: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    corroborated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    corroborated_with: Mapped[Optional[List[str]]] = mapped_column(
        ARRAY(String(36)), default=list, nullable=True
    )
    card_embedding: Mapped[Optional[list]] = mapped_column(
        Vector(settings.EMBED_DIMENSION), nullable=True
    )
    extraction_meta: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON, default=dict, nullable=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_web_cards_user_domain_ret", "user_id", "source_domain", "retrieved_at"),
        Index("ix_web_cards_user_type_ret", "user_id", "content_type", "retrieved_at"),
    )
