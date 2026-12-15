import uuid
from datetime import datetime
from typing import List, Optional, TYPE_CHECKING
from sqlalchemy import String, Boolean, DateTime, Integer
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.conversation import Conversation
    from app.db.models.document import Document
    from app.db.models.study import StudyCard
    from app.db.models.profile import UserProfile
    from app.db.models.memory import LongTermMemory
    from app.db.models.episodic_memory import EpisodicMemory


class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    password_changed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    full_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)  # deprecated: use user_profiles
    academic_level: Mapped[str] = mapped_column(String(100), default="Student", nullable=False)  # deprecated: use user_profiles.academic_level_id
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    # Bumped to revoke every outstanding access/refresh token for this user.
    token_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)

    conversations: Mapped[List["Conversation"]] = relationship(
        "Conversation", back_populates="user", cascade="all, delete-orphan"
    )
    documents: Mapped[List["Document"]] = relationship(
        "Document", back_populates="user", cascade="all, delete-orphan"
    )
    study_cards: Mapped[List["StudyCard"]] = relationship(
        "StudyCard", back_populates="user", cascade="all, delete-orphan"
    )
    profile: Mapped[Optional["UserProfile"]] = relationship(
        "UserProfile", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    memories: Mapped[List["LongTermMemory"]] = relationship(
        "LongTermMemory", back_populates="user", cascade="all, delete-orphan"
    )
    episodic_memories: Mapped[List["EpisodicMemory"]] = relationship(
        "EpisodicMemory", back_populates="user", cascade="all, delete-orphan"
    )
