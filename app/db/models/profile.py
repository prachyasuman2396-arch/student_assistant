import uuid
from typing import Optional, List, Dict, Any, TYPE_CHECKING
from sqlalchemy import String, ForeignKey, JSON, UniqueConstraint, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.user import User


class AcademicLevel(Base):
    """Normalized lookup table for academic levels (BDS, DMD, DDS, BDS_POSTGRAD, etc.)."""
    __tablename__ = "academic_levels"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    code: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    label: Mapped[str] = mapped_column(String(120), nullable=False)


class Institution(Base):
    """Normalized lookup table for academic institutions."""
    __tablename__ = "institutions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    country: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)


class UserProfile(Base, TimestampMixin):
    """
    Persistent user profile (1:1 with users).
    Holds all identity/preference attributes that change independently of auth credentials.
    """
    __tablename__ = "user_profiles"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    full_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    preferred_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    academic_level_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("academic_levels.id", ondelete="SET NULL"), nullable=True
    )
    institution_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("institutions.id", ondelete="SET NULL"), nullable=True
    )
    timezone: Mapped[str] = mapped_column(String(64), default="UTC", nullable=False)
    preferred_language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    academic_institution: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    academic_discipline: Mapped[Optional[str]] = mapped_column(String(255), default="General Studies", nullable=True)
    current_level: Mapped[Optional[str]] = mapped_column(String(100), default="Undergraduate", nullable=True)
    explanation_style: Mapped[Optional[str]] = mapped_column(String(100), default="intuitive_first", nullable=True)
    learning_goals: Mapped[Optional[List[str]]] = mapped_column(JSON, default=list, nullable=True)
    preferences_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, default=dict, nullable=True)

    __table_args__ = (
        UniqueConstraint("user_id", name="uq_user_profiles_user_id"),
        Index("ix_user_profiles_user_id", "user_id", unique=True),
    )

    user: Mapped["User"] = relationship("User", back_populates="profile")
