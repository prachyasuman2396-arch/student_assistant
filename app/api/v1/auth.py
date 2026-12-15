from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, field_validator, model_validator
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.session import get_db
from app.db.repositories.user_repo import UserRepository
from app.db.repositories.profile_repo import ProfileRepository
from app.core.security import verify_password, create_access_token
from app.api.dependencies import get_current_user
from app.db.models.user import User
from app.core.config import settings
from app.core.rate_limit import (
    CounterStore,
    RateLimit,
    clear_login_failures,
    ensure_login_not_locked,
    get_counter_store,
    record_login_failure,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])

_auth_ip_limit = Depends(RateLimit("auth", per_ip="RATE_LIMIT_AUTH_PER_MINUTE_IP"))
_COMMON_PASSWORDS = frozenset({
    "password1234", "passwordpassword", "123456789012", "qwertyuiopas", "letmein12345",
    "iloveyou1234", "welcome12345", "dentist12345", "dentistry123", "student12345",
})
BCRYPT_MAX_BYTES = 72


def validate_password_policy(password: str, email: str = "") -> str:
    """Length 12..72 bytes, not trivially guessable, not derived from the email."""
    if len(password) < settings.PASSWORD_MIN_LENGTH:
        raise ValueError(f"Password must be at least {settings.PASSWORD_MIN_LENGTH} characters.")
    if len(password.encode("utf-8")) > BCRYPT_MAX_BYTES:
        raise ValueError(f"Password must be at most {BCRYPT_MAX_BYTES} bytes.")
    lowered = password.lower()
    if lowered in _COMMON_PASSWORDS or len(set(password)) < 5:
        raise ValueError("Password is too easy to guess. Use a longer passphrase.")
    local = email.split("@", 1)[0].lower()
    if len(local) >= 4 and local in lowered:
        raise ValueError("Password must not contain your email address.")
    return password


class UserRegisterRequest(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = None
    academic_level: str = "Student"

    @model_validator(mode="after")
    def _password_policy(self) -> "UserRegisterRequest":
        validate_password_policy(self.password, str(self.email))
        return self

    @field_validator("full_name", "academic_level")
    @classmethod
    def _bounded_text(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and len(v) > 120:
            raise ValueError("Must be at most 120 characters.")
        return v


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str

    @field_validator("password")
    @classmethod
    def _bounded_password(cls, v: str) -> str:
        if len(v) > 256:
            raise ValueError("Password is too long.")
        return v


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str
    full_name: Optional[str] = None
    academic_level: str


class UserProfileResponse(BaseModel):
    id: str
    email: str
    full_name: Optional[str] = None
    academic_level: str
    is_active: bool


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[_auth_ip_limit],
)
async def register(req: UserRegisterRequest, session: AsyncSession = Depends(get_db)):
    repo = UserRepository(session)
    existing = await repo.get_by_email(req.email)
    if existing:
        raise HTTPException(status_code=400, detail="An account with this email already exists.")

    user = await repo.create(
        email=req.email,
        password=req.password,
        full_name=req.full_name,
        academic_level=req.academic_level,
    )
    # Initialize connected 1:1 UserProfile row in PostgreSQL
    profile_repo = ProfileRepository(session)
    await profile_repo.create_or_update(
        user_id=user.id,
        preferred_name=req.full_name or req.email.split("@")[0],
        academic_discipline="Dentistry",
        current_level=req.academic_level,
        explanation_style="intuitive_first",
    )
    token = create_access_token(data={"sub": user.id, "email": user.email})
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        academic_level=user.academic_level,
    )


@router.post("/login", response_model=TokenResponse, dependencies=[_auth_ip_limit])
async def login(
    req: UserLoginRequest,
    session: AsyncSession = Depends(get_db),
    store: CounterStore = Depends(get_counter_store),
):
    # Per-account lockout on top of the per-IP limit: slows credential stuffing that
    # rotates IPs. The same message is used for unknown emails and wrong passwords.
    await ensure_login_not_locked(store, req.email)
    repo = UserRepository(session)
    user = await repo.get_by_email(req.email)
    if not user or not verify_password(req.password, user.hashed_password):
        await record_login_failure(store, req.email)
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    await clear_login_failures(store, req.email)

    token = create_access_token(data={"sub": user.id, "email": user.email})
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        academic_level=user.academic_level,
    )


@router.get("/me", response_model=UserProfileResponse)
async def get_my_profile(current_user: User = Depends(get_current_user)):
    return UserProfileResponse(
        id=current_user.id,
        email=current_user.email,
        full_name=current_user.full_name,
        academic_level=current_user.academic_level,
        is_active=current_user.is_active,
    )
