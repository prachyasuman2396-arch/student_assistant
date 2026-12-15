from typing import Optional
from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
from pydantic import BaseModel, EmailStr, field_validator, model_validator
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.session import get_db
from app.db.repositories.user_repo import UserRepository
from app.db.repositories.profile_repo import ProfileRepository
from app.core.security import (
    REFRESH_TOKEN_TYPE,
    create_access_token,
    create_refresh_token,
    decode_token,
    verify_password,
)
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
    expires_in: int = 0  # seconds until access_token expires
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


REFRESH_COOKIE_PATH = "/api/v1/auth"


def _cookie_secure() -> bool:
    if settings.REFRESH_COOKIE_SECURE is not None:
        return settings.REFRESH_COOKIE_SECURE
    return settings.ENVIRONMENT.strip().lower() not in {"development", "dev", "local", "test"}


def _issue_session(response: Response, user: User) -> TokenResponse:
    """Short-lived access token in the body; rotating refresh token in an httpOnly cookie."""
    version = int(user.token_version or 0)
    access = create_access_token({"sub": user.id, "ver": version})
    refresh, _jti, expires_at = create_refresh_token(user.id, version)
    response.set_cookie(
        key=settings.REFRESH_COOKIE_NAME,
        value=refresh,
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
        expires=expires_at,
        path=REFRESH_COOKIE_PATH,
        httponly=True,
        secure=_cookie_secure(),
        samesite=settings.REFRESH_COOKIE_SAMESITE,
    )
    return TokenResponse(
        access_token=access,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        academic_level=user.academic_level,
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        settings.REFRESH_COOKIE_NAME,
        path=REFRESH_COOKIE_PATH,
        httponly=True,
        secure=_cookie_secure(),
        samesite=settings.REFRESH_COOKIE_SAMESITE,
    )


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[_auth_ip_limit],
)
async def register(req: UserRegisterRequest, response: Response, session: AsyncSession = Depends(get_db)):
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
    return _issue_session(response, user)


@router.post("/login", response_model=TokenResponse, dependencies=[_auth_ip_limit])
async def login(
    req: UserLoginRequest,
    response: Response,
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

    return _issue_session(response, user)


@router.post("/refresh", response_model=TokenResponse, dependencies=[_auth_ip_limit])
async def refresh_session(
    response: Response,
    session: AsyncSession = Depends(get_db),
    store: CounterStore = Depends(get_counter_store),
    refresh_cookie: Optional[str] = Cookie(default=None, alias=settings.REFRESH_COOKIE_NAME),
):
    """Exchange the refresh cookie for a new access token and a new refresh cookie.

    Each refresh token works once. Presenting one again means it was copied, so every
    session for that user is revoked.
    """
    unauthorized = HTTPException(status_code=401, detail="Please sign in again.")
    payload = decode_token(refresh_cookie or "", REFRESH_TOKEN_TYPE)
    if not payload or not payload.get("jti"):
        _clear_refresh_cookie(response)
        raise unauthorized

    repo = UserRepository(session)
    user = await repo.get_by_id(payload["sub"])
    if not user or not user.is_active or int(payload.get("ver", 0)) != int(user.token_version or 0):
        _clear_refresh_cookie(response)
        raise unauthorized

    uses = await store.incr(f"refresh:used:{payload['jti']}", 1, settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400)
    if uses > 1:
        await repo.revoke_all_tokens(user)
        _clear_refresh_cookie(response)
        raise unauthorized

    return _issue_session(response, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    response: Response,
    store: CounterStore = Depends(get_counter_store),
    refresh_cookie: Optional[str] = Cookie(default=None, alias=settings.REFRESH_COOKIE_NAME),
):
    payload = decode_token(refresh_cookie or "", REFRESH_TOKEN_TYPE)
    if payload and payload.get("jti"):
        await store.incr(f"refresh:used:{payload['jti']}", 1, settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400)
    _clear_refresh_cookie(response)
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.post("/logout-all", status_code=status.HTTP_204_NO_CONTENT)
async def logout_everywhere(
    response: Response,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Revoke every access and refresh token for the current user."""
    await UserRepository(session).revoke_all_tokens(current_user)
    _clear_refresh_cookie(response)
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.get("/me", response_model=UserProfileResponse)
async def get_my_profile(current_user: User = Depends(get_current_user)):
    return UserProfileResponse(
        id=current_user.id,
        email=current_user.email,
        full_name=current_user.full_name,
        academic_level=current_user.academic_level,
        is_active=current_user.is_active,
    )
