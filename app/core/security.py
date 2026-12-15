import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import settings

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

ACCESS_TOKEN_TYPE = "access"
REFRESH_TOKEN_TYPE = "refresh"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)


def _encode(claims: dict, lifetime: timedelta) -> Tuple[str, datetime]:
    now = datetime.now(timezone.utc)
    exp = now + lifetime
    token = jwt.encode(
        {**claims, "iat": now, "exp": exp},
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    return token, exp


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Short-lived bearer token. ``data`` needs ``sub``; ``ver`` is the user's token_version."""
    claims = {**data, "type": ACCESS_TOKEN_TYPE, "ver": int(data.get("ver", 0))}
    token, _ = _encode(claims, expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    return token


def create_refresh_token(user_id: str, token_version: int) -> Tuple[str, str, datetime]:
    """Single-use refresh token. Returns (token, jti, expires_at)."""
    jti = uuid.uuid4().hex
    claims = {"sub": user_id, "type": REFRESH_TOKEN_TYPE, "ver": int(token_version), "jti": jti}
    token, exp = _encode(claims, timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS))
    return token, jti, exp


def decode_token(token: str, expected_type: str) -> Optional[dict]:
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
    except JWTError:
        return None
    if payload.get("type") != expected_type or not payload.get("sub"):
        return None
    return payload


def decode_access_token(token: str) -> Optional[dict]:
    """Only access tokens are accepted as bearer credentials (refresh tokens are not)."""
    return decode_token(token, ACCESS_TOKEN_TYPE)
