"""JWT Admin authentication and FastAPI route protection."""

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import logging
import os
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt

_BEARER = HTTPBearer(auto_error=False)
_LOGGER = logging.getLogger(__name__)
_DEFAULT_DEV_SECRET = "dev-insecure-change-me-in-production-32b"


def _jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", _DEFAULT_DEV_SECRET)
    if secret in (_DEFAULT_DEV_SECRET, "replace-with-32-byte-random-secret") or len(secret) < 32:
        if os.getenv("APP_ENV", "development").lower() == "production":
            raise RuntimeError("JWT_SECRET_KEY must be set to a strong >=32-byte secret in production.")
        _LOGGER.warning("Using weak/default JWT_SECRET_KEY; set a strong >=32-byte secret in .env before deployment.")
    return secret


def hash_password(password: str) -> str:
    """Hash admin password using bcrypt when available or salted SHA-256 fallback."""
    try:
        import bcrypt

        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    except Exception:
        salt = os.getenv("JWT_SECRET_KEY", "lankacivic")[:16]
        digest = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
        return f"sha256${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    if stored_hash.startswith("sha256$"):
        _, salt, expected = stored_hash.split("$", 2)
        actual = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
        return hmac.compare_digest(actual, expected)
    try:
        import bcrypt

        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except Exception:
        return False


def create_access_token(
    email: str, expires_minutes: Optional[int] = None, role: str = "admin"
) -> tuple[str, int]:
    # Admins get a short working-day session; citizens stay signed in for a week by default.
    if role == "admin":
        default_ttl = os.getenv("JWT_EXPIRE_MINUTES", "480")
    else:
        default_ttl = os.getenv("CITIZEN_JWT_EXPIRE_MINUTES", "10080")
    ttl = expires_minutes or int(default_ttl)
    now = datetime.now(timezone.utc)
    payload = {
        "sub": email,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
    }
    token = jwt.encode(payload, _jwt_secret(), algorithm="HS256")
    return token, ttl * 60


def require_admin(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER),
) -> str:
    """FastAPI dependency validating Bearer JWT for all /api/v1/admin/* endpoints."""
    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin authentication required",
        )
    try:
        payload = jwt.decode(creds.credentials, _jwt_secret(), algorithms=["HS256"])
        if payload.get("role") != "admin" or not payload.get("sub"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid role")
        return str(payload["sub"])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        ) from exc


def citizen_owner_id(citizen_id: str) -> str:
    """The chat_sessions.user_id under which a signed-in citizen's conversations are stored."""
    return f"user:{citizen_id}"


def optional_citizen(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER),
) -> Optional[str]:
    """Citizen id from a valid citizen Bearer JWT, or None for anonymous visitors.

    A token that is present but invalid/expired is rejected with 401 so the frontend can sign the
    user out, rather than silently treating them as anonymous and hiding their history.
    """
    if creds is None or not creds.credentials:
        return None
    try:
        payload = jwt.decode(creds.credentials, _jwt_secret(), algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session has expired. Please sign in again.",
        ) from exc
    if payload.get("role") != "citizen" or not payload.get("sub"):
        return None  # e.g. an admin token: not a citizen identity
    return str(payload["sub"])


def require_citizen(citizen_id: Optional[str] = Depends(optional_citizen)) -> str:
    if not citizen_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please sign in.")
    return citizen_id
