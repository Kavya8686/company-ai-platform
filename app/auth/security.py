import os
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from app.auth.database import AuthConfigurationError, User


_password_hasher = PasswordHasher()
JWT_ISSUER = "company-ai-platform"


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _password_hasher.verify(password_hash, password)
    except (InvalidHashError, VerificationError):
        return False


def get_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if len(secret) < 32:
        raise AuthConfigurationError(
            "JWT_SECRET_KEY must be configured with at least 32 characters."
        )
    return secret


def get_token_lifetime() -> timedelta:
    configured_minutes = os.getenv("JWT_ACCESS_TOKEN_MINUTES", "30")
    try:
        minutes = int(configured_minutes)
    except ValueError as error:
        raise AuthConfigurationError(
            "JWT_ACCESS_TOKEN_MINUTES must be a positive integer."
        ) from error
    if minutes <= 0:
        raise AuthConfigurationError("JWT_ACCESS_TOKEN_MINUTES must be a positive integer.")
    return timedelta(minutes=minutes)


def create_access_token(user: User) -> tuple[str, int]:
    lifetime = get_token_lifetime()
    now = datetime.now(timezone.utc)
    expires_at = now + lifetime
    payload = {
        "sub": user.id,
        "role": user.role,
        "iat": now,
        "exp": expires_at,
        "iss": JWT_ISSUER,
    }
    token = jwt.encode(payload, get_jwt_secret(), algorithm="HS256")
    return token, int(lifetime.total_seconds())


def decode_access_token(token: str) -> dict[str, object]:
    return jwt.decode(
        token,
        get_jwt_secret(),
        algorithms=["HS256"],
        issuer=JWT_ISSUER,
        options={"require": ["exp", "iat", "iss", "role", "sub"]},
    )
