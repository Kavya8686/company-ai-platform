import base64
import hashlib
import json
import os
import secrets
import time
from urllib.parse import urlencode, urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from google.auth import exceptions as google_auth_exceptions
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import id_token

from app.auth.database import (
    AuthConfigurationError,
    User,
    consume_oauth_code,
    consume_oauth_state,
    get_user_by_google_email,
    get_user_by_id,
    get_user_by_username,
    save_oauth_code,
    save_oauth_state,
)
from app.auth.security import create_access_token, hash_password, verify_password


router = APIRouter(prefix="/auth")
_DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))
_GOOGLE_AUTHORIZATION_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_OAUTH_STATE_COOKIE = "company_ai_oauth_state"


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class OAuthExchangeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=256)


class UserResponse(BaseModel):
    id: str
    username: str
    role: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


def _login_response(user: User) -> LoginResponse:
    token, expires_in = create_access_token(user)
    return LoginResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserResponse(id=user.id, username=user.username, role=user.role),
    )


def _hash_one_time_value(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _google_oauth_enabled() -> bool:
    return os.getenv("GOOGLE_OAUTH_ENABLED", "false").strip().casefold() == "true"


def _google_configuration() -> tuple[str, str, str, str]:
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "").strip()
    portal_url = os.getenv("PORTAL_URL", "").strip()
    if not all((client_id, client_secret, redirect_uri, portal_url)):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Google login is enabled but GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, "
                "GOOGLE_REDIRECT_URI, and PORTAL_URL must be configured."
            ),
        )

    for candidate in (redirect_uri, portal_url):
        parsed = urlsplit(candidate)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Google login URLs must be absolute HTTP or HTTPS URLs.",
            )
        if (
            parsed.username
            or parsed.password
            or parsed.fragment
            or (candidate == portal_url and parsed.query)
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Google login URLs contain unsupported components.",
            )
    return client_id, client_secret, redirect_uri, portal_url.rstrip("/")


def _portal_redirect(portal_url: str, **query: str) -> str:
    parsed = urlsplit(portal_url)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", urlencode(query), ""))


def _portal_response(
    portal_url: str,
    redirect_uri: str,
    **query: str,
) -> RedirectResponse:
    response = RedirectResponse(_portal_redirect(portal_url, **query))
    response.delete_cookie(
        _OAUTH_STATE_COOKIE,
        httponly=True,
        secure=redirect_uri.startswith("https://"),
        samesite="lax",
        path="/auth/google",
    )
    return response


@router.get("/providers")
def get_auth_providers() -> dict[str, bool]:
    enabled = _google_oauth_enabled()
    if enabled:
        _google_configuration()
    return {"google_oauth_enabled": enabled}


@router.post("/login", response_model=LoginResponse)
def login(request: LoginRequest) -> LoginResponse:
    user = get_user_by_username(request.username)
    password_hash = user.password_hash if user is not None else _DUMMY_PASSWORD_HASH
    password_is_valid = verify_password(request.password, password_hash)
    if user is None or not password_is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return _login_response(user)
    except AuthConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error


@router.get("/google/login")
def google_login() -> RedirectResponse:
    if not _google_oauth_enabled():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Google login is disabled.",
        )
    client_id, _, redirect_uri, _ = _google_configuration()
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    nonce = secrets.token_urlsafe(32)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    save_oauth_state(
        _hash_one_time_value(state),
        verifier,
        nonce,
        int(time.time()) + 600,
    )
    authorization_url = (
        _GOOGLE_AUTHORIZATION_URL
        + "?"
        + urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": "openid email profile",
                "state": state,
                "nonce": nonce,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
    )
    response = RedirectResponse(authorization_url)
    response.set_cookie(
        _OAUTH_STATE_COOKIE,
        state,
        max_age=600,
        httponly=True,
        secure=redirect_uri.startswith("https://"),
        samesite="lax",
        path="/auth/google",
    )
    return response


@router.get("/google/callback")
def google_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    if not _google_oauth_enabled():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Google login is disabled.",
        )
    client_id, client_secret, redirect_uri, portal_url = _google_configuration()
    cookie_state = request.cookies.get(_OAUTH_STATE_COOKIE, "")
    if not state or not cookie_state or not secrets.compare_digest(state, cookie_state):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Google login state validation failed. Please try again.",
        )

    oauth_state = consume_oauth_state(_hash_one_time_value(state), int(time.time()))
    if oauth_state is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Google login state expired. Please try again.",
        )
    verifier, expected_nonce = oauth_state
    if error or not code:
        return _portal_response(
            portal_url,
            redirect_uri,
            oauth_error="cancelled",
        )

    try:
        token_response = httpx.post(
            _GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
                "code_verifier": verifier,
            },
            timeout=10.0,
        )
        token_response.raise_for_status()
        token_payload = token_response.json()
    except httpx.HTTPStatusError as exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google could not validate the login. Please try again.",
        ) from exception
    except httpx.RequestError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not reach Google to complete login.",
        ) from exception
    except json.JSONDecodeError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Google returned an invalid login response.",
        ) from exception

    if not isinstance(token_payload, dict):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Google returned an invalid login response.",
        )

    id_token_value = token_payload.get("id_token")
    if not isinstance(id_token_value, str):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google did not provide a verified identity.",
        )

    try:
        claims = id_token.verify_oauth2_token(
            id_token_value,
            GoogleAuthRequest(),
            audience=client_id,
        )
    except (ValueError, google_auth_exceptions.GoogleAuthError) as exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google identity verification failed.",
        ) from exception

    email = claims.get("email")
    if claims.get("email_verified") is not True or not isinstance(email, str):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google account does not have a verified email address.",
        )
    actual_nonce = claims.get("nonce")
    if not isinstance(actual_nonce, str) or not secrets.compare_digest(
        actual_nonce,
        expected_nonce,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google login nonce validation failed.",
        )

    user = get_user_by_google_email(email)
    if user is None:
        return _portal_response(
            portal_url,
            redirect_uri,
            oauth_error="account_not_linked",
        )

    exchange_code = secrets.token_urlsafe(32)
    save_oauth_code(
        _hash_one_time_value(exchange_code),
        user.id,
        int(time.time()) + 120,
    )
    return _portal_response(
        portal_url,
        redirect_uri,
        oauth_code=exchange_code,
    )


@router.post("/google/exchange", response_model=LoginResponse)
def exchange_google_code(request: OAuthExchangeRequest) -> LoginResponse:
    if not _google_oauth_enabled():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Google login is disabled.",
        )
    user_id = consume_oauth_code(
        _hash_one_time_value(request.code),
        int(time.time()),
    )
    user = get_user_by_id(user_id) if user_id is not None else None
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google login code is invalid or expired.",
        )
    try:
        return _login_response(user)
    except AuthConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
