import sqlite3
import time
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from fastapi.testclient import TestClient

from app.api.chat import get_llm_client, get_rag_retriever
from app.auth.database import get_database_path
from app.llm.client import LLMToolTurn
from app.main import app
from app.rag.retriever import RetrievedChunk


@pytest.fixture
def auth_client(tmp_path, monkeypatch):
    database_path = tmp_path / "users.sqlite3"
    monkeypatch.setenv("AUTH_DATABASE_PATH", str(database_path))
    monkeypatch.setenv("DEMO_USERS_PASSWORD", "Demo-Password-123!")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-with-at-least-32-characters")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_MINUTES", "30")
    monkeypatch.setenv("GOOGLE_OAUTH_ENABLED", "false")
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_demo_users_receive_signed_tokens_with_their_roles(auth_client) -> None:
    for username, expected_role in (
        ("employee", "employee"),
        ("manager", "manager"),
        ("hr", "hr"),
    ):
        response = auth_client.post(
            "/auth/login",
            json={"username": username, "password": "Demo-Password-123!"},
        )

        assert response.status_code == 200
        payload = response.json()
        claims = jwt.decode(
            payload["access_token"],
            "test-secret-key-with-at-least-32-characters",
            algorithms=["HS256"],
            issuer="company-ai-platform",
        )
        assert payload["user"]["role"] == expected_role
        assert claims["sub"] == payload["user"]["id"]
        assert claims["role"] == expected_role


def test_login_rejects_unknown_user_and_wrong_password(auth_client) -> None:
    for username, password in (
        ("missing", "Demo-Password-123!"),
        ("employee", "incorrect-password"),
    ):
        response = auth_client.post(
            "/auth/login",
            json={"username": username, "password": password},
        )
        assert response.status_code == 401
        assert response.json()["detail"] == "Incorrect username or password."


def test_chat_rejects_missing_and_expired_tokens(auth_client) -> None:
    missing_token = auth_client.post("/chat", json={"message": "Hello"})
    assert missing_token.status_code == 401

    expired_token = jwt.encode(
        {
            "sub": "demo-employee",
            "role": "employee",
            "iat": int(time.time()) - 120,
            "exp": int(time.time()) - 60,
            "iss": "company-ai-platform",
        },
        "test-secret-key-with-at-least-32-characters",
        algorithm="HS256",
    )
    expired_response = auth_client.post(
        "/chat",
        json={"message": "Hello"},
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert expired_response.status_code == 401


def test_authenticated_chat_passes_database_role_to_retriever(auth_client) -> None:
    class Retriever:
        role: str | None = None

        def retrieve(self, question: str, role: str):
            self.role = role
            return [
                RetrievedChunk(
                    source="leave_policy.md",
                    text="General leave policy.",
                    distance=0.2,
                )
            ]

    class LLMClient:
        def generate_tool_turn(
            self,
            contents,
            system_instruction,
            declarations,
            required_tool_names=None,
        ):
            return LLMToolTurn(
                text="General leave policy.",
                model_content={"role": "model", "parts": [{"text": "General leave policy."}]},
                function_calls=[],
            )

    retriever = Retriever()
    app.dependency_overrides[get_rag_retriever] = lambda: retriever
    app.dependency_overrides[get_llm_client] = LLMClient

    login_response = auth_client.post(
        "/auth/login",
        json={"username": "manager", "password": "Demo-Password-123!"},
    )
    token = login_response.json()["access_token"]
    chat_response = auth_client.post(
        "/chat",
        json={"message": "Where can I find the handbook?"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert chat_response.status_code == 200
    assert retriever.role == "manager"


def test_google_oauth_is_disabled_by_default(auth_client) -> None:
    assert auth_client.get("/auth/providers").json() == {"google_oauth_enabled": False}
    assert auth_client.get("/auth/google/login").status_code == 404


def test_google_oauth_requires_a_linked_verified_account(auth_client, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_OAUTH_ENABLED", "true")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv(
        "GOOGLE_REDIRECT_URI",
        "http://testserver/auth/google/callback",
    )
    monkeypatch.setenv("PORTAL_URL", "http://localhost:8501")

    class TokenResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"id_token": "mock-google-id-token"}

    monkeypatch.setattr("app.auth.routes.httpx.post", lambda *args, **kwargs: TokenResponse())
    expected_nonce: list[str] = []

    def verify_google_token(*args, **kwargs):
        return {
            "email": "hr@example.test",
            "email_verified": True,
            "nonce": expected_nonce[0],
        }

    monkeypatch.setattr(
        "app.auth.routes.id_token.verify_oauth2_token",
        verify_google_token,
    )

    with sqlite3.connect(get_database_path()) as connection:
        connection.execute(
            "UPDATE users SET google_email = ? WHERE username = ?",
            ("hr@example.test", "hr"),
        )

    login_redirect = auth_client.get(
        "/auth/google/login",
        follow_redirects=False,
    )
    assert login_redirect.status_code == 307
    authorization_query = parse_qs(urlparse(login_redirect.headers["location"]).query)
    state = authorization_query["state"][0]
    expected_nonce.append(authorization_query["nonce"][0])
    assert authorization_query["code_challenge_method"] == ["S256"]

    callback = auth_client.get(
        "/auth/google/callback",
        params={"code": "mock-authorization-code", "state": state},
        follow_redirects=False,
    )
    assert callback.status_code == 307
    exchange_code = parse_qs(urlparse(callback.headers["location"]).query)["oauth_code"][0]

    exchanged = auth_client.post(
        "/auth/google/exchange",
        json={"code": exchange_code},
    )
    assert exchanged.status_code == 200
    assert exchanged.json()["user"]["role"] == "hr"

    replayed = auth_client.post(
        "/auth/google/exchange",
        json={"code": exchange_code},
    )
    assert replayed.status_code == 401
