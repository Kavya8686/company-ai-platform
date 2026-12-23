import httpx
from streamlit.testing.v1 import AppTest


class MockResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


def test_portal_login_sends_jwt_with_chat_request(monkeypatch) -> None:
    monkeypatch.setenv("COMPANY_AI_API_URL", "http://backend.test")
    requests: list[tuple[str, dict[str, object], dict[str, str] | None]] = []

    def fake_get(url: str, **kwargs: object) -> MockResponse:
        return MockResponse({"google_oauth_enabled": False})

    def fake_post(
        url: str,
        *,
        json: dict[str, object],
        headers: dict[str, str] | None = None,
        **kwargs: object,
    ) -> MockResponse:
        requests.append((url, json, headers))
        if url.endswith("/auth/login"):
            return MockResponse(
                {
                    "access_token": "signed-demo-token",
                    "user": {
                        "id": "demo-employee",
                        "username": "employee",
                        "role": "employee",
                    },
                }
            )
        return MockResponse({"answer": "Fifteen days.", "sources": ["leave_policy.md"]})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)
    app = AppTest.from_file("portal/pages/ai_assistant.py").run()
    assert not app.exception

    app.sidebar.text_input[0].set_value("employee")
    app.sidebar.text_input[1].set_value("demo-password")
    app.button[0].click().run()
    assert not app.exception

    app.chat_input[0].set_value("How much leave do I get?").run()
    assert not app.exception
    assert any("Fifteen days." in element.value for element in app.markdown)
    assert any("leave_policy.md" in element.value for element in app.caption)
    assert requests[0][0].endswith("/auth/login")
    assert requests[1][0].endswith("/chat")
    assert requests[1][2] == {"Authorization": "Bearer signed-demo-token"}
