from collections.abc import Mapping, Sequence

import pytest
from fastapi.testclient import TestClient

from app.api.chat import get_llm_client
from app.llm.client import LLMAPIError, LLMConfigurationError, LLMTimeoutError
from app.main import app


class FakeLLMClient:
    def __init__(self, answer: str = "Please contact HR for more information.") -> None:
        self.answer = answer
        self.messages: Sequence[Mapping[str, str]] | None = None
        self.error: Exception | None = None

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        self.messages = messages
        if self.error is not None:
            raise self.error
        return self.answer


@pytest.fixture(autouse=True)
def clear_dependency_overrides():
    yield
    app.dependency_overrides.clear()


def test_chat_returns_answer_and_uses_hr_prompt() -> None:
    fake_client = FakeLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: fake_client
    client = TestClient(app)

    response = client.post("/chat", json={"message": "Where can I find the handbook?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "Please contact HR for more information."}
    assert fake_client.messages is not None
    assert fake_client.messages[0]["role"] == "system"
    assert "I don't know" in fake_client.messages[0]["content"]
    assert fake_client.messages[1] == {
        "role": "user",
        "content": "Where can I find the handbook?",
    }


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (LLMConfigurationError("LLM_API_KEY is not configured."), 503, "LLM_API_KEY"),
        (LLMTimeoutError("Gemini API request timed out."), 504, "timed out"),
        (LLMAPIError("Gemini API returned HTTP 429."), 502, "HTTP 429"),
    ],
)
def test_chat_reports_llm_errors(
    error: Exception, status_code: int, detail: str
) -> None:
    fake_client = FakeLLMClient()
    fake_client.error = error
    app.dependency_overrides[get_llm_client] = lambda: fake_client
    client = TestClient(app)

    response = client.post("/chat", json={"message": "Hello"})

    assert response.status_code == status_code
    assert detail in response.json()["detail"]
