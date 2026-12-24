import json
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from app.llm.client import (
    LLMAPIError,
    LLMClient,
    LLMConfigurationError,
    LLMFunctionCall,
    LLMTimeoutError,
)


class FakeResponse:
    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(
            {"candidates": [{"content": {"parts": [{"text": "Hello."}]}}]}
        ).encode("utf-8")


def test_generate_sends_gemini_request_with_key_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    captured: dict[str, object] = {}

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("app.llm.client.urlopen", fake_urlopen)
    client = LLMClient(timeout=2.0)

    answer = client.generate(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ]
    )

    request = captured["request"]
    assert isinstance(request, Request)
    assert answer == "Hello."
    assert request.full_url.endswith("/models/test-model:generateContent")
    assert request.get_header("X-goog-api-key") == "test-key"
    assert "test-key" not in request.full_url
    assert captured["timeout"] == 2.0
    payload = json.loads(request.data)
    assert payload["systemInstruction"]["parts"] == [{"text": "Be concise."}]
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]


def test_generate_tool_turn_sends_function_declarations_and_parses_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    captured: dict[str, object] = {}

    class ToolCallResponse(FakeResponse):
        def read(self) -> bytes:
            return json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "get_leave_balance",
                                            "args": {"employee_id": "EMP-1001"},
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(request: Request, timeout: float) -> ToolCallResponse:
        captured["request"] = request
        return ToolCallResponse()

    monkeypatch.setattr("app.llm.client.urlopen", fake_urlopen)
    declarations = [
        {
            "name": "get_leave_balance",
            "description": "Get a leave balance.",
            "parameters": {"type": "object", "properties": {}},
        }
    ]

    turn = LLMClient().generate_tool_turn(
        [{"role": "user", "parts": [{"text": "Check my leave balance."}]}],
        "Use tools when needed.",
        declarations,
        ["get_leave_balance"],
    )

    request = captured["request"]
    assert isinstance(request, Request)
    assert turn.text == ""
    assert turn.function_calls == [
        LLMFunctionCall("get_leave_balance", {"employee_id": "EMP-1001"})
    ]
    payload = json.loads(request.data)
    assert payload["tools"] == [{"functionDeclarations": declarations}]
    assert payload["toolConfig"] == {
        "functionCallingConfig": {
            "mode": "ANY",
            "allowedFunctionNames": ["get_leave_balance"],
        }
    }
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "Check my leave balance."}]}
    ]


def test_generate_tool_turn_records_token_usage_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "usage-test-model")

    class UsageResponse(FakeResponse):
        def read(self) -> bytes:
            return json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "Answer."}],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 17,
                        "candidatesTokenCount": 6,
                    },
                }
            ).encode("utf-8")

    monkeypatch.setattr(
        "app.llm.client.urlopen",
        lambda request, timeout: UsageResponse(),
    )

    turn = LLMClient().generate_tool_turn(
        [{"role": "user", "parts": [{"text": "Question"}]}],
        "Answer based on context.",
    )

    assert turn.input_tokens == 17
    assert turn.output_tokens == 6
    assert turn.model == "usage-test-model"


def test_generate_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(LLMConfigurationError, match="LLM_API_KEY"):
        LLMClient().generate([{"role": "user", "content": "Hello"}])


def test_client_defaults_to_current_flash_lite_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)

    assert LLMClient().model == "gemini-3.5-flash-lite"


def test_generate_reports_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def timeout(*args: object, **kwargs: object) -> None:
        raise TimeoutError

    monkeypatch.setattr("app.llm.client.urlopen", timeout)

    with pytest.raises(LLMTimeoutError, match="timed out"):
        LLMClient().generate([{"role": "user", "content": "Hello"}])


def test_generate_reports_provider_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def provider_error(*args: object, **kwargs: object) -> None:
        raise HTTPError("https://example.test", 429, "Too Many Requests", {}, None)

    monkeypatch.setattr("app.llm.client.urlopen", provider_error)

    with pytest.raises(LLMAPIError, match="HTTP 429"):
        LLMClient().generate([{"role": "user", "content": "Hello"}])
