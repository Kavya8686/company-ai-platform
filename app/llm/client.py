import json
import os
import socket
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


class LLMConfigurationError(Exception):
    """Raised when the LLM client is not configured."""


class LLMTimeoutError(Exception):
    """Raised when the LLM provider does not respond in time."""


class LLMAPIError(Exception):
    """Raised when the LLM provider returns an unusable response."""


@dataclass(frozen=True)
class LLMFunctionCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMToolTurn:
    text: str
    model_content: dict[str, Any]
    function_calls: list[LLMFunctionCall]
    input_tokens: int | None = None
    output_tokens: int | None = None
    model: str = ""


class LLMClient:
    """Small Gemini API client that uses environment-based configuration."""

    def __init__(self, timeout: float = 30.0) -> None:
        self.api_key = os.getenv("LLM_API_KEY")
        self.model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
        self.timeout = timeout

    def _generate_content(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise LLMConfigurationError("LLM_API_KEY is not configured.")

        request = Request(
            url=(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{quote(self.model, safe='')}:generateContent"
            ),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                response_data = response.read()
        except HTTPError as error:
            raise LLMAPIError(
                f"Gemini API returned HTTP {error.code}."
            ) from error
        except (TimeoutError, socket.timeout) as error:
            raise LLMTimeoutError("Gemini API request timed out.") from error
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise LLMTimeoutError("Gemini API request timed out.") from error
            raise LLMAPIError("Could not connect to the Gemini API.") from error

        try:
            result = json.loads(response_data)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise LLMAPIError("Gemini API returned an invalid response.") from error
        if not isinstance(result, dict):
            raise LLMAPIError("Gemini API returned an invalid response.")
        return result

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        contents: list[dict[str, Any]] = []
        system_parts: list[dict[str, str]] = []
        for message in messages:
            role = message["role"]
            part = {"text": message["content"]}
            if role == "system":
                system_parts.append(part)
            elif role == "user":
                contents.append({"role": "user", "parts": [part]})
            elif role in ("assistant", "model"):
                contents.append({"role": "model", "parts": [part]})
            else:
                raise ValueError(f"Unsupported message role: {role}")

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        result = self._generate_content(payload)

        try:
            answer = result["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMAPIError("Gemini API returned an invalid response.") from error

        if not isinstance(answer, str) or not answer.strip():
            raise LLMAPIError("Gemini API returned an empty response.")
        return answer.strip()

    def generate_tool_turn(
        self,
        contents: Sequence[Mapping[str, Any]],
        system_instruction: str,
        function_declarations: Sequence[Mapping[str, Any]] | None = None,
        required_tool_names: Sequence[str] | None = None,
    ) -> LLMToolTurn:
        payload: dict[str, Any] = {
            "contents": list(contents),
            "systemInstruction": {"parts": [{"text": system_instruction}]},
        }
        if function_declarations:
            payload["tools"] = [
                {"functionDeclarations": list(function_declarations)}
            ]
        if required_tool_names:
            payload["toolConfig"] = {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": list(required_tool_names),
                }
            }

        result = self._generate_content(payload)
        try:
            model_content = result["candidates"][0]["content"]
            parts = model_content["parts"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMAPIError("Gemini API returned an invalid response.") from error
        if not isinstance(model_content, dict) or not isinstance(parts, list):
            raise LLMAPIError("Gemini API returned an invalid response.")

        text_parts: list[str] = []
        function_calls: list[LLMFunctionCall] = []
        for part in parts:
            if not isinstance(part, dict):
                raise LLMAPIError("Gemini API returned an invalid response.")
            text = part.get("text")
            if isinstance(text, str):
                text_parts.append(text)
            raw_call = part.get("functionCall")
            if raw_call is None:
                continue
            if not isinstance(raw_call, dict):
                raise LLMAPIError("Gemini API returned an invalid function call.")
            name = raw_call.get("name")
            arguments = raw_call.get("args", {})
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise LLMAPIError("Gemini API returned an invalid function call.")
            function_calls.append(LLMFunctionCall(name, arguments))

        text = "\n".join(part.strip() for part in text_parts if part.strip())
        if not text and not function_calls:
            raise LLMAPIError("Gemini API returned an empty response.")
        usage = result.get("usageMetadata")
        input_tokens = usage.get("promptTokenCount") if isinstance(usage, dict) else None
        output_tokens = (
            usage.get("candidatesTokenCount") if isinstance(usage, dict) else None
        )
        if (
            isinstance(input_tokens, bool)
            or not isinstance(input_tokens, int)
            or input_tokens < 0
        ):
            input_tokens = None
        if (
            isinstance(output_tokens, bool)
            or not isinstance(output_tokens, int)
            or output_tokens < 0
        ):
            output_tokens = None
        return LLMToolTurn(
            text=text,
            model_content=model_content,
            function_calls=function_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self.model,
        )
