import json
import os
import socket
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


class LLMClient:
    """Small Gemini API client that uses environment-based configuration."""

    def __init__(self, timeout: float = 30.0) -> None:
        self.api_key = os.getenv("LLM_API_KEY")
        self.model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
        self.timeout = timeout

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        if not self.api_key:
            raise LLMConfigurationError("LLM_API_KEY is not configured.")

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
            answer = result["candidates"][0]["content"]["parts"][0]["text"]
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, IndexError, TypeError) as error:
            raise LLMAPIError("Gemini API returned an invalid response.") from error

        if not isinstance(answer, str) or not answer.strip():
            raise LLMAPIError("Gemini API returned an empty response.")
        return answer.strip()
