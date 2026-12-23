import json
import os
import socket
from collections.abc import Sequence
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from app.llm.client import LLMAPIError, LLMConfigurationError, LLMTimeoutError


class GeminiEmbeddingClient:
    """Creates Gemini text embeddings for HR documents and search queries."""

    def __init__(self, timeout: float = 30.0) -> None:
        self.api_key = os.getenv("LLM_API_KEY")
        self.model = os.getenv("RAG_EMBEDDING_MODEL", "gemini-embedding-2")
        self.timeout = timeout

    def embed_documents(
        self, texts: Sequence[str], titles: Sequence[str] | None = None
    ) -> list[list[float]]:
        if titles is not None and len(texts) != len(titles):
            raise ValueError("texts and titles must have the same number of items.")

        return [
            self._embed(f"title: {title} | text: {text}")
            for text, title in zip(texts, titles or ["none"] * len(texts))
        ]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(f"task: search result | query: {query}")

    def _embed(self, text: str) -> list[float]:
        if not self.api_key:
            raise LLMConfigurationError("LLM_API_KEY is not configured.")

        payload: dict[str, Any] = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
        }
        request = Request(
            url=(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{quote(self.model, safe='')}:embedContent"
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
                f"Gemini embedding API returned HTTP {error.code}."
            ) from error
        except (TimeoutError, socket.timeout) as error:
            raise LLMTimeoutError("Gemini embedding request timed out.") from error
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise LLMTimeoutError("Gemini embedding request timed out.") from error
            raise LLMAPIError("Could not connect to the Gemini embedding API.") from error

        try:
            result = json.loads(response_data)
            values = result["embedding"]["values"]
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as error:
            raise LLMAPIError("Gemini embedding API returned an invalid response.") from error

        if not isinstance(values, list) or not values:
            raise LLMAPIError("Gemini embedding API returned an empty embedding.")
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in values
        ):
            raise LLMAPIError("Gemini embedding API returned invalid embedding values.")
        return [float(value) for value in values]
