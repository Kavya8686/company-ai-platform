from pathlib import Path
from typing import Any

import pytest

from app.rag.chunking import chunk_text
from app.rag.documents import load_documents
from app.rag.embeddings import GeminiEmbeddingClient
from app.rag.indexer import rebuild_index
from app.rag.retriever import RAGRetriever


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.query: str | None = None
        self.documents: list[str] = []
        self.titles: list[str] = []

    def embed_documents(
        self, texts: list[str], titles: list[str]
    ) -> list[list[float]]:
        self.documents = texts
        self.titles = titles
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.query = query
        return [1.0, 0.0]


class FakeCollection:
    def __init__(self) -> None:
        self.ids = ["old-chunk"]
        self.deleted: list[str] = []
        self.added: dict[str, Any] | None = None
        self.query_options: dict[str, Any] | None = None

    def get(self) -> dict[str, list[str]]:
        return {"ids": self.ids}

    def delete(self, ids: list[str]) -> None:
        self.deleted = ids
        self.ids = []

    def add(self, **kwargs: Any) -> None:
        self.added = kwargs
        self.ids = kwargs["ids"]

    def count(self) -> int:
        return 3

    def query(self, **kwargs: Any) -> dict[str, list[list[Any]]]:
        self.query_options = kwargs
        return {
            "documents": [["leave text", "irrelevant text", "holiday text"]],
            "metadatas": [
                [
                    {"source": "leave_policy.md"},
                    {"source": "other.md"},
                    {"source": "holiday_list.md"},
                ]
            ],
            "distances": [[0.2, 0.71, 0.4]],
        }


def test_chunk_text_uses_requested_size_and_overlap() -> None:
    text = "a" * 1100

    chunks = chunk_text(text)

    assert [len(chunk) for chunk in chunks] == [500, 500, 200]
    assert chunks[0][-50:] == chunks[1][:50]
    assert chunks[1][-50:] == chunks[2][:50]


def test_chunk_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("text", chunk_size=10, overlap=10)


def test_loads_fake_documents_and_hr_only_salary_bands() -> None:
    docs_directory = Path(__file__).resolve().parents[1] / "data" / "docs"

    documents = load_documents(docs_directory)
    salary_document = next(doc for doc in documents if doc.source == "salary_bands.md")

    assert len(documents) == 7
    assert salary_document.allowed_roles == ("hr",)
    assert "invented" in salary_document.content


def test_general_document_metadata_includes_manager_but_not_salary_bands() -> None:
    docs_directory = Path(__file__).resolve().parents[1] / "data" / "docs"
    documents = load_documents(docs_directory)

    for document in documents:
        if document.source == "salary_bands.md":
            assert document.allowed_roles == ("hr",)
        else:
            assert document.allowed_roles == ("employee", "manager", "hr")


def test_rebuild_index_replaces_existing_data_and_saves_role_metadata(
    tmp_path: Path,
) -> None:
    docs_directory = tmp_path / "docs"
    docs_directory.mkdir()
    (docs_directory / "leave.md").write_text(
        "---\ntitle: Leave\nallowed_roles: employee, hr\n---\nLeave details.",
        encoding="utf-8",
    )
    collection = FakeCollection()
    embedder = FakeEmbeddingClient()

    count = rebuild_index(
        documents_directory=docs_directory,
        embedding_client=embedder,
        collection=collection,
    )

    assert count == 1
    assert collection.deleted == ["old-chunk"]
    assert collection.added is not None
    assert collection.added["metadatas"][0]["source"] == "leave.md"
    assert collection.added["metadatas"][0]["allowed_roles"] == ["employee", "hr"]
    assert embedder.titles == ["Leave"]


def test_retriever_filters_by_role_and_distance() -> None:
    collection = FakeCollection()
    embedder = FakeEmbeddingClient()
    retriever = RAGRetriever(collection, embedder, max_distance=0.7)

    chunks = retriever.retrieve("How much leave do I get?", role="EMPLOYEE")

    assert [chunk.source for chunk in chunks] == ["leave_policy.md", "holiday_list.md"]
    assert embedder.query == "How much leave do I get?"
    assert collection.query_options is not None
    assert collection.query_options["where"] == {
        "allowed_roles": {"$contains": "employee"}
    }


def test_retriever_returns_no_chunks_for_empty_collection() -> None:
    class EmptyCollection(FakeCollection):
        def count(self) -> int:
            return 0

    embedder = FakeEmbeddingClient()
    retriever = RAGRetriever(EmptyCollection(), embedder)

    assert retriever.retrieve("Any HR information?", role="employee") == []
    assert embedder.query is None


def test_employee_and_manager_cannot_retrieve_hr_only_documents() -> None:
    class RoleAwareCollection(FakeCollection):
        def query(self, **kwargs: Any) -> dict[str, list[list[Any]]]:
            role = kwargs["where"]["allowed_roles"]["$contains"]
            documents = [
                ("General HR policy.", {"source": "leave_policy.md", "allowed_roles": ["employee", "manager", "hr"]}),
                ("Confidential salary bands.", {"source": "salary_bands.md", "allowed_roles": ["hr"]}),
            ]
            allowed = [
                (text, metadata)
                for text, metadata in documents
                if role in metadata["allowed_roles"]
            ]
            return {
                "documents": [[text for text, _ in allowed]],
                "metadatas": [[metadata for _, metadata in allowed]],
                "distances": [[0.2 for _ in allowed]],
            }

    for role in ("employee", "manager"):
        retriever = RAGRetriever(RoleAwareCollection(), FakeEmbeddingClient())
        chunks = retriever.retrieve("Tell me about salary bands.", role=role)
        assert [chunk.source for chunk in chunks] == ["leave_policy.md"]

    hr_retriever = RAGRetriever(RoleAwareCollection(), FakeEmbeddingClient())
    hr_chunks = hr_retriever.retrieve("Tell me about salary bands.", role="hr")
    assert {chunk.source for chunk in hr_chunks} == {
        "leave_policy.md",
        "salary_bands.md",
    }


def test_gemini_embedding_uses_api_key_and_query_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"embedding":{"values":[0.25, 0.75]}}'

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("app.rag.embeddings.urlopen", fake_urlopen)
    embedding = GeminiEmbeddingClient().embed_query("How much leave do I get?")

    request = captured["request"]
    assert embedding == [0.25, 0.75]
    assert request.get_header("X-goog-api-key") == "test-key"
    assert request.full_url.endswith("/models/gemini-embedding-2:embedContent")
    assert b"task: search result | query: How much leave do I get?" in request.data
    assert captured["timeout"] == 30.0
