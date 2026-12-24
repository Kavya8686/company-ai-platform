from app.rag.retriever import (
    RAGRetriever,
    RetrievedChunk,
    RetrievalCache,
)


class FakeCollection:
    def __init__(self) -> None:
        self.query_count = 0

    def count(self) -> int:
        return 1

    def query(self, **kwargs):
        self.query_count += 1
        return {
            "documents": [["Public leave policy."]],
            "metadatas": [[{"source": "leave_policy.md"}]],
            "distances": [[0.2]],
        }


class FakeEmbeddingClient:
    def embed_query(self, query: str) -> list[float]:
        return [0.1]


def test_retrieval_cache_hits_normalized_query_but_is_role_scoped() -> None:
    collection = FakeCollection()
    retriever = RAGRetriever(collection, FakeEmbeddingClient(), cache=RetrievalCache())

    first = retriever.retrieve("What is leave?", "employee")
    assert retriever.cache_status == "miss"
    second = retriever.retrieve("  WHAT is   LEAVE? ", "employee")
    assert retriever.cache_status == "hit"
    assert second == first

    retriever.retrieve("What is leave?", "hr")
    assert retriever.cache_status == "miss"
    assert collection.query_count == 2
    assert first == [
        RetrievedChunk(
            source="leave_policy.md",
            text="Public leave policy.",
            distance=0.2,
        )
    ]
