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
    second = retriever.retrieve("  What is   leave? ", "employee")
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


def test_cache_is_shared_by_stable_collection_id_across_retriever_instances() -> None:
    class NamedCollection(FakeCollection):
        id = "shared-collection-id"

    cache = RetrievalCache()
    first_collection = NamedCollection()
    second_collection = NamedCollection()
    first_retriever = RAGRetriever(
        first_collection,
        FakeEmbeddingClient(),
        cache=cache,
    )
    second_retriever = RAGRetriever(
        second_collection,
        FakeEmbeddingClient(),
        cache=cache,
    )

    first_retriever.retrieve("What is leave?", "employee")
    second_retriever.retrieve("What is leave?", "employee")

    assert first_collection.query_count == 1
    assert second_collection.query_count == 0
    assert second_retriever.cache_status == "hit"
