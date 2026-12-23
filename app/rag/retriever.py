from dataclasses import dataclass
from typing import Any

from app.rag.embeddings import GeminiEmbeddingClient


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    text: str
    distance: float


class RAGRetriever:
    def __init__(
        self,
        collection: Any,
        embedding_client: GeminiEmbeddingClient,
        top_k: int = 4,
        max_distance: float = 0.7,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if max_distance < 0:
            raise ValueError("max_distance cannot be negative.")
        self.collection = collection
        self.embedding_client = embedding_client
        self.top_k = top_k
        self.max_distance = max_distance

    def retrieve(self, question: str, role: str) -> list[RetrievedChunk]:
        collection_size = self.collection.count()
        if collection_size == 0:
            return []

        results = self.collection.query(
            query_embeddings=[self.embedding_client.embed_query(question)],
            n_results=min(self.top_k, collection_size),
            where={"allowed_roles": {"$contains": role.casefold()}},
            include=["documents", "metadatas", "distances"],
        )
        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]
        retrieved: list[RetrievedChunk] = []

        for text, metadata, distance in zip(documents[0], metadatas[0], distances[0]):
            if not isinstance(text, str) or not isinstance(metadata, dict):
                continue
            if not isinstance(distance, (int, float)) or distance > self.max_distance:
                continue
            source = metadata.get("source")
            if isinstance(source, str):
                retrieved.append(
                    RetrievedChunk(source=source, text=text, distance=float(distance))
                )
        return retrieved
