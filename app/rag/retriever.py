from dataclasses import dataclass
from collections import OrderedDict
from hashlib import sha256
import re
import threading
import time
from typing import Any

from app.rag.embeddings import GeminiEmbeddingClient


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    text: str
    distance: float


class RetrievalCache:
    def __init__(self, max_entries: int = 512, ttl_seconds: float = 60.0) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[
            tuple[str, str, str, int, float],
            tuple[float, tuple[RetrievedChunk, ...]],
        ] = OrderedDict()
        self._lock = threading.Lock()

    def get(
        self,
        collection: Any,
        question: str,
        role: str,
        top_k: int,
        max_distance: float,
    ) -> list[RetrievedChunk] | None:
        key = self._key(collection, question, role, top_k, max_distance)
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, chunks = entry
            if expires_at <= now:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return list(chunks)

    def set(
        self,
        collection: Any,
        question: str,
        role: str,
        top_k: int,
        max_distance: float,
        chunks: list[RetrievedChunk],
    ) -> None:
        key = self._key(collection, question, role, top_k, max_distance)
        with self._lock:
            self._entries[key] = (
                time.monotonic() + self.ttl_seconds,
                tuple(chunks),
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    @staticmethod
    def _key(
        collection: Any,
        question: str,
        role: str,
        top_k: int,
        max_distance: float,
    ) -> tuple[str, str, str, int, float]:
        normalized_question = re.sub(r"\s+", " ", question.strip().casefold())
        question_hash = sha256(normalized_question.encode("utf-8")).hexdigest()
        collection_id = getattr(collection, "id", None) or getattr(collection, "name", None)
        if collection_id is None:
            collection_id = f"{type(collection).__qualname__}:{id(collection)}"
        return str(collection_id), question_hash, role.casefold(), top_k, max_distance


_RETRIEVAL_CACHE = RetrievalCache()


def clear_retrieval_cache() -> None:
    _RETRIEVAL_CACHE.clear()


class RAGRetriever:
    def __init__(
        self,
        collection: Any,
        embedding_client: GeminiEmbeddingClient,
        top_k: int = 4,
        max_distance: float = 0.7,
        cache: RetrievalCache | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if max_distance < 0:
            raise ValueError("max_distance cannot be negative.")
        self.collection = collection
        self.embedding_client = embedding_client
        self.top_k = top_k
        self.max_distance = max_distance
        self.cache = cache or _RETRIEVAL_CACHE
        self.cache_status = "miss"

    def retrieve(self, question: str, role: str) -> list[RetrievedChunk]:
        cached_chunks = self.cache.get(
            self.collection,
            question,
            role,
            self.top_k,
            self.max_distance,
        )
        if cached_chunks is not None:
            self.cache_status = "hit"
            return cached_chunks
        self.cache_status = "miss"

        collection_size = self.collection.count()
        if collection_size == 0:
            self.cache.set(
                self.collection,
                question,
                role,
                self.top_k,
                self.max_distance,
                [],
            )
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
        self.cache.set(
            self.collection,
            question,
            role,
            self.top_k,
            self.max_distance,
            retrieved,
        )
        return retrieved
