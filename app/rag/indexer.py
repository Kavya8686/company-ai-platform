from pathlib import Path
from typing import Any

from app.rag.chunking import chunk_document
from app.rag.documents import load_documents
from app.rag.embeddings import GeminiEmbeddingClient
from app.rag.store import get_collection


def rebuild_index(
    documents_directory: Path,
    persist_directory: Path | None = None,
    embedding_client: GeminiEmbeddingClient | None = None,
    collection: Any | None = None,
) -> int:
    documents = load_documents(documents_directory)
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document)
    ]
    if not chunks:
        raise ValueError("No non-empty HR document chunks were created.")

    vector_collection = collection or get_collection(persist_directory)
    embedder = embedding_client or GeminiEmbeddingClient()
    embeddings = embedder.embed_documents(
        [chunk.text for chunk in chunks],
        [chunk.metadata["title"] for chunk in chunks],
    )

    existing_ids = vector_collection.get().get("ids", [])
    if existing_ids:
        vector_collection.delete(ids=existing_ids)

    vector_collection.add(
        ids=[
            f"{chunk.metadata['source']}:{chunk.metadata['chunk_index']}"
            for chunk in chunks
        ],
        documents=[chunk.text for chunk in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "source": chunk.metadata["source"],
                "title": chunk.metadata["title"],
                "allowed_roles": list(chunk.metadata["allowed_roles"]),
                "chunk_index": chunk.metadata["chunk_index"],
            }
            for chunk in chunks
        ],
    )
    return len(chunks)
