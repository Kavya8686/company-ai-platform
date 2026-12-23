import os
from pathlib import Path
from typing import Any


COLLECTION_NAME = "company_hr_documents"


class RAGConfigurationError(Exception):
    """Raised when the local vector store cannot be configured."""


def get_collection(persist_directory: Path | None = None) -> Any:
    try:
        import chromadb
    except ImportError as error:
        raise RAGConfigurationError(
            "ChromaDB is not installed. Add chromadb to the project dependencies."
        ) from error

    path = persist_directory or Path(os.getenv("CHROMA_DB_DIR", "chroma_db"))
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
