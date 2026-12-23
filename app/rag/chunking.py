from dataclasses import dataclass
from typing import Any

from app.rag.documents import HRDocument


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    metadata: dict[str, Any]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1.")

    content = text.strip()
    if not content:
        return []

    step = chunk_size - overlap
    chunks = [
        content[start : start + chunk_size].strip()
        for start in range(0, len(content), step)
    ]
    return [chunk for chunk in chunks if chunk]


def chunk_document(
    document: HRDocument, chunk_size: int = 500, overlap: int = 50
) -> list[DocumentChunk]:
    return [
        DocumentChunk(
            text=text,
            metadata={
                "source": document.source,
                "title": document.title,
                "allowed_roles": document.allowed_roles,
                "chunk_index": index,
            },
        )
        for index, text in enumerate(chunk_text(document.content, chunk_size, overlap))
    ]
