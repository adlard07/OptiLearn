"""Chunk parsed pages into retrievable, citation-sized passages."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import Settings


class EmptyDocumentError(RuntimeError):
    """Raised when no text could be extracted from the source file."""


SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def get_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        add_start_index=True,
    )


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """Split pages into chunks, dropping whitespace-only pieces.

    ``chunk_index`` is assigned after splitting so it matches the upsert order
    and stays stable for a given file content.
    """
    chunks = get_splitter(settings).split_documents(documents)
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]

    if not chunks:
        raise EmptyDocumentError(
            "No extractable text was found. This is usually a scanned PDF; "
            "run OCR on it first or upload a text-based PDF."
        )

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks
