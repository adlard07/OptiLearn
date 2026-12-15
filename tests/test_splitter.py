"""Chunking behaviour that matters for retrieval quality."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from optilearn.config import Settings
from optilearn.ingest.splitter import EmptyDocumentError, split_documents


def _page(text: str) -> Document:
    return Document(
        page_content=text,
        metadata={"doc_id": "doc-1", "source": "lecture.pdf", "page": 7},
    )


def test_long_page_is_split_into_bounded_chunks(settings: Settings) -> None:
    text = " ".join(f"Sentence {index} explains a concept in detail." for index in range(200))

    chunks = split_documents([_page(text)], settings)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= settings.chunk_size for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["source"] == "lecture.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 7 for chunk in chunks)


def test_short_page_stays_whole(settings: Settings) -> None:
    chunks = split_documents([_page("Short note about vectors.")], settings)

    assert len(chunks) == 1
    assert chunks[0].page_content == "Short note about vectors."


def test_whitespace_only_page_raises(settings: Settings) -> None:
    with pytest.raises(EmptyDocumentError):
        split_documents([_page("   \n\n\t  ")], settings)


def test_custom_chunk_size_is_respected() -> None:
    settings = Settings(_env_file=None, chunk_size=120, chunk_overlap=20)
    text = " ".join(f"Token {index} appears here." for index in range(80))

    chunks = split_documents([_page(text)], settings)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 120 for chunk in chunks)
