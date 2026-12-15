"""End-to-end ingestion pipeline: PDF -> pages -> chunks -> embeddings -> Pinecone."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore

from ..config import Settings, get_settings
from ..embeddings import get_embeddings
from ..vectorstore import delete_document_chunks, get_vector_store
from .loader import load_pdf
from .splitter import split_documents

# Pinecone accepts 1,000 records / 2 MB per upsert; stay comfortably below both.
UPSERT_BATCH_SIZE = 100


@dataclass(slots=True)
class IngestResult:
    """Summary of one ingested PDF."""

    source: str
    doc_id: str
    pages: int
    chunks: int
    kind: str = "text"
    ocr_pages: int = 0


def ingest_pdf(
    path: str | Path,
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    store: PineconeVectorStore | None = None,
) -> IngestResult:
    """Parse, chunk, embed and upsert a single PDF.

    Re-uploading a file replaces its chunks: the content hash doubles as the
    ``doc_id``, so stale chunks from an older revision are deleted first.
    """
    settings = settings or get_settings()
    embeddings = embeddings or get_embeddings(settings)
    store = store or get_vector_store(settings, embeddings)

    pages = load_pdf(path)
    chunks = split_documents(pages, settings)
    metadata = chunks[0].metadata
    doc_id = str(metadata["doc_id"])

    delete_document_chunks(store, doc_id)

    ids = [f"{doc_id}-{index:05d}" for index in range(len(chunks))]
    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        end = start + UPSERT_BATCH_SIZE
        store.add_documents(chunks[start:end], ids=ids[start:end])

    return IngestResult(
        source=str(metadata["source"]),
        doc_id=doc_id,
        pages=len(pages),
        chunks=len(chunks),
        kind=str(metadata.get("doc_kind", "text")),
        ocr_pages=sum(1 for page in pages if page.metadata.get("extraction") == "ocr"),
    )
