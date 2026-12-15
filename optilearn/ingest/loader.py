"""Load PDFs into LangChain documents with citation-friendly metadata."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


class PdfLoadError(RuntimeError):
    """Raised when a PDF cannot be read or contains no pages."""


def file_digest(path: Path) -> str:
    """Stable content hash used as the document id."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pdf(path: str | Path) -> list[Document]:
    """Parse a PDF into one document per page.

    Metadata is rebuilt from scratch to keep it flat (Pinecone rejects nested
    objects and null values) and page numbers are one-based so citations read
    naturally. Pages that fail text extraction are kept as empty strings; the
    splitter drops them and raises if the whole file is unreadable.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise PdfLoadError(f"PDF not found: {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfLoadError(f"'{pdf_path.name}' is password protected.")
        pages = list(reader.pages)
    except PdfLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced with user-friendly context
        raise PdfLoadError(f"Could not read '{pdf_path.name}': {exc}") from exc

    if not pages:
        raise PdfLoadError(f"'{pdf_path.name}' contains no pages.")

    doc_id = file_digest(pdf_path)
    documents: list[Document] = []
    for page_number, page in enumerate(pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - one broken page should not lose the file
            text = ""
        documents.append(
            Document(
                page_content=text,
                metadata={"doc_id": doc_id, "source": pdf_path.name, "page": page_number},
            )
        )
    return documents
