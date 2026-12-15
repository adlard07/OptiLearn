"""Load PDFs into LangChain documents with citation-friendly metadata.

Text pages are read from the PDF's text layer. Pages that look like images
(scanned slides, photographed notes) are rasterised and passed through RapidOCR
when OCR is enabled, so a mixed file still yields usable chunks.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from ..config import Settings, get_settings
from .detect import PageKind, profile_document
from .ocr import OcrError, ocr_pdf_pages

logger = logging.getLogger(__name__)


class PdfLoadError(RuntimeError):
    """Raised when a PDF cannot be read or contains no pages."""


def file_digest(path: Path) -> str:
    """Stable content hash used as the document id."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_text(page: object) -> str:
    try:
        return page.extract_text() or ""
    except Exception:  # noqa: BLE001 - one broken page should not lose the file
        return ""


def load_pdf(path: str | Path, settings: Settings | None = None) -> list[Document]:
    """Parse a PDF into one document per page, OCRing pages that need it.

    Metadata is rebuilt from scratch to keep it flat (Pinecone rejects nested
    objects and null values) and page numbers are one-based so citations read
    naturally.
    """
    settings = settings or get_settings()
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise PdfLoadError(f"PDF not found: {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfLoadError(f"'{pdf_path.name}' is password protected.")
        raw_pages = list(reader.pages)
    except PdfLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced with user-friendly context
        raise PdfLoadError(f"Could not read '{pdf_path.name}': {exc}") from exc

    if not raw_pages:
        raise PdfLoadError(f"'{pdf_path.name}' contains no pages.")

    doc_id = file_digest(pdf_path)
    documents = [
        Document(
            page_content=_extract_text(page),
            metadata={"doc_id": doc_id, "source": pdf_path.name, "page": number},
        )
        for number, page in enumerate(raw_pages, start=1)
    ]

    profile, kinds = profile_document(documents, settings.ocr_min_text_chars)

    ocr_texts: dict[int, str] = {}
    if settings.ocr_enabled and profile.needs_ocr:
        scanned_pages = [
            index + 1 for index, kind in enumerate(kinds) if kind is PageKind.IMAGE
        ]
        logger.info(
            "OCR %s page(s) of '%s' (%s)",
            len(scanned_pages),
            pdf_path.name,
            profile.kind,
        )
        try:
            ocr_texts = ocr_pdf_pages(pdf_path, scanned_pages, dpi=settings.ocr_dpi)
        except OcrError as exc:
            raise PdfLoadError(str(exc)) from exc

    for document, kind in zip(documents, kinds, strict=True):
        page_number = int(document.metadata["page"])
        if page_number in ocr_texts:
            document.page_content = ocr_texts[page_number]
            extraction = "ocr" if document.page_content.strip() else "empty"
        elif kind is PageKind.IMAGE and not document.page_content.strip():
            extraction = "empty"
        else:
            extraction = "text"
        document.metadata.update({"doc_kind": profile.kind, "extraction": extraction})

    return documents
