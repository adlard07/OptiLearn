"""Decide whether PDF pages carry a usable text layer or need OCR.

The check is per page: a scanned lecture handout often has a few native-text
pages (cover, references) mixed with photographed slides, and running OCR only
where it is needed keeps ingestion fast.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from langchain_core.documents import Document


class PageKind(StrEnum):
    TEXT = "text"
    IMAGE = "image"


@dataclass(slots=True, frozen=True)
class DocumentProfile:
    """How a PDF's pages were classified."""

    text_pages: int
    image_pages: int

    @property
    def total_pages(self) -> int:
        return self.text_pages + self.image_pages

    @property
    def kind(self) -> str:
        """``text``, ``image`` or ``mixed`` at the document level."""
        if self.image_pages == 0:
            return "text"
        if self.text_pages == 0:
            return "image"
        return "mixed"

    @property
    def needs_ocr(self) -> bool:
        return self.image_pages > 0 and self.total_pages > 0


def page_text_length(text: str) -> int:
    """Count non-whitespace characters, ignoring layout padding."""
    return len("".join(text.split()))


def classify_page(document: Document, min_chars: int) -> PageKind:
    """A page is ``text`` only if it has enough extractable characters."""
    return PageKind.TEXT if page_text_length(document.page_content) >= min_chars else PageKind.IMAGE


def classify_pages(documents: list[Document], min_chars: int) -> list[PageKind]:
    return [classify_page(document, min_chars) for document in documents]


def profile_document(
    documents: list[Document],
    min_chars: int,
) -> tuple[DocumentProfile, list[PageKind]]:
    """Classify every page and summarise the file."""
    kinds = classify_pages(documents, min_chars)
    image_pages = sum(1 for kind in kinds if kind is PageKind.IMAGE)
    profile = DocumentProfile(
        text_pages=len(kinds) - image_pages,
        image_pages=image_pages,
    )
    return profile, kinds
