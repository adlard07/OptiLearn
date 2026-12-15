"""Text-vs-image page classification."""

from __future__ import annotations

from langchain_core.documents import Document

from optilearn.ingest.detect import (
    PageKind,
    classify_page,
    page_text_length,
    profile_document,
)


def _page(text: str) -> Document:
    return Document(page_content=text, metadata={"page": 1})


def test_text_length_ignores_whitespace() -> None:
    assert page_text_length("  alpha\nbeta\t gamma  ") == len("alphabetagamma")


def test_page_with_enough_text_is_text() -> None:
    assert classify_page(_page("x" * 40), min_chars=40) is PageKind.TEXT
    assert classify_page(_page("x" * 39), min_chars=40) is PageKind.IMAGE


def test_image_only_pdf_is_classified_as_image() -> None:
    pages = [_page(""), _page("   \n\n"), _page("x" * 5)]

    profile, kinds = profile_document(pages, min_chars=40)

    assert kinds == [PageKind.IMAGE, PageKind.IMAGE, PageKind.IMAGE]
    assert profile.kind == "image"
    assert profile.image_pages == 3
    assert profile.total_pages == 3
    assert profile.needs_ocr is True


def test_text_only_pdf_needs_no_ocr() -> None:
    pages = [_page("A real paragraph of lecture notes. " * 3) for _ in range(4)]

    profile, _ = profile_document(pages, min_chars=40)

    assert profile.kind == "text"
    assert profile.text_pages == 4
    assert profile.needs_ocr is False


def test_mixed_pdf_counts_both_page_types() -> None:
    pages = [_page("A full page of typed notes. " * 3), _page("")]

    profile, kinds = profile_document(pages, min_chars=40)

    assert kinds == [PageKind.TEXT, PageKind.IMAGE]
    assert profile.kind == "mixed"
    assert profile.text_pages == 1
    assert profile.image_pages == 1
    assert profile.needs_ocr is True
