"""PDF loading metadata, using a fake reader so no binary fixture is needed."""

from __future__ import annotations

import pytest

from optilearn.ingest import loader


class _FakePage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakeReader:
    is_encrypted = False

    def __init__(self, _path: str) -> None:
        self.pages = [_FakePage("Page one text."), _FakePage("Page two text.")]


class _LockedReader:
    is_encrypted = True

    def __init__(self, _path: str) -> None:
        self.pages = []

    def decrypt(self, _password: str) -> int:
        return 0


def test_pages_get_one_based_numbers_and_source(monkeypatch, tmp_path) -> None:
    pdf = tmp_path / "lecture.pdf"
    pdf.write_bytes(b"%PDF-not-really")
    monkeypatch.setattr(loader, "PdfReader", _FakeReader)

    documents = loader.load_pdf(pdf)

    assert [document.metadata["page"] for document in documents] == [1, 2]
    assert all(document.metadata["source"] == "lecture.pdf" for document in documents)
    assert all(document.metadata["doc_id"] == loader.file_digest(pdf) for document in documents)
    assert documents[1].page_content == "Page two text."


def test_missing_file_raises(tmp_path) -> None:
    with pytest.raises(loader.PdfLoadError, match="PDF not found"):
        loader.load_pdf(tmp_path / "nope.pdf")


def test_password_protected_file_raises(monkeypatch, tmp_path) -> None:
    pdf = tmp_path / "locked.pdf"
    pdf.write_bytes(b"%PDF-not-really")
    monkeypatch.setattr(loader, "PdfReader", _LockedReader)

    with pytest.raises(loader.PdfLoadError, match="password protected"):
        loader.load_pdf(pdf)


def test_broken_page_does_not_lose_the_document(monkeypatch, tmp_path) -> None:
    pdf = tmp_path / "mixed.pdf"
    pdf.write_bytes(b"%PDF-not-really")

    class _MixedReader:
        is_encrypted = False

        def __init__(self, _path: str) -> None:
            self.pages = [_BrokenPage(), _FakePage("Recovered text.")]

    class _BrokenPage:
        def extract_text(self) -> str:
            raise ValueError("bad stream")

    monkeypatch.setattr(loader, "PdfReader", _MixedReader)

    documents = loader.load_pdf(pdf)

    assert documents[0].page_content == ""
    assert documents[1].page_content == "Recovered text."
