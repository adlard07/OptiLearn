"""PDF loading metadata and OCR routing, using fake readers (no binary fixtures)."""

from __future__ import annotations

import pytest

from optilearn.config import Settings
from optilearn.ingest import loader


class _FakePage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakeReader:
    is_encrypted = False

    def __init__(self, _path: str) -> None:
        self.pages = [_FakePage("Page one text. " * 5), _FakePage("Page two text. " * 5)]


class _LockedReader:
    is_encrypted = True

    def __init__(self, _path: str) -> None:
        self.pages = []

    def decrypt(self, _password: str) -> int:
        return 0


class _ScannedReader:
    is_encrypted = False

    def __init__(self, _path: str) -> None:
        self.pages = [_FakePage(""), _FakePage("   ")]


class _MixedReader:
    is_encrypted = False

    def __init__(self, _path: str) -> None:
        self.pages = [_FakePage("Typed notes on this page. " * 4), _FakePage("")]


def _write_pdf(tmp_path, name: str = "lecture.pdf"):
    pdf = tmp_path / name
    pdf.write_bytes(b"%PDF-not-really")
    return pdf


def test_pages_get_one_based_numbers_and_source(monkeypatch, tmp_path) -> None:
    pdf = _write_pdf(tmp_path)
    monkeypatch.setattr(loader, "PdfReader", _FakeReader)

    documents = loader.load_pdf(pdf)

    assert [document.metadata["page"] for document in documents] == [1, 2]
    assert all(document.metadata["source"] == "lecture.pdf" for document in documents)
    assert all(document.metadata["doc_id"] == loader.file_digest(pdf) for document in documents)
    assert all(document.metadata["doc_kind"] == "text" for document in documents)
    assert all(document.metadata["extraction"] == "text" for document in documents)
    assert documents[1].page_content == "Page two text. " * 5


def test_missing_file_raises(tmp_path) -> None:
    with pytest.raises(loader.PdfLoadError, match="PDF not found"):
        loader.load_pdf(tmp_path / "nope.pdf")


def test_password_protected_file_raises(monkeypatch, tmp_path) -> None:
    pdf = _write_pdf(tmp_path, "locked.pdf")
    monkeypatch.setattr(loader, "PdfReader", _LockedReader)

    with pytest.raises(loader.PdfLoadError, match="password protected"):
        loader.load_pdf(pdf)


def test_broken_page_does_not_lose_the_document(monkeypatch, tmp_path) -> None:
    pdf = _write_pdf(tmp_path, "mixed.pdf")
    settings = Settings(_env_file=None, ocr_enabled=False)

    class _BrokenPage:
        def extract_text(self) -> str:
            raise ValueError("bad stream")

    class _MixedReaderWithBrokenPage:
        is_encrypted = False

        def __init__(self, _path: str) -> None:
            self.pages = [_BrokenPage(), _FakePage("Recovered text.")]

    monkeypatch.setattr(loader, "PdfReader", _MixedReaderWithBrokenPage)

    documents = loader.load_pdf(pdf, settings)

    assert documents[0].page_content == ""
    assert documents[1].page_content == "Recovered text."


def test_scanned_pdf_is_sent_to_ocr(monkeypatch, tmp_path) -> None:
    pdf = _write_pdf(tmp_path, "scan.pdf")
    monkeypatch.setattr(loader, "PdfReader", _ScannedReader)

    calls: dict[str, object] = {}

    def fake_ocr(path, page_numbers, dpi):
        calls["path"] = path
        calls["pages"] = page_numbers
        calls["dpi"] = dpi
        return {1: "Recognised slide one.", 2: "Recognised slide two."}

    monkeypatch.setattr(loader, "ocr_pdf_pages", fake_ocr)
    settings = Settings(
        _env_file=None,
        ocr_enabled=True,
        ocr_min_text_chars=40,
        ocr_dpi=150,
    )

    documents = loader.load_pdf(pdf, settings)

    assert calls["pages"] == [1, 2]
    assert calls["dpi"] == 150
    assert [document.page_content for document in documents] == [
        "Recognised slide one.",
        "Recognised slide two.",
    ]
    assert all(document.metadata["extraction"] == "ocr" for document in documents)
    assert all(document.metadata["doc_kind"] == "image" for document in documents)


def test_mixed_pdf_only_ocrs_image_pages(monkeypatch, tmp_path) -> None:
    pdf = _write_pdf(tmp_path, "mixed.pdf")
    monkeypatch.setattr(loader, "PdfReader", _MixedReader)

    def fake_ocr(_path, page_numbers, dpi=None):
        assert page_numbers == [2]
        assert dpi == 200
        return {2: "Text recovered from the photograph."}

    monkeypatch.setattr(loader, "ocr_pdf_pages", fake_ocr)

    documents = loader.load_pdf(pdf)

    assert [document.metadata["extraction"] for document in documents] == ["text", "ocr"]
    assert all(document.metadata["doc_kind"] == "mixed" for document in documents)
    assert documents[1].page_content == "Text recovered from the photograph."


def test_ocr_disabled_keeps_native_text_layer(monkeypatch, tmp_path) -> None:
    pdf = _write_pdf(tmp_path, "scan.pdf")
    monkeypatch.setattr(loader, "PdfReader", _ScannedReader)

    def fail_ocr(*_args, **_kwargs):
        raise AssertionError("OCR must not run when disabled")

    monkeypatch.setattr(loader, "ocr_pdf_pages", fail_ocr)
    settings = Settings(_env_file=None, ocr_enabled=False)

    documents = loader.load_pdf(pdf, settings)

    assert all(document.page_content.strip() == "" for document in documents)
    assert all(document.metadata["extraction"] == "empty" for document in documents)
    assert all(document.metadata["doc_kind"] == "image" for document in documents)
