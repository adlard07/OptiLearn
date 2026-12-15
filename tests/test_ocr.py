"""RapidOCR adapter behaviour, plus one real end-to-end OCR pass."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from optilearn.ingest.ocr import _to_bgr, extract_text, ocr_pdf_pages


def _bitmap(array: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(to_numpy=lambda: array)


def test_bgr_buffer_is_passed_through() -> None:
    array = np.zeros((2, 3, 3), dtype=np.uint8)

    converted = _to_bgr(_bitmap(array))

    assert converted.shape == (2, 3, 3)
    assert converted.flags["C_CONTIGUOUS"]


def test_alpha_channel_is_dropped() -> None:
    array = np.zeros((2, 3, 4), dtype=np.uint8)

    assert _to_bgr(_bitmap(array)).shape == (2, 3, 3)


def test_grayscale_is_expanded_to_three_channels() -> None:
    array = np.zeros((2, 3), dtype=np.uint8)

    assert _to_bgr(_bitmap(array)).shape == (2, 3, 3)


def test_text_lines_are_joined() -> None:
    engine = lambda _image: SimpleNamespace(txts=(" First line ", "", None, "Second"))  # noqa: E731

    assert extract_text(engine, np.zeros((1, 1, 3))) == "First line\nSecond"


def test_blank_result_returns_empty_string() -> None:
    engine = lambda _image: SimpleNamespace(txts=None)  # noqa: E731

    assert extract_text(engine, np.zeros((1, 1, 3))) == ""


@pytest.mark.integration
def test_ocr_reads_a_rendered_page(tmp_path) -> None:
    image = Image.new("RGB", (700, 220), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 56
        )
    except OSError:  # pragma: no cover - font availability varies by image
        pytest.skip("DejaVu font not available")
    draw.text((30, 70), "OptiLearn OCR 2026", fill="black", font=font)
    pdf_path = tmp_path / "scan.pdf"
    image.save(pdf_path, "PDF", resolution=150.0)

    texts = ocr_pdf_pages(pdf_path, [1], dpi=200)

    assert "OptiLearn" in texts[1]


@pytest.mark.integration
def test_blank_page_yields_no_text(tmp_path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    Image.new("RGB", (400, 200), "white").save(pdf_path, "PDF", resolution=150.0)

    assert ocr_pdf_pages(pdf_path, [1], dpi=200) == {1: ""}
