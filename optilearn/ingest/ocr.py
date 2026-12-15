"""RapidOCR text extraction for rasterised PDF pages.

RapidOCR ships its ONNX models inside the wheel, so the first OCR call only pays
for engine initialisation - no model download and no system Tesseract install.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium

logger = logging.getLogger(__name__)

PDF_POINTS_PER_INCH = 72.0


class OcrError(RuntimeError):
    """Raised when the OCR engine cannot start or a PDF cannot be rasterised."""


@lru_cache(maxsize=1)
def _engine() -> Any:
    """Create the OCR engine once per process (model loading is expensive)."""
    try:
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise OcrError(
            "RapidOCR is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    try:
        return RapidOCR()
    except Exception as exc:  # noqa: BLE001 - surfaced with user-friendly context
        raise OcrError(f"Could not start RapidOCR: {exc}") from exc


def _to_bgr(bitmap: pdfium.PdfBitmap) -> np.ndarray:
    """PDFium stores pixels as BGR(A); RapidOCR expects BGR."""
    image = bitmap.to_numpy()
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[2] > 3:
        image = image[:, :, :3]
    return np.ascontiguousarray(image)


def extract_text(engine: Any, image: np.ndarray) -> str:
    """Run OCR on one image and join detected lines in reading order."""
    result = engine(image)
    lines = getattr(result, "txts", None)
    if not lines:
        return ""
    return "\n".join(line.strip() for line in lines if line and line.strip())


def ocr_pdf_pages(
    path: str | Path,
    page_numbers: list[int],
    dpi: int = 200,
) -> dict[int, str]:
    """OCR the given one-based page numbers.

    A page that fails is logged and mapped to an empty string so one corrupt
    page cannot abort the whole document.
    """
    if not page_numbers:
        return {}

    engine = _engine()
    scale = dpi / PDF_POINTS_PER_INCH
    texts: dict[int, str] = {}

    try:
        with pdfium.PdfDocument(str(path)) as document:
            for page_number in page_numbers:
                try:
                    bitmap = document[page_number - 1].render(scale=scale)
                    texts[page_number] = extract_text(engine, _to_bgr(bitmap))
                except Exception as exc:  # noqa: BLE001 - keep other pages usable
                    logger.warning(
                        "OCR failed on page %s of '%s': %s",
                        page_number,
                        Path(path).name,
                        exc,
                    )
                    texts[page_number] = ""
    except OcrError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced as a load failure
        raise OcrError(f"Could not rasterise '{Path(path).name}': {exc}") from exc

    return texts
