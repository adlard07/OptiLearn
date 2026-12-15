#!/usr/bin/env python3
"""Ingest PDFs into Pinecone without starting the UI.

Usage::

    python scripts/ingest.py data/raw/lecture-01.pdf
    python scripts/ingest.py data/raw/*.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from optilearn.config import get_settings  # noqa: E402
from optilearn.embeddings import get_embeddings  # noqa: E402
from optilearn.ingest.pipeline import ingest_pdf  # noqa: E402
from optilearn.vectorstore import get_vector_store  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index PDFs into Pinecone.")
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF files to ingest")
    args = parser.parse_args()

    settings = get_settings()
    missing = settings.missing_keys()
    if missing:
        print(f"Missing configuration: {', '.join(missing)}", file=sys.stderr)
        print("Add the keys to .env and try again.", file=sys.stderr)
        return 1

    embeddings = get_embeddings(settings)
    store = get_vector_store(settings, embeddings)

    failures = 0
    for path in args.pdfs:
        if path.suffix.lower() != ".pdf":
            print(f"Skipping non-PDF file: {path}", file=sys.stderr)
            failures += 1
            continue
        try:
            result = ingest_pdf(path, settings=settings, embeddings=embeddings, store=store)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next file
            print(f"FAILED {path.name}: {exc}", file=sys.stderr)
            failures += 1
        else:
            note = f" [{result.kind} PDF"
            note += f", OCR on {result.ocr_pages} page(s)]" if result.ocr_pages else "]"
            print(
                f"OK {result.source}: {result.pages} pages, "
                f"{result.chunks} chunks{note} ({result.doc_id[:12]})"
            )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
