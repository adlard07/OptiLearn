"""Turn retrieved chunks into prompt context and UI citations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

SNIPPET_CHARS = 240


@dataclass(slots=True)
class Citation:
    """A single numbered source shown next to an answer."""

    index: int
    source: str
    page: int
    snippet: str


def _as_page(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _snippet(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= SNIPPET_CHARS:
        return collapsed
    return collapsed[:SNIPPET_CHARS].rstrip() + "..."


def build_citations(documents: list[Document]) -> list[Citation]:
    citations: list[Citation] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        citations.append(
            Citation(
                index=index,
                source=str(metadata.get("source", "unknown")),
                page=_as_page(metadata.get("page")),
                snippet=_snippet(document.page_content),
            )
        )
    return citations


def format_context(documents: list[Document]) -> str:
    """Numbered context blocks; numbers match the citation markers."""
    blocks = []
    for citation, document in zip(build_citations(documents), documents, strict=True):
        location = f"page {citation.page}" if citation.page else "page unknown"
        blocks.append(
            f"[{citation.index}] {citation.source} ({location})\n"
            f"{document.page_content.strip()}"
        )
    return "\n\n---\n\n".join(blocks)
