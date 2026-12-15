"""Citation formatting is what makes answers verifiable."""

from __future__ import annotations

from langchain_core.documents import Document

from optilearn.rag.context import build_citations, format_context


def test_citations_are_numbered_and_keep_page_numbers() -> None:
    documents = [
        Document(page_content="Alpha beta.", metadata={"source": "a.pdf", "page": 3}),
        Document(page_content="Gamma delta.", metadata={"source": "b.pdf"}),
    ]

    citations = build_citations(documents)

    assert [citation.index for citation in citations] == [1, 2]
    assert citations[0].source == "a.pdf"
    assert citations[0].page == 3
    assert citations[1].page == 0


def test_context_blocks_carry_matching_markers() -> None:
    documents = [
        Document(page_content="Alpha beta.", metadata={"source": "a.pdf", "page": 3}),
        Document(page_content="Gamma delta.", metadata={"source": "b.pdf"}),
    ]

    context = format_context(documents)

    assert context.startswith("[1] a.pdf (page 3)")
    assert "[2] b.pdf (page unknown)" in context
    assert "Alpha beta." in context


def test_long_chunks_are_truncated_for_the_ui() -> None:
    document = Document(
        page_content="word " * 200,
        metadata={"source": "a.pdf", "page": 1},
    )

    snippet = build_citations([document])[0].snippet

    assert len(snippet) <= 243
    assert snippet.endswith("...")


def test_snippet_whitespace_is_collapsed() -> None:
    document = Document(
        page_content="Line one\n\nLine two\t\tLine three",
        metadata={"source": "a.pdf", "page": 1},
    )

    assert build_citations([document])[0].snippet == "Line one Line two Line three"
