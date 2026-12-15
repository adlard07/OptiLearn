"""Retrieval failure modes that should stay user-friendly."""

from __future__ import annotations

import pytest
from pinecone.exceptions import NotFoundException

from optilearn.config import Settings
from optilearn.rag.chain import NO_CONTEXT_MESSAGE, answer_question


class _FakeStore:
    def __init__(self, error: Exception | None = None, documents=None) -> None:
        self.error = error
        self.documents = documents or []

    def similarity_search(self, *_args: object, **_kwargs: object):
        if self.error is not None:
            raise self.error
        return self.documents


def _missing_namespace() -> NotFoundException:
    error = NotFoundException(status=404, reason="Not Found")
    error.body = '{"code":5,"message":"Namespace not found","details":[]}'
    return error


def test_question_before_any_ingest_returns_a_friendly_answer() -> None:
    settings = Settings(_env_file=None)

    answer = answer_question(
        "What is gradient descent?",
        settings=settings,
        store=_FakeStore(_missing_namespace()),
    )

    assert answer.text == NO_CONTEXT_MESSAGE
    assert answer.citations == []


def test_unexpected_retrieval_errors_still_propagate() -> None:
    settings = Settings(_env_file=None)

    with pytest.raises(RuntimeError, match="network down"):
        answer_question(
            "What is gradient descent?",
            settings=settings,
            store=_FakeStore(RuntimeError("network down")),
        )
