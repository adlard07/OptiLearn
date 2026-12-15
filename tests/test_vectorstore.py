"""Pinecone delete behaviour around lazily created namespaces."""

from __future__ import annotations

import pytest
from pinecone.exceptions import NotFoundException, ServiceException

from optilearn.vectorstore import (
    clear_namespace,
    delete_document_chunks,
    is_missing_namespace_error,
)

NAMESPACE_BODY = '{"code":5,"message":"Namespace not found","details":[]}'


def _api_error(cls=NotFoundException, status=404, body=NAMESPACE_BODY):
    error = cls(status=status, reason="Not Found")
    error.body = body
    return error


class _FakeStore:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, object]] = []

    def delete(self, **kwargs: object) -> None:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error


def test_missing_namespace_404_is_recognised() -> None:
    assert is_missing_namespace_error(_api_error()) is True


def test_missing_index_404_is_not_treated_as_empty_namespace() -> None:
    error = _api_error(body='{"code":5,"message":"Index not found","details":[]}')

    assert is_missing_namespace_error(error) is False


def test_server_error_is_not_treated_as_empty_namespace() -> None:
    error = _api_error(cls=ServiceException, status=500)

    assert is_missing_namespace_error(error) is False


def test_non_pinecone_error_is_not_treated_as_empty_namespace() -> None:
    assert is_missing_namespace_error(ValueError("boom")) is False


def test_delete_tolerates_a_namespace_that_does_not_exist_yet() -> None:
    store = _FakeStore(_api_error())

    delete_document_chunks(store, "doc-1")

    assert store.calls == [{"filter": {"doc_id": "doc-1"}}]


def test_delete_still_raises_other_failures() -> None:
    store = _FakeStore(ServiceException(status=500, reason="Server Error"))

    with pytest.raises(ServiceException):
        delete_document_chunks(store, "doc-1")


def test_clear_tolerates_a_missing_namespace() -> None:
    store = _FakeStore(_api_error())

    clear_namespace(store)

    assert store.calls == [{"delete_all": True}]


def test_clear_reraises_unexpected_failures() -> None:
    store = _FakeStore(RuntimeError("network down"))

    with pytest.raises(RuntimeError, match="network down"):
        clear_namespace(store)
