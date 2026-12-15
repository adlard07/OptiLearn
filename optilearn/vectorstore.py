"""Pinecone index lifecycle and LangChain vector store factory."""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import PineconeApiException

from .config import Settings

logger = logging.getLogger(__name__)

READY_TIMEOUT_SECONDS = 90.0
READY_POLL_SECONDS = 2.0
DIMENSION_PROBE_TEXT = "dimension probe"


class VectorStoreError(RuntimeError):
    """Raised when Pinecone cannot be reached or configured."""


class IndexDimensionMismatch(VectorStoreError):
    """Raised when an existing index does not match the embedding dimension."""


def _value(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a Pinecone response object or dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def get_client(settings: Settings) -> Pinecone:
    if not settings.pinecone_api_key.strip():
        raise VectorStoreError(
            "PINECONE_API_KEY is missing. Add your Pinecone key to .env."
        )
    return Pinecone(api_key=settings.pinecone_api_key)


def expected_dimension(settings: Settings, embeddings: Embeddings) -> int:
    """Configured index dimension, or the embedding model's output size."""
    if settings.pinecone_dimension:
        return int(settings.pinecone_dimension)
    return len(embeddings.embed_query(DIMENSION_PROBE_TEXT))


def _wait_until_ready(client: Pinecone, index_name: str) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status = _value(client.describe_index(index_name), "status", {})
        ready = _value(status, "ready", False)
        if ready:
            return
        time.sleep(READY_POLL_SECONDS)
    raise VectorStoreError(
        f"Pinecone index '{index_name}' was not ready after "
        f"{READY_TIMEOUT_SECONDS:.0f}s. Check the Pinecone console."
    )


def ensure_index(settings: Settings, embeddings: Embeddings) -> Any:
    """Return a ready Pinecone index, creating it on first use."""
    client = get_client(settings)
    index_name = settings.pinecone_index_name
    dimension = expected_dimension(settings, embeddings)

    if client.has_index(index_name):
        info = client.describe_index(index_name)
        actual_dimension = int(_value(info, "dimension", dimension))
        if actual_dimension != dimension:
            raise IndexDimensionMismatch(
                f"Pinecone index '{index_name}' has dimension {actual_dimension}, but "
                f"'{settings.embedding_model}' produces {dimension}-dimensional vectors. "
                "Point PINECONE_INDEX_NAME at a new index or delete the existing one."
            )
        _wait_until_ready(client, index_name)
    else:
        logger.info(
            "Creating Pinecone index '%s' (dimension=%s, metric=%s, %s/%s)",
            index_name,
            dimension,
            settings.pinecone_metric,
            settings.pinecone_cloud,
            settings.pinecone_region,
        )
        client.create_index(
            name=index_name,
            dimension=dimension,
            metric=settings.pinecone_metric,
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )
        _wait_until_ready(client, index_name)

    return client.Index(index_name)


def get_vector_store(settings: Settings, embeddings: Embeddings) -> PineconeVectorStore:
    """Return a vector store bound to the configured index and namespace."""
    index = ensure_index(settings, embeddings)
    return PineconeVectorStore(
        index=index,
        embedding=embeddings,
        namespace=settings.pinecone_namespace,
    )


def is_missing_namespace_error(exc: BaseException) -> bool:
    """Pinecone 404s when deleting from a namespace that has never been written.

    Namespaces are created lazily on first upsert, so a pre-ingest cleanup can
    legitimately find no namespace. Any other 404 (e.g. a missing index) must
    still surface.
    """
    if not isinstance(exc, PineconeApiException):
        return False
    if getattr(exc, "status", None) != 404:
        return False
    message = f"{getattr(exc, 'body', '') or ''}\n{exc}".lower()
    return "namespace not found" in message


def delete_document_chunks(store: PineconeVectorStore, doc_id: str) -> None:
    """Remove a previous revision's chunks, tolerating an empty namespace."""
    try:
        store.delete(filter={"doc_id": doc_id})
    except Exception as exc:  # noqa: BLE001 - only the 404 case is swallowed
        if not is_missing_namespace_error(exc):
            raise
        logger.debug("Namespace does not exist yet; no old chunks for %s", doc_id)


def clear_namespace(store: PineconeVectorStore) -> None:
    """Delete every record in the store's namespace."""
    try:
        store.delete(delete_all=True)
    except Exception as exc:  # noqa: BLE001 - only the 404 case is swallowed
        if not is_missing_namespace_error(exc):
            raise
        logger.debug("Namespace does not exist yet; nothing to clear.")
