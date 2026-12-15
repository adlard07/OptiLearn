"""Embedding model wiring.

Gemini embedding models are asymmetric: documents and queries are meant to be
embedded with different task types. ``DualTaskEmbeddings`` routes
``embed_documents`` and ``embed_query`` to two configured clients so retrieval
quality matches what the model was trained for.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from .config import Settings


class EmbeddingConfigError(RuntimeError):
    """Raised when the embedding provider is not configured."""


class DualTaskEmbeddings(Embeddings):
    """Wrap separate document- and query-embedding clients."""

    def __init__(self, document_embeddings: Embeddings, query_embeddings: Embeddings) -> None:
        self._document_embeddings = document_embeddings
        self._query_embeddings = query_embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._document_embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._query_embeddings.embed_query(text)


def _build_client(settings: Settings, task_type: str | None) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        task_type=task_type,
        google_api_key=settings.google_api_key,
    )


def get_embeddings(settings: Settings) -> Embeddings:
    """Build the document/query embedding pair used by the vector store."""
    if not settings.google_api_key.strip():
        raise EmbeddingConfigError(
            "GOOGLE_API_KEY is missing. Add your Google AI Studio key to .env."
        )

    document_embeddings = _build_client(settings, settings.embedding_document_task_type)
    query_embeddings = _build_client(settings, settings.embedding_query_task_type)
    return DualTaskEmbeddings(document_embeddings, query_embeddings)
