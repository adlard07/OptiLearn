"""Application settings loaded from environment variables and ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration.

    Values are read from real environment variables first and fall back to
    ``.env`` at the project root. Every secret is optional so the app can start
    and explain what is missing instead of crashing at import time.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Google AI Studio - embeddings
    google_api_key: str = ""
    embedding_model: str = "models/gemini-embedding-001"
    embedding_document_task_type: str | None = "RETRIEVAL_DOCUMENT"
    embedding_query_task_type: str | None = "RETRIEVAL_QUERY"

    # Groq - chat
    groq_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.2

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_index_name: str = "optilearn"
    pinecone_namespace: str = "default"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_dimension: int | None = None
    pinecone_metric: str = "cosine"

    # Ingestion / retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4

    # OCR for scanned pages
    ocr_enabled: bool = True
    ocr_min_text_chars: int = 40
    ocr_dpi: int = 200

    @field_validator("pinecone_dimension", mode="before")
    @classmethod
    def _blank_dimension_is_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator(
        "embedding_document_task_type",
        "embedding_query_task_type",
        mode="before",
    )
    @classmethod
    def _blank_task_type_is_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value.strip().upper()

    @property
    def raw_data_dir(self) -> Path:
        """Directory where uploaded PDFs are persisted."""
        return PROJECT_ROOT / "data" / "raw"

    def missing_keys(self) -> list[str]:
        """Return the names of required secrets that have not been set."""
        required = {
            "GOOGLE_API_KEY": self.google_api_key,
            "GROQ_API_KEY": self.groq_api_key,
            "PINECONE_API_KEY": self.pinecone_api_key,
        }
        return [name for name, value in required.items() if not value.strip()]

    @property
    def is_configured(self) -> bool:
        return not self.missing_keys()


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance."""
    return Settings()
