"""Configuration parsing, including blank optional values."""

from __future__ import annotations

from optilearn.config import Settings

SECRET_ENV_VARS = ("GOOGLE_API_KEY", "GROQ_API_KEY", "PINECONE_API_KEY")


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_missing_keys_lists_all_unset_secrets(monkeypatch) -> None:
    for name in SECRET_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    missing = _settings(google_api_key="", groq_api_key="", pinecone_api_key="").missing_keys()

    assert missing == ["GOOGLE_API_KEY", "GROQ_API_KEY", "PINECONE_API_KEY"]


def test_is_configured_is_false_until_every_secret_is_set() -> None:
    settings = _settings(google_api_key="a", groq_api_key="b", pinecone_api_key="")

    assert settings.is_configured is False
    assert settings.missing_keys() == ["PINECONE_API_KEY"]


def test_blank_dimension_means_auto_detect() -> None:
    assert _settings(pinecone_dimension="").pinecone_dimension is None
    assert _settings(pinecone_dimension=None).pinecone_dimension is None
    assert _settings(pinecone_dimension="768").pinecone_dimension == 768


def test_task_types_are_normalised() -> None:
    settings = _settings(
        embedding_document_task_type="retrieval_document",
        embedding_query_task_type="  ",
    )

    assert settings.embedding_document_task_type == "RETRIEVAL_DOCUMENT"
    assert settings.embedding_query_task_type is None
