"""Shared test fixtures."""

from __future__ import annotations

import pytest

from optilearn.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Settings with dummy keys; no network calls are made in unit tests."""
    return Settings(
        _env_file=None,
        google_api_key="test-google-key",
        groq_api_key="test-groq-key",
        pinecone_api_key="test-pinecone-key",
    )
