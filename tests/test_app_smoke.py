"""Smoke test: the Streamlit app renders its setup notice without API keys."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from optilearn.config import PROJECT_ROOT, get_settings

SECRET_ENV_VARS = ("GOOGLE_API_KEY", "GROQ_API_KEY", "PINECONE_API_KEY")


def test_app_prompts_for_keys_when_missing(monkeypatch) -> None:
    for name in SECRET_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    app.run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "📚 OptiLearn"
    assert any("API keys" in warning.value for warning in app.warning)

    get_settings.cache_clear()
