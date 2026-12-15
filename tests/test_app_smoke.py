"""Smoke test: the Streamlit app renders its setup notice without API keys.

Settings are patched rather than relying on an empty ``.env``, so the test is
deterministic and never touches Pinecone or an embedding provider.
"""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

import optilearn.ui.streamlit_app as ui
from optilearn.config import PROJECT_ROOT, Settings


def test_app_prompts_for_keys_when_missing(monkeypatch) -> None:
    unconfigured = Settings(
        _env_file=None,
        google_api_key="",
        groq_api_key="",
        pinecone_api_key="",
    )
    monkeypatch.setattr(ui, "get_settings", lambda: unconfigured)

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    app.run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "📚 OptiLearn"
    assert any("API keys" in warning.value for warning in app.warning)
