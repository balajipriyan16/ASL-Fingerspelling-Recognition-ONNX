"""Headless Streamlit AppTest smoke test verifying UI renders without runtime errors."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


def test_streamlit_app_renders_cleanly_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Live ASL Fingerspelling" in t.value for t in at.title)
