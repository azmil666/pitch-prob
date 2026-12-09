from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "main.py"


def test_app_renders_without_exceptions():
    """The dashboard must start cleanly, with or without generated artifacts.

    When artifacts are missing the app is expected to stop with an instructional
    message rather than raise, so only uncaught exceptions fail this test.
    """
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not app.exception
