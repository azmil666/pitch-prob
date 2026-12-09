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


def test_app_explains_missing_artifacts(tmp_path):
    """With no generated artifacts the app must explain what to run, not crash."""
    missing = tmp_path / "missing"
    wrapper = tmp_path / "run_app.py"
    wrapper.write_text(
        "import runpy\n"
        "from pathlib import Path\n"
        "import app.components.data as data_module\n"
        f"missing = Path({str(missing)!r})\n"
        "data_module.FINISHED_MATCHES_PATH = missing / 'finished.csv'\n"
        "data_module.UPCOMING_MATCHES_PATH = missing / 'upcoming.csv'\n"
        "data_module.PLAYERS_PATH = missing / 'players.csv'\n"
        "data_module.MODEL_PATH = missing / 'model.joblib'\n"
        "data_module.PREDICTION_LOG_PATH = missing / 'prediction_log.csv'\n"
        "data_module.RAW_DIR = missing\n"
        f"runpy.run_path({str(APP_PATH)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(wrapper), default_timeout=120).run()
    assert not app.exception
    messages = " ".join(element.value for element in app.error) + " ".join(
        element.value for element in app.markdown
    )
    assert "make data" in messages or "make train" in messages
