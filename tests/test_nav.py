"""Sidebar navigation stays inside the app, and every page can render."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PAGES = [APP / "Home.py", *sorted((APP / "pages").glob("*.py"))]


def test_no_raw_links_that_open_a_new_tab():
    offenders = []
    for path in APP.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "<a href" in text or "target=" in text or "window.open" in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_every_page_renders_headless():
    from streamlit.testing.v1 import AppTest

    for path in PAGES:
        app = AppTest.from_file(str(path), default_timeout=180)
        app.run()
        assert not app.exception, (path.name, app.exception)


def test_every_page_renders_in_arabic():
    from streamlit.testing.v1 import AppTest

    from app.settings_store import defaults

    settings = defaults()
    settings["language"] = "ar"
    for path in PAGES:
        app = AppTest.from_file(str(path), default_timeout=180)
        app.session_state["app_settings"] = dict(settings)
        app.run()
        assert not app.exception, (path.name, app.exception)
