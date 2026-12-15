"""Console wording. A missing key uses English and is logged once."""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

_LOG = logging.getLogger("app.i18n")
_DIR = Path(__file__).resolve().parent
_MISSING: set[tuple[str, str]] = set()


@lru_cache(maxsize=4)
def _catalog(language: str) -> dict[str, str]:
    path = _DIR / f"{language}.json"
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in loaded.items()}


def catalog(language: str) -> dict[str, str]:
    """The wording for one language. Unknown codes use English."""
    if language not in {"en", "fr", "ar"}:
        language = "en"
    return _catalog(language)


def ui_language() -> str:
    """English, French, or Arabic for the strings on this laptop."""
    try:
        import streamlit as st

        settings = st.session_state.get("app_settings")
        if isinstance(settings, dict):
            language = str(settings.get("language") or "en")
            if language in {"en", "fr", "ar"}:
                return language
    except Exception:
        pass
    return "en"


def t(key: str, **params: object) -> str:
    """Translate ``key``. A missing key falls back to English and is logged once."""
    language = ui_language()
    text = _catalog(language).get(key)
    if text is None:
        token = (language, key)
        if token not in _MISSING:
            _MISSING.add(token)
            _LOG.warning("Missing translation key %s for %s", key, language)
        text = key if language == "en" else _catalog("en").get(key, key)
    if not params:
        return text
    try:
        return text.format(**params)
    except (KeyError, IndexError, ValueError):
        return text


def known(text: str) -> str:
    """Translate a saved report label when that exact English line has a key."""
    key = "cmp." + text
    if key not in _catalog("en"):
        return text
    return t(key)
