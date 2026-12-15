"""Local console settings. The file stays on this machine and is not a model input."""
from __future__ import annotations

import json
from pathlib import Path

from src import config

SETTINGS_PATH = config.DATA_DIR / "settings.json"

DEFAULTS: dict = {
    "language": "en",
    "analyst_name": "",
    "show_demo_cases": True,
    "amount_format": "comma",
    "date_format": "day_mon",
    "qr_expiry_minutes": 15,
    "assistant_enabled": True,
    "chat_model": "qwen2.5:3b",
    "answer_length": "short",
}

_LANGUAGES = {"en", "fr", "ar"}
_AMOUNT = {"comma", "space"}
_DATES = {"day_mon", "dmy", "iso"}
_LENGTHS = {"short", "detailed"}


def defaults() -> dict:
    return dict(DEFAULTS)


def _clean(raw: dict) -> dict:
    data = defaults()
    if not isinstance(raw, dict):
        return data
    language = str(raw.get("language") or "")
    data["language"] = language if language in _LANGUAGES else "en"
    name = raw.get("analyst_name", "")
    data["analyst_name"] = str(name).strip()[:80] if isinstance(name, str) else ""
    data["show_demo_cases"] = bool(raw.get("show_demo_cases", True))
    amount = str(raw.get("amount_format") or "")
    data["amount_format"] = amount if amount in _AMOUNT else "comma"
    date_fmt = str(raw.get("date_format") or "")
    data["date_format"] = date_fmt if date_fmt in _DATES else "day_mon"
    try:
        minutes = int(raw.get("qr_expiry_minutes", 15))
    except (TypeError, ValueError):
        minutes = 15
    data["qr_expiry_minutes"] = minutes if 1 <= minutes <= 120 else 15
    data["assistant_enabled"] = bool(raw.get("assistant_enabled", True))
    model = raw.get("chat_model", DEFAULTS["chat_model"])
    text = str(model).strip() if isinstance(model, str) else ""
    data["chat_model"] = text or DEFAULTS["chat_model"]
    length = str(raw.get("answer_length") or "")
    data["answer_length"] = length if length in _LENGTHS else "short"
    return data


def load_settings(path: Path | None = None) -> dict:
    """Return saved settings, or the defaults when the file is missing or invalid."""
    target = SETTINGS_PATH if path is None else path
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
        return defaults()
    return _clean(raw)


def save_settings(data: dict, path: Path | None = None) -> dict:
    target = SETTINGS_PATH if path is None else path
    cleaned = _clean(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cleaned


def current_settings() -> dict:
    """Settings for this session, or the defaults when Streamlit is not running."""
    try:
        import streamlit as st

        raw = st.session_state.get("app_settings")
    except Exception:
        return defaults()
    if not isinstance(raw, dict):
        return defaults()
    return _clean(raw)


def ensure_settings() -> dict:
    """Load the local file once, then keep widget edits in the session."""
    import streamlit as st

    if not isinstance(st.session_state.get("app_settings"), dict):
        st.session_state.app_settings = load_settings()
    settings = dict(st.session_state.app_settings)
    if "settings_language" in st.session_state:
        settings["language"] = st.session_state.settings_language
    if "settings_analyst" in st.session_state:
        settings["analyst_name"] = st.session_state.settings_analyst
    if "show_demo_cases" in st.session_state:
        settings["show_demo_cases"] = bool(st.session_state.show_demo_cases)
    if "settings_amount" in st.session_state:
        settings["amount_format"] = st.session_state.settings_amount
    if "settings_date" in st.session_state:
        settings["date_format"] = st.session_state.settings_date
    if "settings_qr" in st.session_state:
        settings["qr_expiry_minutes"] = st.session_state.settings_qr
    if "settings_assistant" in st.session_state:
        settings["assistant_enabled"] = bool(st.session_state.settings_assistant)
    if "settings_model" in st.session_state:
        settings["chat_model"] = st.session_state.settings_model
    if "settings_length" in st.session_state:
        settings["answer_length"] = st.session_state.settings_length
    cleaned = _clean(settings)
    st.session_state.app_settings = cleaned
    return cleaned
