"""Language, display, and a read-only check that this laptop is offline."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page

configure_page("nav.settings")

from app.common import arabic_fonts_ready, guard, ltr_run, shell
from app.phone_link import local_ipv4, phone_qr_png, phone_url
from app.i18n import t
from app.settings_store import current_settings, defaults, save_settings
from src.db import count_decisions
from src.rag.settings import EMBED_MODEL, OLLAMA_HOST, local_host


def _prime() -> None:
    settings = current_settings()
    seeded = {
        "settings_language": settings["language"],
        "settings_analyst": settings["analyst_name"],
        "show_demo_cases": bool(settings["show_demo_cases"]),
        "settings_amount": settings["amount_format"],
        "settings_date": settings["date_format"],
        "settings_qr": int(settings["qr_expiry_minutes"]),
        "settings_assistant": bool(settings["assistant_enabled"]),
        "settings_model": settings["chat_model"],
        "settings_length": settings["answer_length"],
    }
    for key, value in seeded.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _offline() -> bool:
    try:
        local_host(OLLAMA_HOST)
    except Exception:
        return False
    return True


def _probe(chat_model: str) -> tuple[bool, bool]:
    try:
        import ollama

        client = ollama.Client(host=local_host(OLLAMA_HOST), timeout=2)
        listed = client.list()
    except Exception:
        return False, False
    models = getattr(listed, "models", None)
    if models is None and isinstance(listed, dict):
        models = listed.get("models") or []
    names: list[str] = []
    for item in models or []:
        name = getattr(item, "model", None) or getattr(item, "name", None)
        if name is None and isinstance(item, dict):
            name = item.get("model") or item.get("name")
        if name:
            names.append(str(name))

    def present(wanted: str) -> bool:
        return any(found == wanted or found.startswith(wanted + ":") for found in names)

    return True, present(chat_model) and present(EMBED_MODEL)


def _yes_no(flag: bool) -> str:
    return t("settings.yes") if flag else t("settings.no")


def _status(bundle: dict) -> None:
    thresholds = bundle.get("thresholds") or {}
    reachable, found = _probe(str(current_settings()["chat_model"]))
    facts = [
        (t("settings.status.version"), str(bundle.get("version") or "—")),
        (t("settings.status.review"), f"{float(thresholds.get('review_threshold') or 0):.6f}"),
        (t("settings.status.block"), f"{float(thresholds.get('block_threshold') or 0):.6f}"),
        (t("settings.status.ollama"), _yes_no(reachable)),
        (t("settings.status.models"), _yes_no(found)),
        (t("settings.status.records"), f"{count_decisions():,}"),
        (t("settings.status.offline"), _yes_no(_offline())),
    ]
    cells = "".join(
        f'<div class="fact"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
        for label, value in facts
    )
    st.markdown(f'<div class="profile-grid">{cells}</div>', unsafe_allow_html=True)


def _restore() -> None:
    cleaned = save_settings(defaults())
    st.session_state.app_settings = cleaned
    st.session_state["settings_language"] = cleaned["language"]
    st.session_state["settings_analyst"] = cleaned["analyst_name"]
    st.session_state["show_demo_cases"] = bool(cleaned["show_demo_cases"])
    st.session_state["settings_amount"] = cleaned["amount_format"]
    st.session_state["settings_date"] = cleaned["date_format"]
    st.session_state["settings_qr"] = int(cleaned["qr_expiry_minutes"])
    st.session_state["settings_assistant"] = bool(cleaned["assistant_enabled"])
    st.session_state["settings_model"] = cleaned["chat_model"]
    st.session_state["settings_length"] = cleaned["answer_length"]
    st.toast(t("settings.restored"))
    st.rerun()


def render() -> None:
    _prime()
    bundle = shell("settings", t("nav.settings"), t("settings.subtitle"))
    with st.container(border=True):
        language = st.radio(
            t("settings.language"),
            ["en", "fr", "ar"],
            format_func=lambda code: t(f"settings.lang.{code}"),
            horizontal=True,
            key="settings_language",
        )
        if language == "ar" and not arabic_fonts_ready():
            st.warning(t("settings.font_missing"))
        st.text_input(t("settings.analyst"), key="settings_analyst")
        st.toggle(t("settings.demo"), key="show_demo_cases")
        amount_col, date_col = st.columns(2)
        amount_col.radio(
            t("settings.amount"),
            ["comma", "space"],
            format_func=lambda code: ltr_run(t(f"settings.amount.{code}")),
            key="settings_amount",
        )
        date_col.radio(
            t("settings.date"),
            ["day_mon", "dmy", "iso"],
            format_func=lambda code: ltr_run(t(f"settings.date.{code}")),
            key="settings_date",
        )
        st.number_input(t("settings.qr"), min_value=1, max_value=120, step=1, key="settings_qr")

    with st.container(border=True):
        st.markdown(f'<div class="card-title">{escape(t("settings.assistant"))}</div>', unsafe_allow_html=True)
        st.toggle(t("settings.assistant_on"), key="settings_assistant")
        st.text_input(t("settings.model"), key="settings_model")
        st.radio(
            t("settings.length"),
            ["short", "detailed"],
            format_func=lambda code: t(f"settings.length.{code}"),
            horizontal=True,
            key="settings_length",
        )

    with st.container(border=True):
        st.markdown(f'<div class="card-title">{escape(t("settings.phone"))}</div>', unsafe_allow_html=True)
        st.caption(t("settings.phone.body"))
        host = local_ipv4()
        address = phone_url(host)
        pairs = (
            (t("settings.phone.ip"), ltr_run(host)),
            (t("settings.phone.url"), ltr_run(address)),
        )
        cells = "".join(
            f'<div class="fact"><span>{escape(label)}</span><strong class="ltr">{escape(value)}</strong></div>'
            for label, value in pairs
        )
        st.markdown(f'<div class="profile-grid">{cells}</div>', unsafe_allow_html=True)
        st.image(phone_qr_png(address), width=220)

    with st.container(border=True):
        st.markdown(f'<div class="card-title">{escape(t("settings.status"))}</div>', unsafe_allow_html=True)
        _status(bundle)

    @st.dialog(t("settings.reset_title"))
    def _confirm_reset() -> None:
        st.write(t("settings.reset_body"))
        yes, no = st.columns(2)
        if yes.button(t("settings.reset_confirm"), width="stretch"):
            from src.seed_db import seed

            with st.spinner(t("settings.resetting")):
                seed()
            st.toast(t("settings.reset_done"))
            st.rerun()
        if no.button(t("settings.reset_cancel"), width="stretch"):
            st.rerun()

    reset_col, save_col, restore_col = st.columns(3)
    if reset_col.button(t("settings.reset"), width="stretch"):
        _confirm_reset()
    if save_col.button(t("settings.save"), type="primary", width="stretch"):
        save_settings(current_settings())
        st.toast(t("settings.saved"))
    if restore_col.button(t("settings.restore"), width="stretch", on_click=_restore):
        pass


guard(render)
