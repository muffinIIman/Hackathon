"""Local assistant. Answers stay on this machine."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page

configure_page("nav.assistant")

from app.common import guard, shell
from app.i18n import t
from app.settings_store import current_settings
from src.rag.chat import AnswerStream

_SUGGESTIONS = ("assistant.q1", "assistant.q2", "assistant.q3", "assistant.q4")


def _chip_names(sources: list) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for item in sources or []:
        raw = item.get("source") if isinstance(item, dict) else item
        name = str(raw or "").replace("\\", "/").rsplit("/", 1)[-1]
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _meta(sources: list, mode: str) -> None:
    chips = "".join(
        f'<span class="pill mono">{escape(name)}</span>' for name in _chip_names(sources)
    )
    if mode == "llm":
        tag = f'<span class="pill">{escape(t("assistant.mode.llm"))}</span>'
    elif mode == "fallback":
        tag = f'<span class="pill synth">{escape(t("assistant.mode.fallback"))}</span>'
    else:
        tag = ""
    if chips or tag:
        st.markdown(f'<div class="tag-row">{chips}{tag}</div>', unsafe_allow_html=True)


def _show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message.get("content") or "")
        if message["role"] == "assistant":
            _meta(message.get("sources") or [], str(message.get("mode") or ""))


def render() -> None:
    settings = current_settings()
    shell("assistant", t("nav.assistant"), t("assistant.subtitle"))
    if settings.get("language") == "ar":
        st.info(t("assistant.ar_note"))
    history = st.session_state.setdefault("assistant_messages", [])
    if st.button(t("assistant.clear"), width="stretch"):
        st.session_state["assistant_messages"] = []
        st.session_state.pop("assistant_pending", None)
        st.rerun()
    if not settings.get("assistant_enabled", True):
        st.info(t("assistant.off"))
        for message in history:
            _show(message)
        return
    language = "fr" if settings.get("language") == "fr" else "en"

    suggestions = st.columns(2)
    for index, key in enumerate(_SUGGESTIONS):
        question = t(key)
        if suggestions[index % 2].button(question, key=f"suggest_{index}", width="stretch"):
            st.session_state["assistant_pending"] = {
                "question": question,
                "decision_context": None,
            }
            st.rerun()

    for message in history:
        _show(message)

    typed = st.chat_input(t("assistant.placeholder"))
    pending = st.session_state.pop("assistant_pending", None)
    question = (typed or "").strip()
    context = None
    if not question and isinstance(pending, dict):
        question = str(pending.get("question") or "").strip()
        context = pending.get("decision_context")
    if not question:
        return

    history.append({"role": "user", "content": question})
    _show(history[-1])
    stream = AnswerStream(
        question,
        history=history[:-1],
        decision_context=context if isinstance(context, dict) else None,
        language=language,
        model=str(settings.get("chat_model") or ""),
        answer_length=str(settings.get("answer_length") or "short"),
    )
    with st.chat_message("assistant"):
        st.write_stream(stream)
        _meta(stream.sources, stream.mode)
    history.append(
        {
            "role": "assistant",
            "content": stream.answer,
            "sources": _chip_names(stream.sources),
            "mode": stream.mode,
        }
    )


guard(render)
