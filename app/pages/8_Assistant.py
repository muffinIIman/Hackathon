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

configure_page("Assistant")

from app.common import guard, shell
from src.rag.chat import AnswerStream

_SUGGESTIONS = (
    "What does review mean?",
    "How is a tampered QR detected?",
    "What does the BURST rule do?",
    "Does data leave this laptop?",
)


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
        tag = '<span class="pill">LLM</span>'
    elif mode == "fallback":
        tag = '<span class="pill synth">Fallback</span>'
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
    shell("assistant", "Assistant", "Answers from the notes on this laptop")
    history = st.session_state.setdefault("assistant_messages", [])
    controls = st.columns([3, 1], vertical_alignment="center")
    with controls[0]:
        language_label = st.radio(
            "Language",
            ["English", "Français"],
            horizontal=True,
            key="assistant_language",
            persist_state="session",
        )
    with controls[1]:
        if st.button("Clear chat", width="stretch"):
            st.session_state["assistant_messages"] = []
            st.session_state.pop("assistant_pending", None)
            st.rerun()
    language = "fr" if language_label == "Français" else "en"

    suggestions = st.columns(2)
    for index, question in enumerate(_SUGGESTIONS):
        if suggestions[index % 2].button(question, key=f"suggest_{index}", width="stretch"):
            st.session_state["assistant_pending"] = {
                "question": question,
                "decision_context": None,
            }
            st.rerun()

    for message in history:
        _show(message)

    typed = st.chat_input("Ask about the console")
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
