"""Open review cases, plus simulated dispositions kept visible."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page

configure_page("Analyst queue")

from app.common import (
    format_when,
    guard,
    is_demo_case,
    money,
    open_explanation,
    reason_bars,
    review_origin,
    shell,
    simulated_tag,
    visible_reviews,
)
from src.db import list_log_rows, record_disposition


_TOAST = {
    "confirmed_fraud": "Marked as fraud. The case left the queue.",
    "legitimate": "Marked as legitimate. The case left the queue.",
    "escalated": "Escalated. This case stays open.",
}


def _case(item: dict) -> None:
    payment = item["payment"]
    transaction_id = item["transaction_id"]
    when = format_when(payment["timestamp"])
    amount = money(float(payment.get("amount_dzd") or 0))
    tone, origin = review_origin(item)
    demo = '<span class="origin-tag demo">DEMO</span>' if is_demo_case(item) else ""
    with st.container(border=True):
        st.markdown(
            '<div class="queue-card"></div>'
            '<div class="q-top">'
            f'<div class="q-payer">{escape(str(payment.get("payer_id")))} · '
            f'{escape(str(payment.get("payer_home_wilaya") or "—"))}</div>'
            f'<div class="q-score">{float(item["score"]):.4f}</div>'
            "</div>"
            f'<div class="q-meta">{escape(amount)} · {escape(str(payment.get("merchant_category") or "—"))} · {escape(when)}</div>'
            '<div class="tag-row">'
            f'<span class="origin-tag {tone}">{escape(origin)}</span>'
            f"{demo}</div>",
            unsafe_allow_html=True,
        )
        reason_bars(item["reasons"])
        st.markdown('<div class="queue-actions"></div>', unsafe_allow_html=True)
        busy = st.session_state.get("queue_saving") is not None
        fraud, legit, escalate = st.columns(3)
        with fraud:
            st.markdown('<span class="slot-fraud"></span>', unsafe_allow_html=True)
            open_fraud = st.button("Fraud", key=f"cf_{transaction_id}", width="stretch", disabled=busy)
        with legit:
            st.markdown('<span class="slot-legit"></span>', unsafe_allow_html=True)
            open_legit = st.button(
                "Legitimate", key=f"leg_{transaction_id}", width="stretch", disabled=busy
            )
        with escalate:
            st.markdown('<span class="slot-escalate"></span>', unsafe_allow_html=True)
            open_esc = st.button(
                "Escalate", key=f"esc_{transaction_id}", width="stretch", disabled=busy
            )
        if st.button(
            "Explain this decision",
            key=f"explain_q_{transaction_id}",
            width="stretch",
            disabled=busy,
        ):
            open_explanation(item)
        if not busy:
            if open_fraud:
                st.session_state[f"open_{transaction_id}"] = "confirmed_fraud"
            elif open_legit:
                st.session_state[f"open_{transaction_id}"] = "legitimate"
            elif open_esc:
                st.session_state[f"open_{transaction_id}"] = "escalated"
        pending = st.session_state.get(f"open_{transaction_id}")
        if pending:
            analyst = st.text_input(
                "Analyst name",
                key=f"analyst_{transaction_id}",
                disabled=busy,
                persist_state="session",
            )
            note = st.text_input(
                "Note (optional)",
                key=f"note_{transaction_id}",
                disabled=busy,
                persist_state="session",
            )
            name_msg = st.empty()
            confirm, cancel = st.columns(2)
            do_confirm = confirm.button(
                "Confirm", key=f"rec_{transaction_id}", width="stretch", disabled=busy
            )
            do_cancel = cancel.button(
                "Cancel", key=f"cancel_{transaction_id}", width="stretch", disabled=busy
            )
            if do_cancel:
                st.session_state.pop(f"open_{transaction_id}", None)
                st.rerun()
            if do_confirm:
                if not analyst.strip():
                    name_msg.markdown(
                        '<div class="field-error">Enter the analyst name.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.session_state["queue_saving"] = {
                        "transaction_id": transaction_id,
                        "disposition": pending,
                        "analyst": analyst.strip(),
                        "note": note or "",
                    }
                    st.rerun()


def render() -> None:
    shell("queue", "Analyst queue", "Open reviews, highest score first")
    show_demo = st.toggle(
        "Show demo cases", value=True, key="show_demo_cases", persist_state="session"
    )
    queue = visible_reviews(show_demo)
    if not queue:
        st.info("No open reviews — the queue is clear")
    for start in range(0, len(queue), 3):
        columns = st.columns(3)
        for column, item in zip(columns, queue[start : start + 3]):
            with column:
                _case(item)

    job = st.session_state.get("queue_saving")
    if isinstance(job, dict):
        record_disposition(
            job["transaction_id"],
            job["disposition"],
            analyst=job["analyst"],
            note=job["note"],
            is_simulated=0,
        )
        st.session_state.pop(f"open_{job['transaction_id']}", None)
        st.session_state.pop("queue_saving", None)
        st.toast(_TOAST[job["disposition"]])
        st.rerun()

    simulated = [row for row in list_log_rows() if int(row["is_simulated"] or 0) == 1]
    if not simulated:
        return
    st.markdown('<div class="card-title" style="margin-top:8px">Simulated dispositions</div>', unsafe_allow_html=True)
    for start in range(0, len(simulated), 3):
        columns = st.columns(3)
        for column, row in zip(columns, simulated[start : start + 3]):
            with column:
                with st.container(border=True):
                    simulated_tag()
                    st.markdown(
                        f'<div class="q-payer">{escape(str(row["transaction_id"]))}</div>'
                        f'<div class="q-meta">{escape(str(row["disposition"]))} · '
                        f'score {float(row["score"]):.4f} · {escape(str(row["payer_id"]))}</div>',
                        unsafe_allow_html=True,
                    )
                    if row["note"]:
                        st.caption(row["note"])


guard(render)
