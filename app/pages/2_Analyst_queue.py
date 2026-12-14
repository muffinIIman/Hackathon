"""Open review cases, plus simulated dispositions kept visible."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import icon_path

st.set_page_config(
    page_title="Analyst queue",
    page_icon=icon_path("queue"),
    layout="wide",
)

from app.common import reason_chips, shell, simulated_tag
from src.db import get_review_queue, list_log_rows, record_disposition


def _act(transaction_id: str, disposition: str, analyst: str, note: str) -> None:
    if not analyst.strip():
        st.error("Enter the analyst name before recording a disposition.")
        return
    record_disposition(
        transaction_id,
        disposition,
        analyst=analyst.strip(),
        note=note,
        is_simulated=0,
    )
    st.session_state.pop(f"open_{transaction_id}", None)
    st.rerun()


def _case(item: dict) -> None:
    payment = item["payment"]
    transaction_id = item["transaction_id"]
    when = pd.Timestamp(payment["timestamp"]).strftime("%Y-%m-%d %H:%M")
    amount = float(payment.get("amount_dzd") or 0)
    with st.container(border=True):
        st.markdown(
            '<div class="q-top">'
            f'<div class="q-payer">{escape(str(payment.get("payer_id")))} · '
            f'{escape(str(payment.get("payer_home_wilaya") or "—"))}</div>'
            f'<div class="q-score">{float(item["score"]):.4f}</div>'
            "</div>"
            f'<div class="q-meta">{amount:,.0f} DZD · {escape(str(payment.get("merchant_category") or "—"))} · {when}</div>',
            unsafe_allow_html=True,
        )
        reason_chips(item["reasons"], tone="grey")
        fraud, legit, escalate = st.columns(3)
        with fraud:
            st.markdown('<span class="slot-fraud"></span>', unsafe_allow_html=True)
            open_fraud = st.button("Fraud", key=f"cf_{transaction_id}", width="stretch")
        with legit:
            st.markdown('<span class="slot-legit"></span>', unsafe_allow_html=True)
            open_legit = st.button("Legitimate", key=f"leg_{transaction_id}", width="stretch")
        with escalate:
            st.markdown('<span class="slot-escalate"></span>', unsafe_allow_html=True)
            open_esc = st.button("Escalate", key=f"esc_{transaction_id}", width="stretch")
        if open_fraud:
            st.session_state[f"open_{transaction_id}"] = "confirmed_fraud"
        elif open_legit:
            st.session_state[f"open_{transaction_id}"] = "legitimate"
        elif open_esc:
            st.session_state[f"open_{transaction_id}"] = "escalated"
        pending = st.session_state.get(f"open_{transaction_id}")
        if pending:
            analyst = st.text_input("Analyst name", key=f"analyst_{transaction_id}")
            note = st.text_input("Note", key=f"note_{transaction_id}")
            if st.button("Record", key=f"rec_{transaction_id}", width="stretch"):
                _act(transaction_id, pending, analyst, note)


def render() -> None:
    shell("queue", "Analyst queue", "Open reviews, highest score first")
    queue = get_review_queue()
    if not queue:
        st.info("No review case is waiting.")
    for start in range(0, len(queue), 3):
        columns = st.columns(3)
        for column, item in zip(columns, queue[start : start + 3]):
            with column:
                _case(item)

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


render()
