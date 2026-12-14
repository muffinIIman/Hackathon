"""Open review cases, plus simulated dispositions kept visible."""
from __future__ import annotations

import sys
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

from app.common import (
    DECISION_COLOR,
    console_header,
    reason_chips,
    recent_payments,
    rule_cards,
    section_title,
    simulated_tag,
)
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
    st.rerun()


def _recent_table(bundle: dict, payer_id: str, when: pd.Timestamp) -> None:
    recent = recent_payments(bundle, payer_id, when)
    if recent.empty:
        st.caption("No earlier payment for this payer.")
        return
    table = pd.DataFrame(
        {
            "date": pd.to_datetime(recent["timestamp"]).dt.strftime("%Y-%m-%d %H:%M"),
            "amount": recent["amount_dzd"].astype(float).round(0),
            "merchant": recent["merchant_id"].astype(str),
            "category": recent["merchant_category"].astype(str),
        }
    ).iloc[::-1]
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "date": "Date",
            "amount": st.column_config.NumberColumn("Amount (DZD)", format="%.0f"),
            "merchant": "Merchant",
            "category": "Category",
        },
    )


def render() -> None:
    bundle = console_header()
    section_title("Analyst queue")
    queue = get_review_queue()
    st.caption(f"{len(queue)} open review case{'s' if len(queue) != 1 else ''}. Highest score first.")
    if not queue:
        st.info("No review case is waiting. Cases with a final disposition are listed below.")
    for item in queue:
        payment = item["payment"]
        transaction_id = item["transaction_id"]
        color = DECISION_COLOR["review"]
        with st.container(border=True):
            info_col, score_col = st.columns([4, 1], vertical_alignment="center")
            with info_col:
                amount = float(payment.get("amount_dzd") or 0)
                st.markdown(f"**{transaction_id}**")
                st.caption(
                    f"{payment.get('payer_id')} · {payment.get('payer_home_wilaya')} · "
                    f"{amount:,.0f} DZD · {payment.get('merchant_id')} · "
                    f"{payment.get('merchant_category')} · device {payment.get('device_id') or 'missing'}"
                )
                st.caption(f"{payment.get('timestamp')} · model decision {item['model_decision']}")
            with score_col:
                st.markdown(
                    f'<div class="score-flag" style="background:{color}">'
                    f'<div class="num">{float(item["score"]):.4f}</div>'
                    f'<div class="word">REVIEW</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            reason_chips(item["reasons"])
            rule_cards(item["rules_fired"])
            st.caption("Last 10 payments")
            _recent_table(bundle, payment["payer_id"], pd.Timestamp(payment["timestamp"]))
            name_col, note_col = st.columns([1, 2])
            analyst = name_col.text_input("Analyst name", key=f"analyst_{transaction_id}")
            note = note_col.text_input("Note", key=f"note_{transaction_id}")
            confirm, legit, escalated = st.columns(3)
            if confirm.button("Confirmed fraud", key=f"cf_{transaction_id}"):
                _act(transaction_id, "confirmed_fraud", analyst, note)
            if legit.button("Legitimate", key=f"leg_{transaction_id}"):
                _act(transaction_id, "legitimate", analyst, note)
            if escalated.button("Escalated", key=f"esc_{transaction_id}"):
                _act(transaction_id, "escalated", analyst, note)

    section_title("Simulated dispositions")
    simulated = [row for row in list_log_rows() if int(row["is_simulated"] or 0) == 1]
    if not simulated:
        st.caption("No simulated disposition in the log.")
        return
    for row in simulated:
        with st.container(border=True):
            simulated_tag()
            st.write(
                f"**{row['transaction_id']}** — {row['disposition']} "
                f"(score {row['score']:.4f}, payer {row['payer_id']}, analyst {row['analyst']})"
            )
            if row["note"]:
                st.caption(row["note"])


render()
