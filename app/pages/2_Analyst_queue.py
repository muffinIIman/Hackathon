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

from app.common import page_header, recent_payments, runtime, simulated_tag, synthetic_banner
from src.db import get_review_queue, list_log_rows, record_disposition


def _payment_details(payment: dict, score: float, model_decision: str) -> None:
    rows = {
        "Transaction": payment.get("transaction_id"),
        "When": payment.get("timestamp"),
        "Payer": payment.get("payer_id"),
        "Payer home wilaya": payment.get("payer_home_wilaya"),
        "Merchant": payment.get("merchant_id"),
        "Merchant wilaya": payment.get("merchant_wilaya"),
        "Category": payment.get("merchant_category"),
        "Amount (DZD)": payment.get("amount_dzd"),
        "Device": payment.get("device_id", "missing"),
        "Score": f"{score:.6f}",
        "Model decision": model_decision,
    }
    for label, value in rows.items():
        st.write(f"**{label}:** {value}")


def _reasons_and_rules(reasons: list, rules_fired: list) -> None:
    st.subheader("Reasons")
    if reasons:
        for text in reasons:
            st.write(f"- {text}")
    else:
        st.write("No plain-language reason.")
    st.subheader("Rules fired")
    if rules_fired:
        for rule in rules_fired:
            st.write(f"**{rule['name']}** ({rule['severity']}): {rule['text']}")
    else:
        st.write("No rule fired.")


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


def render() -> None:
    page_header("Analyst queue", "queue")
    synthetic_banner()
    bundle = runtime()
    queue = get_review_queue()
    st.subheader(f"Open reviews ({len(queue)})")
    if not queue:
        st.info("No review case is waiting. Cases with a final disposition are listed below.")
    for item in queue:
        payment = item["payment"]
        transaction_id = item["transaction_id"]
        st.markdown(f"### {transaction_id}")
        _payment_details(payment, item["score"], item["model_decision"])
        _reasons_and_rules(item["reasons"], item["rules_fired"])
        when = pd.Timestamp(payment["timestamp"])
        st.subheader("This payer's last 10 payments")
        recent = recent_payments(bundle, payment["payer_id"], when)
        if recent.empty:
            st.write("No earlier payment for this payer.")
        else:
            st.dataframe(recent, hide_index=True)
        analyst = st.text_input("Analyst name", key=f"analyst_{transaction_id}")
        note = st.text_area("Note", key=f"note_{transaction_id}")
        confirm, legit, escalated = st.columns(3)
        if confirm.button("Confirmed fraud", key=f"cf_{transaction_id}"):
            _act(transaction_id, "confirmed_fraud", analyst, note)
        if legit.button("Legitimate", key=f"leg_{transaction_id}"):
            _act(transaction_id, "legitimate", analyst, note)
        if escalated.button("Escalated", key=f"esc_{transaction_id}"):
            _act(transaction_id, "escalated", analyst, note)
        st.divider()

    st.subheader("Simulated dispositions")
    simulated = [
        row
        for row in list_log_rows()
        if int(row["is_simulated"] or 0) == 1
    ]
    if not simulated:
        st.write("No simulated disposition in the log.")
        return
    for row in simulated:
        simulated_tag()
        st.write(
            f"**{row['transaction_id']}** — {row['disposition']} "
            f"(score {row['score']:.6f}, payer {row['payer_id']}, analyst {row['analyst']})"
        )
        if row["note"]:
            st.caption(row["note"])


render()
