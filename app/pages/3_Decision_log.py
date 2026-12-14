"""Filterable decision log with a local CSV download."""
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
    page_title="Decision log",
    page_icon=icon_path("log"),
    layout="wide",
)

from app.common import page_header, synthetic_banner
from src.db import list_log_rows

_RULES = ("BURST", "ATO", "YOUNG_MERCHANT_SPIKE", "HARD_BLOCK")


def _rule_names(rules_fired: list) -> str:
    return ", ".join(rule["name"] for rule in rules_fired)


def render() -> None:
    page_header("Decision log", "log")
    synthetic_banner()
    rows = list_log_rows()
    frame = pd.DataFrame(
        [
            {
                "scored_at": row["scored_at"],
                "date": str(row["scored_at"])[:10],
                "transaction_id": row["transaction_id"],
                "payer_id": row["payer_id"],
                "merchant_id": row["merchant_id"],
                "amount_dzd": row["amount_dzd"],
                "decision": row["decision"],
                "score": row["score"],
                "model_decision": row["model_decision"],
                "rules_fired": _rule_names(row["rules_fired"]),
                "disposition": row["disposition"] or "",
                "analyst": row["analyst"] or "",
                "is_simulated": int(row["is_simulated"] or 0),
                "note": row["note"] or "",
            }
            for row in rows
        ]
    )
    if frame.empty:
        st.info("The decision log is empty. Score a payment or run the seed.")
        return

    decision = st.selectbox("Decision", ["All", "approve", "review", "block"])
    payer = st.text_input("Payer")
    rule = st.selectbox("Rule fired", ["All", *_RULES])
    disposition = st.selectbox(
        "Disposition",
        ["All", "none", "confirmed_fraud", "legitimate", "escalated"],
    )
    only_day = st.checkbox("Only one day")
    day = st.date_input("Date")

    view = frame
    if decision != "All":
        view = view.loc[view["decision"] == decision]
    if payer.strip():
        view = view.loc[view["payer_id"].str.contains(payer.strip(), regex=False)]
    if rule != "All":
        view = view.loc[view["rules_fired"].str.contains(rule, regex=False)]
    if disposition == "none":
        view = view.loc[view["disposition"] == ""]
    elif disposition != "All":
        view = view.loc[view["disposition"] == disposition]
    if only_day:
        view = view.loc[view["date"] == day.isoformat()]

    st.caption(f"{len(view):,} payments")
    st.dataframe(view, hide_index=True)
    st.download_button(
        "Download CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="decisions.csv",
        mime="text/csv",
    )


render()
