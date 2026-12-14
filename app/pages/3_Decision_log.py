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

from app.common import payment_clocks, section_title, shell
from src.db import list_log_rows
from src.explain import reason_text

_RULES = ("BURST", "ATO", "YOUNG_MERCHANT_SPIKE", "HARD_BLOCK")
_DECISION_STYLE = {
    "approve": "color: #34D399; font-weight: 700",
    "review": "color: #FBBF24; font-weight: 700",
    "block": "color: #F87171; font-weight: 700",
}
_SCORE_STYLE = 'font-family: ui-monospace, "Cascadia Mono", "Segoe UI Mono", monospace'
_MUTED = "color: #64748B"


def _rule_names(rules_fired: list) -> str:
    return ", ".join(rule["name"] for rule in rules_fired)


def _analyst_label(row: dict) -> str:
    analyst = (row["analyst"] or "").strip()
    if analyst:
        return analyst
    if row["decision"] == "review" and not row["disposition"]:
        return "Pending"
    return "—"


def _paint_decision(value: str) -> str:
    return _DECISION_STYLE.get(value, "")


def _paint_score(_: object) -> str:
    return _SCORE_STYLE


def _paint_analyst(value: str) -> str:
    if value in {"Pending", "—"}:
        return _MUTED
    return ""


def _paint_amount(_: object) -> str:
    return _SCORE_STYLE + "; text-align: right"


def _clock(stamp: str) -> tuple[str, str]:
    text = str(stamp).replace("T", " ")
    return text[:16], text[:10]


def _short_reason(reasons: list) -> tuple[str, str]:
    if not reasons:
        return "—", "—"
    full = reason_text(reasons[0]).strip() or "—"
    if len(full) <= 64:
        return full, full
    return full[:63].rstrip() + "…", full


def render() -> None:
    shell("log", "Decision log", "Every scored payment in the local log")
    rows = list_log_rows()
    clocks = payment_clocks()
    built = []
    for row in rows:
        when, day = _clock(clocks.get(row["transaction_id"]) or row["scored_at"])
        short, full = _short_reason(row["reasons"])
        built.append(
            {
                "date": day,
                "Time": when,
                "Payer": row["payer_id"],
                "Amount": f"{float(row['amount_dzd']):,.2f} DZD",
                "Score": f"{float(row['score']):.4f}",
                "Decision": row["decision"],
                "Reason": short,
                "Analyst": _analyst_label(row),
                "rules_fired": _rule_names(row["rules_fired"]),
                "disposition": row["disposition"] or "",
                "Scored at": str(row["scored_at"]).replace("T", " "),
                "Reason full": full,
            }
        )
    frame = pd.DataFrame(built)
    with st.container(border=True):
        header = st.empty()
        if frame.empty:
            with header.container():
                section_title("Decision log")
            st.info("The decision log is empty. Score a payment or run the seed.")
            return

        filters = st.columns(5)
        decision = filters[0].selectbox("Decision", ["All", "approve", "review", "block"])
        date_choice = filters[1].selectbox("Date", ["All", *sorted(frame["date"].unique())])
        payer = filters[2].text_input("Payer")
        rule = filters[3].selectbox("Rule fired", ["All", *_RULES])
        disposition = filters[4].selectbox(
            "Disposition",
            ["All", "none", "confirmed_fraud", "legitimate", "escalated"],
        )

        view = frame
        if decision != "All":
            view = view.loc[view["Decision"] == decision]
        if date_choice != "All":
            view = view.loc[view["date"] == date_choice]
        if payer.strip():
            view = view.loc[view["Payer"].str.contains(payer.strip(), regex=False)]
        if rule != "All":
            view = view.loc[view["rules_fired"].str.contains(rule, regex=False)]
        if disposition == "none":
            view = view.loc[view["disposition"] == ""]
        elif disposition != "All":
            view = view.loc[view["disposition"] == disposition]

        shown = view.loc[:, ["Time", "Payer", "Amount", "Score", "Decision", "Reason", "Analyst"]]
        download = view.loc[
            :,
            ["Time", "Payer", "Amount", "Score", "Decision", "Reason full", "Analyst", "Scored at"],
        ].rename(columns={"Reason full": "Reason"})
        with header.container():
            title_col, download_col = st.columns([3, 1], vertical_alignment="center")
            with title_col:
                section_title(f"Decision log · {len(shown):,}")
            with download_col:
                st.download_button(
                    "Download CSV",
                    data=download.to_csv(index=False).encode("utf-8"),
                    file_name="decisions.csv",
                    mime="text/csv",
                    width="stretch",
                )
        pd.set_option("styler.render.max_elements", max(int(shown.size), 1))
        styled = (
            shown.style.map(_paint_decision, subset=["Decision"])
            .map(_paint_score, subset=["Score"])
            .map(_paint_amount, subset=["Amount"])
            .map(_paint_analyst, subset=["Analyst"])
        )
        st.dataframe(styled, hide_index=True, height=560, width="stretch")


render()
