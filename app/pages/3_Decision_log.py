"""Filterable decision log with a local CSV download."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import configure_page

configure_page("nav.log")

from app.common import (
    decision_label,
    format_day,
    format_when,
    guard,
    money,
    open_explanation,
    payment_clocks,
    section_title,
    shell,
)
from app.i18n import t
from app.watch_badge import badge_label
from src.db import latest_watch_map, list_log_rows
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
        return t("log.pending")
    return "—"


def _paint_decision(value: str) -> str:
    for code, style in _DECISION_STYLE.items():
        if value == code or value == decision_label(code):
            return style
    return ""


def _paint_score(_: object) -> str:
    return _SCORE_STYLE


def _paint_analyst(value: str) -> str:
    if value in {t("log.pending"), "—"}:
        return _MUTED
    return ""


def _paint_amount(_: object) -> str:
    return _SCORE_STYLE + "; text-align: right"


def _clock(stamp: str) -> tuple[str, str, str]:
    parsed = pd.Timestamp(stamp)
    if pd.isna(parsed):
        return "—", "—", ""
    day_key = parsed.strftime("%Y-%m-%d")
    day_label = format_day(parsed)
    return format_when(parsed), day_label, day_key


def _clear_filters() -> None:
    st.session_state["log_decision"] = "All"
    st.session_state["log_date"] = "All"
    st.session_state["log_payer"] = ""
    st.session_state["log_rule"] = "All"
    st.session_state["log_disposition"] = "All"
    st.session_state["log_shown"] = 50
    st.session_state["log_filter_sig"] = ("All", "All", "", "All", "All")


def _short_reason(reasons: list) -> tuple[str, str]:
    if not reasons:
        return "—", "—"
    full = reason_text(reasons[0]).strip() or "—"
    if len(full) <= 64:
        return full, full
    return full[:63].rstrip() + "…", full


def render() -> None:
    shell("log", t("nav.log"), t("log.subtitle"))
    rows = list_log_rows()
    marks = latest_watch_map()
    clocks = payment_clocks()
    built = []
    for row in rows:
        when, day_label, day_key = _clock(clocks.get(row["transaction_id"]) or row["scored_at"])
        short, full = _short_reason(row["reasons"])
        built.append(
            {
                "tx": row["transaction_id"],
                "day_key": day_key,
                "day_label": day_label,
                "Time": when,
                "Payer": row["payer_id"],
                "Watch": badge_label(
                    marks,
                    [
                        ("payer", row["payer_id"]),
                        ("device", row.get("device_id")),
                        ("merchant", row["merchant_id"]),
                    ],
                ),
                "Amount": money(float(row["amount_dzd"])),
                "Score": f"{float(row['score']):.4f}",
                "Decision": row["decision"],
                "DecisionLabel": decision_label(str(row["decision"])),
                "Reason": short,
                "Analyst": _analyst_label(row),
                "rules_fired": _rule_names(row["rules_fired"]),
                "disposition": row["disposition"] or "",
                "Scored at": str(row["scored_at"]).replace("T", " "),
                "reason_full": full,
            }
        )
    frame = pd.DataFrame(built)
    with st.container(border=True):
        header = st.empty()
        if frame.empty:
            with header.container():
                section_title(t("nav.log"))
            st.info(t("log.empty"))
            return

        day_order = (
            frame.loc[:, ["day_key", "day_label"]]
            .drop_duplicates()
            .sort_values("day_key")
        )
        day_labels = [label for label in day_order["day_label"].tolist() if label and label != "—"]
        date_options = ["All", *day_labels]
        if st.session_state.get("log_date") not in date_options:
            st.session_state["log_date"] = "All"

        filters = st.columns(5)
        decision = filters[0].selectbox(
            t("log.decision"),
            ["All", "approve", "review", "block"],
            format_func=lambda value: t("choice.all") if value == "All" else t(f"decision.{value}"),
            key="log_decision",
            persist_state="session",
        )
        date_choice = filters[1].selectbox(
            t("log.date"),
            date_options,
            format_func=lambda value: t("choice.all") if value == "All" else value,
            key="log_date",
            persist_state="session",
        )
        payer = filters[2].text_input(t("log.payer"), key="log_payer", persist_state="session")
        rule = filters[3].selectbox(
            t("log.rule"),
            ["All", *_RULES],
            format_func=lambda value: t("choice.all") if value == "All" else value,
            key="log_rule",
            persist_state="session",
        )
        disposition = filters[4].selectbox(
            t("log.disposition"),
            ["All", "none", "confirmed_fraud", "legitimate", "escalated"],
            format_func=lambda value: (
                t("choice.all")
                if value == "All"
                else t("choice.none")
                if value == "none"
                else t(f"choice.disposition.{value}")
            ),
            key="log_disposition",
            persist_state="session",
        )

        view = frame
        if decision != "All":
            view = view.loc[view["Decision"] == decision]
        if date_choice != "All":
            view = view.loc[view["day_label"] == date_choice]
        if payer.strip():
            view = view.loc[view["Payer"].str.contains(payer.strip(), regex=False)]
        if rule != "All":
            view = view.loc[view["rules_fired"].str.contains(rule, regex=False)]
        if disposition == "none":
            view = view.loc[view["disposition"] == ""]
        elif disposition != "All":
            view = view.loc[view["disposition"] == disposition]

        signature = (decision, date_choice, payer.strip(), rule, disposition)
        if st.session_state.get("log_filter_sig") != signature:
            st.session_state["log_shown"] = 50
        st.session_state["log_filter_sig"] = signature
        limit = int(st.session_state.get("log_shown", 50))
        visible = view.iloc[:limit]
        shown = visible.loc[:, ["Time", "Payer", "Watch", "Amount", "Score", "DecisionLabel", "Reason", "Analyst"]]
        header_map = {
            "Time": t("col.time"),
            "Payer": t("col.payer"),
            "Watch": t("watch.status"),
            "Amount": t("col.amount"),
            "Score": t("col.score"),
            "Decision": t("col.decision"),
            "DecisionLabel": t("col.decision"),
            "Reason": t("col.reason"),
            "Analyst": t("col.analyst"),
            "Scored at": t("col.scored_at"),
        }
        download = view.loc[
            :,
            ["Time", "Payer", "Amount", "Score", "DecisionLabel", "reason_full", "Analyst", "Scored at"],
        ].rename(columns={"reason_full": header_map["Reason"], **header_map})
        with header.container():
            title_col, clear_col, download_col = st.columns([2.2, 1, 1], vertical_alignment="center")
            with title_col:
                section_title(t("log.title_count", n=f"{len(view):,}"))
            with clear_col:
                st.button(t("log.clear"), width="stretch", on_click=_clear_filters)
            with download_col:
                st.download_button(
                    t("log.download"),
                    data=download.to_csv(index=False).encode("utf-8"),
                    file_name="decisions.csv",
                    mime="text/csv",
                    width="stretch",
                )
        if view.empty:
            st.info(t("log.no_match"))
            return
        note_col, more_col = st.columns([3.2, 1], vertical_alignment="center")
        with note_col:
            st.caption(t("log.showing", shown=f"{len(shown):,}", total=f"{len(view):,}"))
        pd.set_option("styler.render.max_elements", max(int(shown.size), 1))
        labeled = shown.rename(columns=header_map)
        styled = (
            labeled.style.map(_paint_decision, subset=[header_map["Decision"]])
            .map(_paint_score, subset=[header_map["Score"]])
            .map(_paint_amount, subset=[header_map["Amount"]])
            .map(_paint_analyst, subset=[header_map["Analyst"]])
        )
        st.dataframe(styled, hide_index=True, height=560, width="stretch")
        if len(view) > len(shown):
            with more_col:
                if st.button(t("log.more"), width="stretch"):
                    st.session_state["log_shown"] = limit + 50
                    st.rerun()
        by_id = {row["transaction_id"]: row for row in rows}
        for tx in visible["tx"].tolist():
            record = by_id.get(tx)
            if record is None:
                continue
            label_col, button_col = st.columns([4, 1], vertical_alignment="center")
            label_col.markdown(
                f'<div class="q-meta">{escape(str(record["payer_id"]))} · '
                f'{escape(decision_label(str(record["decision"])))} · {float(record["score"]):.4f}</div>',
                unsafe_allow_html=True,
            )
            if button_col.button(t("explain.button"), key=f"explain_log_{tx}", width="stretch"):
                open_explanation(record)


guard(render)
