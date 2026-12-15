"""Burst of small payments from a new device, beside the same burst from the usual one."""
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

configure_page("nav.burst")

from app.burst_demo import (
    burst_amounts,
    burst_times,
    default_payer,
    escalation_text,
    score_burst,
    unseen_devices,
    unused_merchant,
    usual_device,
)
from app.common import DECISION_COLOR, format_when, guard, money, section_title, shell
from app.i18n import t


def _rules_html(rules: list[dict]) -> str:
    if not rules:
        return f'<span class="rule-quiet">{escape(t("app.none"))}</span>'
    parts = []
    for rule in rules:
        name = escape(str(rule["name"]))
        if rule["name"] == "BURST":
            parts.append(f'<span class="rule-hot">{name}</span>')
        else:
            parts.append(f'<span class="rule-quiet">{name}</span>')
    return " · ".join(parts)


def timeline_html(rows: list[dict]) -> str:
    blocks = []
    for row in rows:
        alert = escalation_text(row)
        if alert:
            blocks.append(f'<div class="burst-alert">{escape(alert)}</div>')
        color = DECISION_COLOR.get(row["decision"], "#94A3B8")
        reasons = "".join(
            f'<span class="chip grey">{escape(text)}</span>' for text in row["reasons"][:3]
        )
        when = format_when(row["time"], seconds=True)
        blocks.append(
            '<div class="burst-line">'
            f'<div class="mono">{escape(when)}</div>'
            f'<div>{escape(money(row["amount"]))}</div>'
            f'<div class="mono">{row["score"]:.4f}</div>'
            f'<div class="decision-word" style="color:{color};font-size:0.95rem">'
            f'{escape(t("decision." + str(row["decision"]) + ".word"))}</div>'
            f'<div>{_rules_html(row["rules_fired"])}'
            f'<div class="chips">{reasons}</div></div>'
            "</div>"
        )
    return "".join(blocks)


def _plan(raw: pd.DataFrame, payer_id: str, merchant_id: str, n: int, gap: int, low: float, high: float):
    start = pd.Timestamp(raw["timestamp"].max())
    return {
        "payer_id": payer_id,
        "merchant_id": merchant_id,
        "amounts": burst_amounts(n, low, high),
        "timestamps": burst_times(start, n, gap),
    }


def _play(raw: pd.DataFrame, plan: dict, device_id: str, slot, progress) -> list[dict]:
    total = len(plan["amounts"])

    def _show(rows: list[dict]) -> None:
        done = len(rows)
        progress.progress(done / total, text=t("burst.progress", done=done, total=total))
        slot.markdown(timeline_html(rows), unsafe_allow_html=True)

    return score_burst(
        raw,
        payer_id=plan["payer_id"],
        merchant_id=plan["merchant_id"],
        device_id=device_id,
        amounts=plan["amounts"],
        timestamps=plan["timestamps"],
        log=True,
        on_row=_show,
    )


def render() -> None:
    bundle = shell("burst", t("nav.burst"), t("burst.subtitle"))
    raw = bundle["raw"]
    payers = bundle["payers"]
    suggested = default_payer(raw)
    payer_index = payers.index(suggested) if suggested in payers else 0
    with st.container(border=True):
        section_title(t("burst.title"))
        st.markdown(
            f'<div class="prose">{escape(t("burst.prose"))}</div>',
            unsafe_allow_html=True,
        )
        payer_col, count_col, gap_col = st.columns(3)
        payer_id = payer_col.selectbox(
            t("burst.payer"), payers, index=payer_index, key="burst_payer", persist_state="session"
        )
        n = int(
            count_col.number_input(
                t("burst.payments"),
                min_value=2,
                max_value=12,
                value=6,
                step=1,
                key="burst_n",
                persist_state="session",
            )
        )
        gap = int(
            gap_col.number_input(
                t("burst.gap"),
                min_value=1,
                max_value=600,
                value=90,
                step=10,
                key="burst_gap",
                persist_state="session",
            )
        )
        low_col, high_col, merchant_col = st.columns(3)
        low = float(
            low_col.number_input(
                t("burst.low"),
                min_value=1.0,
                value=200.0,
                step=50.0,
                key="burst_low",
                persist_state="session",
            )
        )
        high = float(
            high_col.number_input(
                t("burst.high"),
                min_value=1.0,
                value=1500.0,
                step=50.0,
                key="burst_high",
                persist_state="session",
            )
        )
        try:
            suggested_merchant = unused_merchant(raw, payer_id)
        except ValueError:
            suggested_merchant = bundle["merchants"][0]
        merchant_index = (
            bundle["merchants"].index(suggested_merchant)
            if suggested_merchant in bundle["merchants"]
            else 0
        )
        merchant_id = merchant_col.selectbox(
            t("burst.merchant"),
            bundle["merchants"],
            index=merchant_index,
            key=f"burst_merchant_{payer_id}",
            persist_state="session",
        )
        running = bool(st.session_state.get("burst_running"))
        has_results = "burst_new" in st.session_state or "burst_usual" in st.session_state
        launch_col, usual_col, clear_col = st.columns([1.05, 1.7, 0.8])
        launch = launch_col.button(
            t("burst.launch"), type="primary", width="stretch", disabled=running
        )
        usual = usual_col.button(
            t("burst.usual_btn"), width="stretch", disabled=running
        )
        clear = clear_col.button(
            t("burst.clear"), width="stretch", disabled=running or not has_results
        )

    if low <= 0 or high < low:
        st.error(t("burst.err.range"))
        launch = False
        usual = False

    plan = _plan(raw, payer_id, merchant_id, n, gap, low, high)
    signature = (payer_id, merchant_id, n, gap, low, high)
    if st.session_state.get("burst_sig") != signature and not st.session_state.get("burst_running"):
        st.session_state.pop("burst_new", None)
        st.session_state.pop("burst_usual", None)
    st.session_state["burst_sig"] = signature
    if clear:
        st.session_state.pop("burst_new", None)
        st.session_state.pop("burst_usual", None)
        st.rerun()
    if launch:
        st.session_state["burst_running"] = "new"
        st.rerun()
    if usual:
        st.session_state["burst_running"] = "usual"
        st.rerun()

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            section_title(t("burst.new"))
            new_progress = st.empty()
            new_slot = st.empty()
    with right:
        with st.container(border=True):
            section_title(t("burst.usual"))
            usual_progress = st.empty()
            usual_slot = st.empty()

    job = st.session_state.get("burst_running")
    if "burst_new" in st.session_state and job != "new":
        new_slot.markdown(timeline_html(st.session_state["burst_new"]), unsafe_allow_html=True)
    elif job != "new":
        new_slot.caption(t("burst.empty_new"))
    if "burst_usual" in st.session_state and job != "usual":
        usual_slot.markdown(timeline_html(st.session_state["burst_usual"]), unsafe_allow_html=True)
    elif job != "usual":
        usual_slot.caption(t("burst.empty_usual"))

    if job in {"new", "usual"}:
        slot = new_slot if job == "new" else usual_slot
        progress = new_progress if job == "new" else usual_progress
        device = unseen_devices(raw, payer_id, n) if job == "new" else usual_device(raw, payer_id)
        try:
            rows = _play(raw, plan, device, slot, progress)
            st.session_state["burst_new" if job == "new" else "burst_usual"] = rows
        except ValueError:
            st.error(t("burst.err.score"))
        st.session_state.pop("burst_running", None)
        st.rerun()


guard(render)
