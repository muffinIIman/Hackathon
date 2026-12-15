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

configure_page("Burst attack demo")

from app.burst_demo import (
    burst_amounts,
    burst_times,
    default_payer,
    score_burst,
    unseen_devices,
    unused_merchant,
    usual_device,
)
from app.common import DECISION_COLOR, format_when, guard, money, section_title, shell


def _rules_html(rules: list[dict]) -> str:
    if not rules:
        return '<span class="rule-quiet">none</span>'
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
        if row["escalation"]:
            blocks.append(f'<div class="burst-alert">{escape(row["escalation"])}</div>')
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
            f'{escape(str(row["decision"]).upper())}</div>'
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
        progress.progress(done / total, text=f"Payment {done} of {total}")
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
    bundle = shell(
        "burst",
        "Burst attack demo",
        "Several small payments from a new device",
    )
    raw = bundle["raw"]
    payers = bundle["payers"]
    suggested = default_payer(raw)
    payer_index = payers.index(suggested) if suggested in payers else 0
    with st.container(border=True):
        section_title("Burst")
        st.markdown(
            '<div class="prose">Both buttons use the same amounts and the same times. '
            "Each attack payment uses a device this payer has never used. "
            "The control repeats their usual device. "
            "Each payment is scored from this payer's history plus the earlier payments "
            "in this burst, then saved in the local log.</div>",
            unsafe_allow_html=True,
        )
        payer_col, count_col, gap_col = st.columns(3)
        payer_id = payer_col.selectbox(
            "Payer", payers, index=payer_index, key="burst_payer", persist_state="session"
        )
        n = int(
            count_col.number_input(
                "Payments",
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
                "Gap (seconds)",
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
                "Amount from (DZD)",
                min_value=1.0,
                value=200.0,
                step=50.0,
                key="burst_low",
                persist_state="session",
            )
        )
        high = float(
            high_col.number_input(
                "Amount to (DZD)",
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
            "Merchant",
            bundle["merchants"],
            index=merchant_index,
            key=f"burst_merchant_{payer_id}",
            persist_state="session",
        )
        running = bool(st.session_state.get("burst_running"))
        has_results = "burst_new" in st.session_state or "burst_usual" in st.session_state
        launch_col, usual_col, clear_col = st.columns([1.05, 1.7, 0.8])
        launch = launch_col.button(
            "Launch burst attack", type="primary", width="stretch", disabled=running
        )
        usual = usual_col.button(
            "Same burst from the usual device", width="stretch", disabled=running
        )
        clear = clear_col.button(
            "Clear results", width="stretch", disabled=running or not has_results
        )

    if low <= 0 or high < low:
        st.error("The amount range must start above 0 and end at or above the start.")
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
            section_title("New device")
            new_progress = st.empty()
            new_slot = st.empty()
    with right:
        with st.container(border=True):
            section_title("Usual device")
            usual_progress = st.empty()
            usual_slot = st.empty()

    job = st.session_state.get("burst_running")
    if "burst_new" in st.session_state and job != "new":
        new_slot.markdown(timeline_html(st.session_state["burst_new"]), unsafe_allow_html=True)
    elif job != "new":
        new_slot.caption("Launch the attack to fill this timeline.")
    if "burst_usual" in st.session_state and job != "usual":
        usual_slot.markdown(timeline_html(st.session_state["burst_usual"]), unsafe_allow_html=True)
    elif job != "usual":
        usual_slot.caption("The control uses the same amounts and the same times.")

    if job in {"new", "usual"}:
        slot = new_slot if job == "new" else usual_slot
        progress = new_progress if job == "new" else usual_progress
        device = unseen_devices(raw, payer_id, n) if job == "new" else usual_device(raw, payer_id)
        try:
            rows = _play(raw, plan, device, slot, progress)
            st.session_state["burst_new" if job == "new" else "burst_usual"] = rows
        except ValueError:
            st.error("This burst could not be scored for the chosen payer.")
        st.session_state.pop("burst_running", None)
        st.rerun()


guard(render)
