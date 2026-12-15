"""Security watch: suspicious IDs, payment places, and the latest activity."""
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

configure_page("nav.watch")

from app.common import decision_label, format_when, guard, money, shell
from app.i18n import t
from app.settings_store import current_settings
from src.db import add_watch, latest_watch_map
from src.explain import reason_text
from src.watch import (
    ensure_watch_stage,
    find_signals,
    latest_kyc,
    load_log_frame,
    mask_id,
    open_profile,
    payment_map,
    profile_for,
    resolve_id,
)


def _kpis(flagged: int, travel: int, shared: int, frozen: int) -> str:
    cards = (
        (t("watch.kpi.flagged"), f"{flagged:,}", "#E2E8F0"),
        (t("watch.kpi.travel"), f"{travel:,}", "#F87171"),
        (t("watch.kpi.shared"), f"{shared:,}", "#FBBF24"),
        (t("watch.kpi.frozen"), f"{frozen:,}", "#38BDF8"),
    )
    parts = []
    for label, value, color in cards:
        parts.append(
            '<div class="kpi">'
            f'<div class="kpi-label">{escape(label)}</div>'
            f'<div class="kpi-value" style="color:{color}">{escape(value)}</div>'
            "</div>"
        )
    return f'<div class="kpi-grid">{"".join(parts)}</div>'


def _analyst() -> str:
    name = str(current_settings().get("analyst_name") or "").strip()
    return name or "analyst"


def _act(id_type: str, id_value: str, action: str, analyst: str, reason: str) -> None:
    if analyst.strip() == "" or reason.strip() == "":
        st.warning(t("watch.action.need"))
        return
    add_watch(id_type, id_value, action, reason.strip(), analyst.strip())
    st.session_state["watch_saved"] = True


def _profile_block(frame: pd.DataFrame, id_type: str, id_value: str) -> None:
    profile = profile_for(frame, id_type, id_value, path=None)
    profile["watch_status"] = latest_watch_map().get((id_type, id_value))
    profile["kyc"] = latest_kyc(id_value) if id_type == "payer" else None
    st.markdown(
        f'<div class="card-title">{escape(t("watch.profile"))}</div>'
        f'<div class="q-payer">{escape(id_value)}</div>',
        unsafe_allow_html=True,
    )
    status = profile["watch_status"]
    status_key = {
        "watch": "watch.status.watch",
        "freeze_demo": "watch.status.freeze_demo",
        "cleared": "watch.status.cleared",
    }.get(status or "", "watch.status.none")
    st.markdown(
        f'<div class="q-meta">{escape(t("watch.status"))}: {escape(t(status_key))}</div>',
        unsafe_allow_html=True,
    )
    if profile["staged"]:
        st.info(t("watch.stage.note"))
    rows = []
    for item in profile["payments"]:
        stamp = item["timestamp"]
        when = format_when(stamp) if not pd.isna(pd.Timestamp(stamp)) else "—"
        verdict = item["verdict"] or t("watch.verdict.none")
        rows.append(
            {
                t("col.time"): when,
                t("col.amount"): money(float(item["amount_dzd"] or 0)),
                t("col.merchant"): item["merchant_id"],
                t("col.wilaya"): item["merchant_wilaya"] or "—",
                t("col.device"): item["device_id"] or "—",
                t("col.decision"): decision_label(item["decision"]) if item["decision"] else "—",
                t("col.analyst"): verdict,
            }
        )
    st.markdown(f'<div class="card-title">{escape(t("watch.payments"))}</div>', unsafe_allow_html=True)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info(t("watch.search.missing"))
    st.markdown(f'<div class="card-title">{escape(t("watch.linked"))}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="q-meta">{escape(t("watch.linked.devices"))}: {escape(", ".join(profile["devices"]) or "—")}</div>'
        f'<div class="q-meta">{escape(t("watch.linked.merchants"))}: {escape(", ".join(profile["merchants"]) or "—")}</div>'
        f'<div class="q-meta">{escape(t("watch.linked.payers"))}: {escape(", ".join(profile["other_payers"]) or "—")}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="card-title">{escape(t("watch.kyc"))}</div>', unsafe_allow_html=True)
    kyc = profile["kyc"]
    if kyc and kyc.get("verdict"):
        st.info(t("watch.kyc.latest", verdict=kyc["verdict"]))
    else:
        st.info(t("watch.kyc.none"))
    fig, missing = payment_map(profile["map_payments"], title=t("watch.map.title"))
    st.plotly_chart(fig, use_container_width=True)
    if missing:
        st.info(t("watch.map.missing"))
    elif not profile["map_payments"]:
        st.info(t("watch.map.empty"))
    name = st.text_input(t("watch.action.analyst"), value=_analyst(), key="watch_analyst")
    reason = st.text_input(t("watch.action.reason"), key="watch_reason")
    watch_col, freeze_col, clear_col = st.columns(3)
    if watch_col.button(t("watch.action.watch"), width="stretch"):
        _act(id_type, id_value, "watch", name, reason)
    if freeze_col.button(t("watch.action.freeze"), width="stretch"):
        _act(id_type, id_value, "freeze_demo", name, reason)
    if clear_col.button(t("watch.action.clear"), width="stretch"):
        _act(id_type, id_value, "cleared", name, reason)
    if st.session_state.get("watch_saved"):
        st.success(t("watch.action.saved"))
        st.session_state["watch_saved"] = False


def render() -> None:
    shell("watch", t("nav.watch"), t("watch.subtitle"))
    st.info(t("watch.privacy"))
    if not st.session_state.get("watch_stage_ready"):
        ensure_watch_stage()
        st.session_state["watch_stage_ready"] = True
    frame = load_log_frame()
    choice = st.radio(
        t("watch.window"),
        ["24h", "7d", "all"],
        index=2,
        format_func=lambda value: t(f"watch.window.{value}"),
        horizontal=True,
        key="watch_window",
    )
    cache_key = f"watch_ranked_{choice}"
    if cache_key not in st.session_state:
        with st.spinner(t("app.loading")):
            st.session_state[cache_key] = find_signals(frame, choice) if not frame.empty else []
    ranked = st.session_state[cache_key]
    travel = sum("impossible_travel" in item["signals"] for item in ranked)
    shared = sum("shared_device" in item["signals"] for item in ranked)
    frozen = sum(1 for action in latest_watch_map().values() if action == "freeze_demo")
    st.markdown(_kpis(len(ranked), travel, shared, frozen), unsafe_allow_html=True)
    st.markdown(f'<div class="card-title">{escape(t("watch.feed"))}</div>', unsafe_allow_html=True)
    if not ranked:
        st.info(t("watch.feed.empty"))
    opened = st.session_state.get("watch_open")
    for item in ranked[:40]:
        shown = item["id_value"] if opened == (item["id_type"], item["id_value"]) else mask_id(item["id_value"])
        reasons = " · ".join(reason_text(reason) for reason in item["reasons"])
        when = format_when(item["at"]) if not pd.isna(pd.Timestamp(item["at"])) else "—"
        with st.container(border=True):
            st.markdown(
                f'<div class="q-meta">{escape(t("watch.type." + item["id_type"]))} · '
                f'{escape(t("watch.col.score"))} {int(item["score"])} · {escape(when)}</div>'
                f'<div class="q-payer">{escape(shown)}</div>'
                f'<div class="q-meta">{escape(reasons)}</div>',
                unsafe_allow_html=True,
            )
            if st.button(t("watch.reveal"), key=f"watch_open_{item['id_type']}_{item['id_value']}", width="stretch"):
                st.session_state["watch_open"] = (item["id_type"], item["id_value"])
                st.session_state["watch_missing"] = False
                open_profile(frame, item["id_type"], item["id_value"], _analyst())
                st.rerun()
    query = st.text_input(t("watch.search"), key="watch_query")
    if st.button(t("watch.search.button"), width="stretch"):
        found = resolve_id(frame, query)
        if found is None:
            st.session_state["watch_missing"] = True
            st.session_state["watch_open"] = None
        else:
            st.session_state["watch_missing"] = False
            st.session_state["watch_open"] = found
            open_profile(frame, found[0], found[1], _analyst())
            st.rerun()
    if st.session_state.get("watch_missing"):
        st.info(t("watch.search.missing"))
    current = st.session_state.get("watch_open")
    if isinstance(current, tuple) and len(current) == 2:
        _profile_block(frame, current[0], current[1])


guard(render)
