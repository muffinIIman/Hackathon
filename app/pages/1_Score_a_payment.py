"""Score one payment and store the decision."""
from __future__ import annotations

import sys
import uuid
from datetime import timedelta
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import configure_page

configure_page("nav.score")

from app.common import (
    LEGACY_DEVICE,
    LEGACY_LOCATION,
    LEGACY_PAYER,
    choose_coordinates,
    choose_device,
    format_when,
    guard,
    history_before,
    location_mode,
    merchant_fields,
    migrate_choice,
    money,
    payer_home,
    payer_snapshot,
    section_title,
    shell,
    show_decision,
)
from app.i18n import t
from src.db import log_decision
from src.scoring import score_payment


def _profile_card(bundle: dict, payer_id: str, before: pd.Timestamp, fallback_home: str | None) -> None:
    with st.container(border=True):
        title = t("score.profile") if not payer_id else t("score.profile_id", payer=payer_id)
        section_title(title)
        if not payer_id:
            st.caption(t("score.pick"))
            return
        snap = payer_snapshot(bundle, payer_id, before)
        home = escape(str(snap["home"] or fallback_home or "—"))
        median = "—" if snap["median_amount"] is None else money(snap["median_amount"])
        usual = escape(str(snap["usual_device"] or "—"))
        st.markdown(
            '<div class="profile-grid">'
            f'<div class="fact"><span>{escape(t("score.home"))}</span><strong>{home}</strong></div>'
            f'<div class="fact"><span>{escape(t("score.usual_amount"))}</span><strong>{escape(median)}</strong></div>'
            f'<div class="fact"><span>{escape(t("score.usual_phone"))}</span><strong>{usual}</strong></div>'
            f'<div class="fact"><span>{escape(t("score.past"))}</span><strong>{snap["n_payments"]:,}</strong></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if snap["recent"].empty:
            st.caption(t("score.none_earlier"))
        else:
            st.dataframe(
                snap["recent"],
                hide_index=True,
                width="stretch",
                column_config={
                    "date": t("col.date"),
                    "amount": t("col.amount"),
                    "merchant": t("col.merchant"),
                    "category": t("col.category"),
                },
            )


def _inline(slot, message: str) -> None:
    if message:
        slot.markdown(f'<div class="field-error">{escape(message)}</div>', unsafe_allow_html=True)


def _first_payment(bundle: dict, payer_id: str):
    indexes = bundle["payer_index"].get(payer_id) or []
    if not indexes:
        return None
    return bundle["raw"].iloc[indexes]["timestamp"].min()


def _reset_form() -> None:
    for key in (
        "score_amount",
        "score_payer",
        "score_typed_payer",
        "score_typed_home",
        "score_merchant",
        "score_when",
        "score_device",
        "score_location",
    ):
        st.session_state.pop(key, None)
    st.session_state.pop("last_score", None)


def render() -> None:
    bundle = shell(
        "score",
        t("nav.score"),
        t("score.subtitle"),
    )
    default_when = bundle["last_ts"].to_pydatetime() + timedelta(minutes=1)
    payers = bundle["payers"]
    merchants = bundle["merchants"]
    payer_index = payers.index(bundle["default_payer"]) + 1 if bundle["default_payer"] in payers else (1 if payers else 0)
    merchant_index = merchants.index(bundle["default_merchant"]) if bundle["default_merchant"] in merchants else 0
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True):
            section_title(t("nav.score"))
            amount_col, payer_col = st.columns(2)
            amount = amount_col.number_input(
                t("score.amount"),
                min_value=0.0,
                value=500.0,
                step=50.0,
                key="score_amount",
                persist_state="session",
            )
            amount_msg = amount_col.empty()
            migrate_choice("score_payer", LEGACY_PAYER)
            payer_choice = payer_col.selectbox(
                t("score.payer"),
                ["typed", *payers],
                index=payer_index,
                format_func=lambda value: t("choice.payer.typed") if value == "typed" else value,
                key="score_payer",
                persist_state="session",
            )
            payer_msg = payer_col.empty()
            typed_payer = ""
            typed_home = bundle["wilayas"][0]
            if payer_choice == "typed":
                typed_payer = st.text_input(
                    t("score.payer_id"), value="", key="score_typed_payer", persist_state="session"
                )
                typed_home = st.selectbox(
                    t("score.home_new"),
                    bundle["wilayas"],
                    key="score_typed_home",
                    persist_state="session",
                )
            merchant_col, when_col = st.columns(2)
            merchant_id = merchant_col.selectbox(
                t("score.merchant"),
                merchants,
                index=merchant_index,
                key="score_merchant",
                persist_state="session",
            )
            merchant_msg = merchant_col.empty()
            when = when_col.datetime_input(
                t("score.when"), value=default_when, key="score_when", persist_state="session"
            )
            when_msg = when_col.empty()
            migrate_choice("score_device", LEGACY_DEVICE)
            migrate_choice("score_location", LEGACY_LOCATION)
            device_choice = st.radio(
                t("score.device"),
                ["usual", "new", "missing"],
                format_func=lambda code: t(f"choice.device.{code}"),
                horizontal=True,
                key="score_device",
                persist_state="session",
            )
            location_choice = st.radio(
                t("score.location"),
                ["home", "other", "missing"],
                format_func=lambda code: t(f"choice.location.{code}"),
                horizontal=True,
                key="score_location",
                persist_state="session",
            )
            submit_col, reset_col = st.columns(2)
            submitted = submit_col.button(t("score.submit"), type="primary", width="stretch")
            reset_col.button(t("score.reset"), width="stretch", on_click=_reset_form)

    device_key = device_choice
    location_key = location_mode(location_choice)
    if payer_choice == "typed":
        payer_id = typed_payer.strip()
        home = typed_home
    else:
        payer_id = payer_choice
        home = payer_home(bundle, payer_id) or typed_home
    with right:
        _profile_card(bundle, payer_id, pd.Timestamp(when), home)

    if submitted:
        problems = {
            "amount": "" if amount > 0 else t("score.err.amount"),
            "payer": "" if payer_id else t("score.err.payer"),
            "merchant": "" if str(merchant_id).strip() else t("score.err.merchant"),
            "when": "",
        }
        first = _first_payment(bundle, payer_id) if payer_id else None
        if first is not None and pd.Timestamp(when) < pd.Timestamp(first):
            problems["when"] = t("score.err.when", when=format_when(first))
        _inline(amount_msg, problems["amount"])
        _inline(payer_msg, problems["payer"])
        _inline(merchant_msg, problems["merchant"])
        _inline(when_msg, problems["when"])
        if not any(problems.values()):
            category, merchant_wilaya, registered = merchant_fields(bundle, merchant_id)
            stamp = pd.Timestamp(when)
            payment = {
                "transaction_id": "T" + uuid.uuid4().hex[:16].upper(),
                "timestamp": stamp,
                "amount_dzd": float(amount),
                "payer_id": payer_id,
                "payer_home_wilaya": home,
                "merchant_id": merchant_id,
                "merchant_category": category,
                "merchant_wilaya": merchant_wilaya,
                "merchant_registration_date": registered,
            }
            device = choose_device(bundle, payer_id, device_key)
            if device is not None:
                payment["device_id"] = device
            coords = choose_coordinates(home, location_key)
            if coords is not None:
                payment["tx_latitude"], payment["tx_longitude"] = coords
            history = history_before(bundle, payer_id, merchant_id, stamp)
            with st.spinner(t("score.spinner")):
                result = score_payment(payment, history)
                log_decision(result, payment)
            st.session_state["last_score"] = result

    if "last_score" in st.session_state:
        show_decision(st.session_state["last_score"])


guard(render)
