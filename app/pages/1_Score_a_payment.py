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

configure_page("Score a payment")

from app.common import (
    choose_coordinates,
    choose_device,
    format_when,
    guard,
    history_before,
    merchant_fields,
    money,
    payer_home,
    payer_snapshot,
    section_title,
    shell,
    show_decision,
)
from src.db import log_decision
from src.scoring import score_payment


def _profile_card(bundle: dict, payer_id: str, before: pd.Timestamp, fallback_home: str | None) -> None:
    with st.container(border=True):
        title = "Payer profile" if not payer_id else f"Payer profile · {payer_id}"
        section_title(title)
        if not payer_id:
            st.caption("Choose a payer to load their profile.")
            return
        snap = payer_snapshot(bundle, payer_id, before)
        home = escape(str(snap["home"] or fallback_home or "—"))
        median = "—" if snap["median_amount"] is None else money(snap["median_amount"])
        usual = escape(str(snap["usual_device"] or "—"))
        st.markdown(
            '<div class="profile-grid">'
            f'<div class="fact"><span>Home wilaya</span><strong>{home}</strong></div>'
            f'<div class="fact"><span>Usual amount DZD</span><strong>{escape(median)}</strong></div>'
            f'<div class="fact"><span>Usual phone</span><strong>{usual}</strong></div>'
            f'<div class="fact"><span>Past payments</span><strong>{snap["n_payments"]:,}</strong></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if snap["recent"].empty:
            st.caption("No earlier payment for this payer.")
        else:
            st.dataframe(
                snap["recent"],
                hide_index=True,
                width="stretch",
                column_config={
                    "date": "Date",
                    "amount": "Amount",
                    "merchant": "Merchant",
                    "category": "Category",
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
        "Score a payment",
        "One payment, scored from this payer's own history",
    )
    default_when = bundle["last_ts"].to_pydatetime() + timedelta(minutes=1)
    payers = bundle["payers"]
    merchants = bundle["merchants"]
    payer_index = payers.index(bundle["default_payer"]) + 1 if bundle["default_payer"] in payers else (1 if payers else 0)
    merchant_index = merchants.index(bundle["default_merchant"]) if bundle["default_merchant"] in merchants else 0
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True):
            section_title("Score a payment")
            amount_col, payer_col = st.columns(2)
            amount = amount_col.number_input(
                "Amount DZD",
                min_value=0.0,
                value=500.0,
                step=50.0,
                key="score_amount",
                persist_state="session",
            )
            amount_msg = amount_col.empty()
            payer_choice = payer_col.selectbox(
                "Payer",
                ["Type a payer id", *payers],
                index=payer_index,
                key="score_payer",
                persist_state="session",
            )
            payer_msg = payer_col.empty()
            typed_payer = ""
            typed_home = bundle["wilayas"][0]
            if payer_choice == "Type a payer id":
                typed_payer = st.text_input(
                    "Payer id", value="", key="score_typed_payer", persist_state="session"
                )
                typed_home = st.selectbox(
                    "Home wilaya for a new payer",
                    bundle["wilayas"],
                    key="score_typed_home",
                    persist_state="session",
                )
            merchant_col, when_col = st.columns(2)
            merchant_id = merchant_col.selectbox(
                "Merchant",
                merchants,
                index=merchant_index,
                key="score_merchant",
                persist_state="session",
            )
            merchant_msg = merchant_col.empty()
            when = when_col.datetime_input(
                "Date and time", value=default_when, key="score_when", persist_state="session"
            )
            when_msg = when_col.empty()
            device_choice = st.radio(
                "Device",
                ["Usual", "New", "Missing"],
                horizontal=True,
                key="score_device",
                persist_state="session",
            )
            location_choice = st.radio(
                "Location",
                ["Home", "Other wilaya", "Missing"],
                horizontal=True,
                key="score_location",
                persist_state="session",
            )
            submit_col, reset_col = st.columns(2)
            submitted = submit_col.button("Score payment", type="primary", width="stretch")
            reset_col.button("Reset form", width="stretch", on_click=_reset_form)

    device_key = {"Usual": "usual", "New": "new", "Missing": "missing"}[device_choice]
    location_key = {"Home": "home wilaya", "Other wilaya": "other wilaya", "Missing": "missing"}[location_choice]
    if payer_choice == "Type a payer id":
        payer_id = typed_payer.strip()
        home = typed_home
    else:
        payer_id = payer_choice
        home = payer_home(bundle, payer_id) or typed_home
    with right:
        _profile_card(bundle, payer_id, pd.Timestamp(when), home)

    if submitted:
        problems = {
            "amount": "" if amount > 0 else "Amount must be greater than 0.",
            "payer": "" if payer_id else "A payer is required.",
            "merchant": "" if str(merchant_id).strip() else "A merchant is required.",
            "when": "",
        }
        first = _first_payment(bundle, payer_id) if payer_id else None
        if first is not None and pd.Timestamp(when) < pd.Timestamp(first):
            problems["when"] = (
                "This date is before the payer's first payment "
                f"({format_when(first)})."
            )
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
            with st.spinner("Scoring this payment"):
                result = score_payment(payment, history)
                log_decision(result, payment)
            st.session_state["last_score"] = result

    if "last_score" in st.session_state:
        show_decision(st.session_state["last_score"])


guard(render)
