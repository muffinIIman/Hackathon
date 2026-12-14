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

from app.common import icon_path

st.set_page_config(
    page_title="Score a payment",
    page_icon=icon_path("score"),
    layout="wide",
)

from app.common import (
    choose_coordinates,
    choose_device,
    history_before,
    merchant_fields,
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
        median = "—" if snap["median_amount"] is None else f"{snap['median_amount']:,.0f}"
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
                    "amount": st.column_config.NumberColumn("Amount", format="%.0f"),
                    "merchant": "Merchant",
                    "category": "Category",
                },
            )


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
            amount = amount_col.number_input("Amount DZD", min_value=0.0, value=500.0, step=50.0)
            payer_choice = payer_col.selectbox(
                "Payer",
                ["Type a payer id", *payers],
                index=payer_index,
            )
            typed_payer = ""
            typed_home = bundle["wilayas"][0]
            if payer_choice == "Type a payer id":
                typed_payer = st.text_input("Payer id", value="")
                typed_home = st.selectbox("Home wilaya for a new payer", bundle["wilayas"])
            merchant_col, when_col = st.columns(2)
            merchant_id = merchant_col.selectbox("Merchant", merchants, index=merchant_index)
            when = when_col.datetime_input("Date and time", value=default_when)
            device_choice = st.radio("Device", ["Usual", "New", "Missing"], horizontal=True)
            location_choice = st.radio(
                "Location",
                ["Home", "Other wilaya", "Missing"],
                horizontal=True,
            )
            submitted = st.button("Score payment", type="primary", width="stretch")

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
        if not payer_id:
            st.error("Enter a payer id.")
        elif amount <= 0:
            st.error("Amount must be greater than 0.")
        else:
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
            result = score_payment(payment, history)
            log_decision(result, payment)
            st.session_state["last_score"] = result

    if "last_score" in st.session_state:
        show_decision(st.session_state["last_score"])


render()
