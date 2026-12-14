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
    console_header,
    history_before,
    merchant_fields,
    payer_home,
    payer_snapshot,
    section_title,
    show_decision,
)
from src.db import log_decision
from src.scoring import score_payment


def _profile_card(bundle: dict, payer_id: str, before: pd.Timestamp, fallback_home: str | None) -> None:
    with st.container(border=True):
        section_title("Payer profile")
        if not payer_id:
            st.caption("Choose a payer to load their profile.")
            return
        snap = payer_snapshot(bundle, payer_id, before)
        home = escape(str(snap["home"] or fallback_home or "—"))
        median = "—" if snap["median_amount"] is None else f"{snap['median_amount']:,.0f} DZD"
        usual = escape(str(snap["usual_device"] or "—"))
        st.markdown(
            '<div class="profile-grid">'
            f'<div class="fact"><span>Home wilaya</span><strong>{home}</strong></div>'
            f'<div class="fact"><span>Usual amount</span><strong>{escape(median)}</strong></div>'
            f'<div class="fact"><span>Usual phone</span><strong>{usual}</strong></div>'
            f'<div class="fact"><span>Past payments</span><strong>{snap["n_payments"]:,}</strong></div>'
            f'<div class="fact"><span>Shops used</span><strong>{snap["n_shops"]:,}</strong></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption("Last 10 payments before the chosen time.")
        if snap["recent"].empty:
            st.caption("No earlier payment for this payer.")
        else:
            st.dataframe(
                snap["recent"],
                hide_index=True,
                column_config={
                    "date": "Date",
                    "amount": st.column_config.NumberColumn("Amount (DZD)", format="%.0f"),
                    "merchant": "Merchant",
                    "category": "Category",
                },
            )


def render() -> None:
    bundle = console_header()
    section_title("Score a payment")
    default_when = bundle["last_ts"].to_pydatetime() + timedelta(minutes=1)
    left, right = st.columns([1.05, 1])
    with left:
        with st.container(border=True):
            amount_col, payer_col = st.columns(2)
            amount = amount_col.number_input("Amount (DZD)", min_value=0.0, value=500.0, step=50.0)
            payer_choice = payer_col.selectbox(
                "Payer",
                ["Type a payer id", *bundle["payers"]],
                index=1 if bundle["payers"] else 0,
            )
            typed_payer = ""
            typed_home = bundle["wilayas"][0]
            if payer_choice == "Type a payer id":
                typed_payer = st.text_input("Payer id", value="")
                typed_home = st.selectbox("Home wilaya for a new payer", bundle["wilayas"])
            merchant_col, when_col = st.columns(2)
            merchant_id = merchant_col.selectbox("Merchant", bundle["merchants"])
            when = when_col.datetime_input("Timestamp", value=default_when)
            device_choice = st.radio("Device", ["usual", "new", "missing"], horizontal=True)
            location_choice = st.radio(
                "Location",
                ["home wilaya", "other wilaya", "missing"],
                horizontal=True,
            )
            submitted = st.button("Score payment", type="primary")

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
            device = choose_device(bundle, payer_id, device_choice)
            if device is not None:
                payment["device_id"] = device
            coords = choose_coordinates(home, location_choice)
            if coords is not None:
                payment["tx_latitude"], payment["tx_longitude"] = coords
            history = history_before(bundle, payer_id, merchant_id, stamp)
            result = score_payment(payment, history)
            log_decision(result, payment)
            st.session_state["last_score"] = result
            st.session_state["last_score_note"] = (
                f"{amount:,.0f} DZD · {payer_id} · {merchant_id} · "
                f"{len(history):,} earlier payments · {result['transaction_id']}"
            )

    if "last_score" not in st.session_state:
        return
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        section_title("Result")
        st.caption(st.session_state.get("last_score_note", ""))
        show_decision(st.session_state["last_score"])


render()
