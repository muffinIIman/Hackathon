"""Score one payment and store the decision."""
from __future__ import annotations

import sys
import uuid
from datetime import timedelta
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
    decision_badge,
    history_before,
    merchant_fields,
    page_header,
    payer_home,
    runtime,
    synthetic_banner,
)
from src.db import log_decision
from src.scoring import score_payment


def _show_result(result: dict) -> None:
    decision_badge(result["decision"])
    st.metric("Score", f"{result['score']:.6f}")
    st.write(f"Model decision: **{result['model_decision']}**")
    st.write(f"Scored in {result['latency_ms']:.1f} ms")
    st.subheader("Rules fired")
    if result["rules_fired"]:
        for rule in result["rules_fired"]:
            st.write(f"**{rule['name']}** ({rule['severity']}): {rule['text']}")
    else:
        st.write("No rule fired.")
    st.subheader("Reasons")
    if result["reasons"]:
        for text in result["reasons"]:
            st.write(f"- {text}")
    else:
        st.write("No plain-language reason for this payment.")


def render() -> None:
    page_header("Score a payment", "score")
    synthetic_banner()
    bundle = runtime()
    default_when = bundle["last_ts"].to_pydatetime() + timedelta(minutes=1)

    with st.form("score_form"):
        amount = st.number_input("Amount (DZD)", min_value=0.0, value=500.0, step=50.0)
        payer_choice = st.selectbox("Payer", ["Type a payer id", *bundle["payers"]])
        typed_payer = st.text_input("Payer id", value="")
        typed_home = st.selectbox("Home wilaya for a new payer", bundle["wilayas"])
        merchant_id = st.selectbox("Merchant", bundle["merchants"])
        when = st.datetime_input("Timestamp", value=default_when)
        device_choice = st.radio("Device", ["usual", "new", "missing"], horizontal=True)
        location_choice = st.radio(
            "Location",
            ["home wilaya", "other wilaya", "missing"],
            horizontal=True,
        )
        submitted = st.form_submit_button("Score payment")

    if not submitted:
        if "last_score" in st.session_state:
            _show_result(st.session_state["last_score"])
        return

    if payer_choice == "Type a payer id":
        payer_id = typed_payer.strip()
        home = typed_home
    else:
        payer_id = payer_choice
        home = payer_home(bundle, payer_id) or typed_home
    if not payer_id:
        st.error("Enter a payer id.")
        return
    if amount <= 0:
        st.error("Amount must be greater than 0.")
        return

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
    st.caption(
        f"History used: {len(history):,} earlier payments for this payer or merchant. "
        f"Logged {result['transaction_id']}."
    )
    _show_result(result)


render()
