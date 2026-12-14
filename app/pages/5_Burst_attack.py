"""Six small payments from a new device, scored with the existing engine."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import DECISION_COLOR, icon_path

st.set_page_config(
    page_title="Burst attack demo",
    page_icon=icon_path("nav_burst"),
    layout="wide",
)

from app.common import (
    choose_device,
    history_before,
    merchant_fields,
    payer_home,
    section_title,
    shell,
)
from src.db import log_decision
from src.scoring import score_payment


def _run(bundle: dict, payer_id: str, merchant_id: str, amount: float) -> list[dict]:
    home = payer_home(bundle, payer_id)
    if home is None:
        raise ValueError("This payer has no history to copy a home wilaya from.")
    category, merchant_wilaya, registered = merchant_fields(bundle, merchant_id)
    device = choose_device(bundle, payer_id, "new")
    start = pd.Timestamp(bundle["last_ts"]) + pd.Timedelta(minutes=1)
    history = history_before(bundle, payer_id, merchant_id, start)
    results = []
    for step in range(6):
        stamp = start + pd.Timedelta(minutes=step)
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
            "device_id": device,
        }
        result = score_payment(payment, history)
        log_decision(result, payment)
        history = pd.concat(
            [
                history,
                pd.DataFrame(
                    [
                        {
                            "timestamp": stamp,
                            "payer_id": payer_id,
                            "merchant_id": merchant_id,
                            "amount_dzd": float(amount),
                            "device_id": device,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        results.append(result)
    return results


def render() -> None:
    bundle = shell(
        "burst",
        "Burst attack demo",
        "Six small payments, one payer, a new device, inside ten minutes",
    )
    with st.container(border=True):
        section_title("Run a burst")
        st.markdown(
            '<div class="prose">Each payment is scored with the same engine as a live payment '
            "and written to the local log. Nothing leaves this laptop.</div>",
            unsafe_allow_html=True,
        )
        payer_col, merchant_col, amount_col = st.columns(3)
        payer_id = payer_col.selectbox("Payer", bundle["payers"])
        merchant_id = merchant_col.selectbox("Merchant", bundle["merchants"])
        amount = amount_col.number_input("Amount DZD", min_value=1.0, value=200.0, step=50.0)
        if st.button("Run burst", type="primary", width="stretch"):
            try:
                st.session_state["burst_results"] = _run(bundle, payer_id, merchant_id, float(amount))
            except ValueError as exc:
                st.error(str(exc))

    results = st.session_state.get("burst_results")
    if not results:
        return
    columns = st.columns(6)
    for column, result in zip(columns, results):
        color = DECISION_COLOR.get(result["decision"], "#94A3B8")
        rules = ", ".join(rule["name"] for rule in result["rules_fired"]) or "none"
        with column:
            with st.container(border=True):
                st.markdown(
                    f'<div class="decision-word" style="color:{color};font-size:1rem">'
                    f'{result["decision"].upper()}</div>'
                    f'<div class="mono" style="color:#E2E8F0">{result["score"]:.4f}</div>'
                    f'<div class="q-meta">{rules}</div>',
                    unsafe_allow_html=True,
                )


render()
