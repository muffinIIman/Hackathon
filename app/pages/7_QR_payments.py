"""Merchant QR, then a customer check that scores only a valid code."""
from __future__ import annotations

import sys
import uuid
from datetime import datetime, timezone
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import configure_page

configure_page("QR payments")

from app.common import (
    choose_coordinates,
    choose_device,
    format_when,
    guard,
    history_before,
    icon_path,
    money,
    payer_home,
    section_title,
    shell,
    show_decision,
)
from src.db import log_decision
from src.qr import (
    build_payload,
    log_rejected_qr,
    make_qr_png,
    payment_from_payload,
    read_qr,
    rejected_payment,
    remember_merchants,
    signed_text,
    tamper,
    verify,
)
from src.scoring import score_payment


def _svg_img(name: str) -> str:
    raw = icon_path(name).read_text(encoding="utf-8")
    encoded = "".join(
        char if char.isalnum() or char in "-_.~" else f"%{ord(char):02X}" for char in raw
    )
    return f'<img class="qr-reject-icon" alt="" width="48" height="48" src="data:image/svg+xml,{encoded}"/>'


def _facts(pairs: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="fact"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
        for label, value in pairs
    )
    st.markdown(f'<div class="profile-grid">{cells}</div>', unsafe_allow_html=True)


def _payload_facts(payload: dict) -> None:
    created = payload.get("created_at")
    when = format_when(created) if created else "—"
    amount = payload.get("amount_dzd")
    try:
        shown = money(float(amount))
    except (TypeError, ValueError):
        shown = "—"
    _facts(
        [
            ("Merchant", str(payload.get("merchant_id") or "—")),
            ("Wilaya", str(payload.get("merchant_wilaya") or "—")),
            ("Amount", shown),
            ("Currency", str(payload.get("currency") or "—")),
            ("Reference", str(payload.get("reference") or "—")),
            ("Created", when),
            ("Nonce", str(payload.get("nonce") or "—")),
            ("Version", str(payload.get("version") if payload.get("version") is not None else "—")),
        ]
    )


def _inline(slot, message: str) -> None:
    if message:
        slot.markdown(f'<div class="field-error">{escape(message)}</div>', unsafe_allow_html=True)


def _reject_card(reason: str, payload: dict | None) -> None:
    note = ""
    if isinstance(payload, dict) and reason == "signature mismatch (QR altered)":
        merchant = str(payload.get("merchant_id") or "—")
        try:
            shown = money(float(payload.get("amount_dzd")))
        except (TypeError, ValueError):
            shown = "—"
        note = (
            '<div class="qr-reject-note">The code says '
            f"{escape(merchant)} · {escape(shown)}, and the signature was not updated.</div>"
        )
    st.markdown(
        '<div class="qr-reject"><div class="qr-reject-row">'
        f"{_svg_img('block')}"
        "<div><strong>QR rejected</strong>"
        f"<div>{escape(reason)}</div>{note}</div></div></div>",
        unsafe_allow_html=True,
    )


def _first_payment(bundle: dict, payer_id: str):
    indexes = bundle["payer_index"].get(payer_id) or []
    if not indexes:
        return None
    return bundle["raw"].iloc[indexes]["timestamp"].min()


def _source_text(source: str, upload) -> str | None:
    if source == "Just generated":
        text = st.session_state.get("qr_text")
        return text if isinstance(text, str) and text else None
    if upload is None:
        return None
    return read_qr(upload.getvalue())


def _payer(bundle: dict, payer_choice: str, typed_payer: str, typed_home: str) -> tuple[str, str]:
    if payer_choice == "Type a payer id":
        return typed_payer.strip(), typed_home
    return payer_choice, payer_home(bundle, payer_choice) or typed_home


def _finish(kind: str, **payload) -> None:
    st.session_state["qr_outcome"] = {"kind": kind, **payload}


def _reject(bundle_payer: str, home: str, checked: dict, stamp: pd.Timestamp) -> None:
    payment = rejected_payment(
        payer_id=bundle_payer,
        payer_home_wilaya=home,
        payload=checked.get("payload"),
        reason=str(checked.get("reason") or "malformed"),
        timestamp=stamp,
    )
    log_rejected_qr(payment)
    _finish("rejected", reason=payment["qr_reject_reason"], payload=checked.get("payload"))


def _score(bundle: dict, payer_id: str, home: str, checked: dict, device_key: str, location_key: str, stamp: pd.Timestamp) -> None:
    payload = checked["payload"]
    payment = payment_from_payload(
        payload,
        payer_id=payer_id,
        payer_home_wilaya=home,
        timestamp=stamp,
        transaction_id="T" + uuid.uuid4().hex[:16].upper(),
        device_id=choose_device(bundle, payer_id, device_key),
    )
    coords = choose_coordinates(home, location_key)
    if coords is not None:
        payment["tx_latitude"], payment["tx_longitude"] = coords
    elif "tx_latitude" in payment:
        payment.pop("tx_latitude", None)
        payment.pop("tx_longitude", None)
    history = history_before(bundle, payer_id, payment["merchant_id"], stamp)
    with st.spinner("Scoring this payment"):
        result = score_payment(payment, history)
        log_decision(result, payment)
    _finish("scored", result=result, payload=payload)


def render() -> None:
    bundle = shell(
        "qr",
        "QR payments",
        "A merchant code is signed here, then checked before it is scored",
    )
    remember_merchants(bundle["raw"])
    payers = bundle["payers"]
    merchants = bundle["merchants"]
    if not merchants or not payers:
        st.info("The local payment history has no merchants to code.")
        return
    payer_index = payers.index(bundle["default_payer"]) + 1 if bundle["default_payer"] in payers else 1
    merchant_index = merchants.index(bundle["default_merchant"]) if bundle["default_merchant"] in merchants else 0
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            section_title("Merchant code")
            merchant_id = st.selectbox(
                "Merchant",
                merchants,
                index=merchant_index,
                key="qr_merchant",
                persist_state="session",
            )
            amount_col, reference_col = st.columns(2)
            amount = amount_col.number_input(
                "Amount DZD",
                min_value=0.0,
                value=500.0,
                step=50.0,
                key="qr_amount",
                persist_state="session",
            )
            amount_msg = amount_col.empty()
            reference = reference_col.text_input(
                "Reference",
                value="INV.2026.1",
                max_chars=80,
                key="qr_reference",
                persist_state="session",
            )
            reference_msg = reference_col.empty()
            generated = st.button("Generate QR", type="primary", width="stretch")
            if generated:
                problems = {
                    "amount": "" if amount > 0 else "Amount must be greater than 0.",
                    "reference": "" if reference.strip() else "A reference is required.",
                }
                _inline(amount_msg, problems["amount"])
                _inline(reference_msg, problems["reference"])
                if not any(problems.values()):
                    payload = build_payload(
                        merchant_id,
                        float(amount),
                        reference.strip(),
                        datetime.now(timezone.utc),
                    )
                    text = signed_text(payload)
                    st.session_state["qr_payload"] = payload
                    st.session_state["qr_text"] = text
                    st.session_state["qr_png"] = make_qr_png(text)
                    st.session_state.pop("qr_outcome", None)
            if "qr_png" in st.session_state:
                st.image(st.session_state["qr_png"], width=260)
                st.download_button(
                    "Download PNG",
                    data=st.session_state["qr_png"],
                    file_name="payment-qr.png",
                    mime="image/png",
                    width="stretch",
                    key="qr_download",
                )
                _payload_facts(st.session_state["qr_payload"])
                st.caption("This code expires 15 minutes after it is created.")
    with right:
        with st.container(border=True):
            section_title("Customer payment")
            source = st.radio(
                "QR",
                ["Just generated", "Upload an image"],
                horizontal=True,
                key="qr_source",
                persist_state="session",
            )
            upload = None
            if source == "Upload an image":
                upload = st.file_uploader(
                    "QR image",
                    type=["png", "jpg", "jpeg"],
                    key="qr_upload",
                )
            payer_choice = st.selectbox(
                "Payer",
                ["Type a payer id", *payers],
                index=payer_index,
                key="qr_payer",
                persist_state="session",
            )
            payer_msg = st.empty()
            typed_payer = ""
            typed_home = bundle["wilayas"][0]
            if payer_choice == "Type a payer id":
                typed_payer = st.text_input("Payer id", value="", key="qr_typed_payer", persist_state="session")
                typed_home = st.selectbox(
                    "Home wilaya for a new payer",
                    bundle["wilayas"],
                    key="qr_typed_home",
                    persist_state="session",
                )
            device_choice = st.radio(
                "Device",
                ["Usual", "New", "Missing"],
                horizontal=True,
                key="qr_device",
                persist_state="session",
            )
            location_choice = st.radio(
                "Location",
                ["Home", "Other wilaya", "Missing"],
                horizontal=True,
                key="qr_location",
                persist_state="session",
            )
            verify_col, tamper_col = st.columns(2)
            verify_clicked = verify_col.button("Verify and score", type="primary", width="stretch")
            tamper_clicked = tamper_col.button("Simulate a tampered QR", width="stretch")
            source_msg = st.empty()

    payer_id, home = _payer(bundle, payer_choice, typed_payer, typed_home)
    device_key = {"Usual": "usual", "New": "new", "Missing": "missing"}[device_choice]
    location_key = {"Home": "home wilaya", "Other wilaya": "other wilaya", "Missing": "missing"}[location_choice]
    if verify_clicked or tamper_clicked:
        problems = { "payer": "" if payer_id else "A payer is required.", "source": "" }
        text = _source_text(source, upload)
        if source == "Just generated" and not text:
            problems["source"] = "Generate a QR first, or upload an image."
        elif source == "Upload an image" and upload is None:
            problems["source"] = "Upload a QR image."
        elif text is None:
            problems["source"] = ""
        _inline(payer_msg, problems["payer"])
        _inline(source_msg, problems["source"])
        if payer_id and not problems["source"]:
            stamp = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
            if text is None:
                _reject(payer_id, home, {"valid": False, "reason": "malformed", "payload": None}, stamp)
            elif tamper_clicked:
                try:
                    current = verify(text)
                    base = current["payload"] if isinstance(current["payload"], dict) else {}
                    try:
                        bumped = round(float(base.get("amount_dzd")), 2) + 1000
                    except (TypeError, ValueError):
                        bumped = 1000.0
                    altered = tamper(text, amount_dzd=bumped)
                except (ValueError, TypeError):
                    _reject(payer_id, home, {"valid": False, "reason": "malformed", "payload": None}, stamp)
                else:
                    _reject(payer_id, home, verify(altered), stamp)
            else:
                checked = verify(text)
                if not checked["valid"]:
                    _reject(payer_id, home, checked, stamp)
                else:
                    first = _first_payment(bundle, payer_id)
                    if first is not None and stamp < pd.Timestamp(first):
                        _inline(
                            source_msg,
                            "This date is before the payer's first payment "
                            f"({format_when(first)}).",
                        )
                    else:
                        _score(bundle, payer_id, home, checked, device_key, location_key, stamp)

    outcome = st.session_state.get("qr_outcome")
    if isinstance(outcome, dict) and outcome.get("kind") == "rejected":
        _reject_card(str(outcome.get("reason") or "malformed"), outcome.get("payload"))
    elif isinstance(outcome, dict) and outcome.get("kind") == "scored":
        if isinstance(outcome.get("payload"), dict):
            _payload_facts(outcome["payload"])
        show_decision(outcome["result"])


guard(render)
