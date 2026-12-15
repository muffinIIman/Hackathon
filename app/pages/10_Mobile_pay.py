"""Phone view: scan a merchant QR, confirm, then score it."""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import configure_page

configure_page("nav.pay")

from app.common import (
    choose_coordinates,
    choose_device,
    guard,
    history_before,
    location_mode,
    ltr_run,
    money,
    payer_home,
    qr_reason_text,
    shell,
)
from app.i18n import t
from app.mobile_pay import settle_qr
from app.settings_store import current_settings
from src.explain import reason_text
from src.qr import read_qr, verify


def _card(pairs: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="fact"><span>{escape(label)}</span><strong class="ltr">{escape(value)}</strong></div>'
        for label, value in pairs
    )
    st.markdown(f'<div class="profile-grid">{cells}</div>', unsafe_allow_html=True)


def _result(kind: str, title: str, detail: str) -> None:
    st.markdown(
        f'<div class="pay-result {escape(kind)}">'
        f"<strong>{escape(title)}</strong>"
        f"<p>{escape(detail)}</p></div>",
        unsafe_allow_html=True,
    )


def _top_reason(result: dict) -> str:
    reasons = result.get("reasons") or []
    if not reasons:
        return t("app.no_reason")
    text = reason_text(reasons[0]).strip()
    return text or t("app.no_reason")


def _remember(text: str | None) -> None:
    st.session_state["pay_text"] = text or ""
    st.session_state.pop("pay_outcome", None)
    st.session_state.pop("pay_checked_at", None)


def render() -> None:
    bundle = shell("pay", t("nav.pay"), t("pay.subtitle"))
    st.markdown('<div class="pay-wrap"></div>', unsafe_allow_html=True)
    payers = bundle["payers"]
    if not payers:
        st.info(t("pay.empty"))
        return

    outcome = st.session_state.get("pay_outcome")
    if isinstance(outcome, dict):
        if outcome.get("kind") == "rejected":
            reason = qr_reason_text(str(outcome.get("reason") or ""))
            _result("rejected", t("pay.rejected", reason=reason), reason)
        else:
            result = outcome.get("result") or {}
            decision = str(result.get("decision") or "review")
            if decision not in {"approve", "review", "block"}:
                decision = "review"
            _result(decision, t(f"pay.{decision}"), _top_reason(result))
        if st.button(t("pay.again"), type="primary", width="stretch"):
            for key in ("pay_outcome", "pay_text", "pay_token"):
                st.session_state.pop(key, None)
            st.session_state["pay_upload_key"] = int(st.session_state.get("pay_upload_key") or 0) + 1
            st.rerun()
        return

    upload_key = int(st.session_state.get("pay_upload_key") or 0)
    upload = st.file_uploader(t("pay.scan"), type=["png", "jpg", "jpeg"], key=f"pay_upload_{upload_key}")
    if upload is not None:
        raw = upload.getvalue()
        token = hashlib.sha256(raw).hexdigest()
        if st.session_state.get("pay_token") != token:
            st.session_state["pay_token"] = token
            _remember(read_qr(raw))
    saved = st.session_state.get("qr_text")
    if isinstance(saved, str) and saved.strip():
        if st.button(t("pay.use_saved"), width="stretch"):
            st.session_state["pay_token"] = "saved"
            _remember(saved)
            st.rerun()

    text = st.session_state.get("pay_text")
    if not isinstance(text, str) or not text:
        if upload is not None and st.session_state.get("pay_token"):
            _result("rejected", t("pay.rejected", reason=t("pay.unreadable")), t("pay.unreadable"))
        return

    limit = timedelta(minutes=int(current_settings()["qr_expiry_minutes"]))
    checked = verify(text, max_age=limit)
    if not checked["valid"]:
        default = bundle["default_payer"] if bundle["default_payer"] in payers else payers[0]
        home = payer_home(bundle, default) or bundle["wilayas"][0]
        settled = settle_qr(text, default, home, history_before(bundle, default, "", pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))), max_age=limit)
        st.session_state["pay_outcome"] = settled
        st.rerun()

    payload = checked["payload"]
    try:
        shown = money(float(payload.get("amount_dzd")))
    except (TypeError, ValueError):
        shown = "—"
    with st.container(border=True):
        st.markdown(f'<div class="card-title">{escape(t("pay.confirm"))}</div>', unsafe_allow_html=True)
        _card(
            [
                (t("qr.fact.merchant"), ltr_run(str(payload.get("merchant_id") or "—"))),
                (t("qr.fact.amount"), shown),
                (t("qr.fact.reference"), ltr_run(str(payload.get("reference") or "—"))),
            ]
        )
        payer_id = st.selectbox(
            t("pay.payer"),
            payers,
            index=payers.index(bundle["default_payer"]) if bundle["default_payer"] in payers else 0,
            key="pay_payer",
        )
        if st.button(t("pay.button"), type="primary", width="stretch"):
            home = payer_home(bundle, payer_id) or bundle["wilayas"][0]
            stamp = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
            merchant_id = str(payload.get("merchant_id") or "")
            coords = choose_coordinates(home, location_mode("home"))
            latitude, longitude = coords if coords is not None else (None, None)
            settled = settle_qr(
                text,
                payer_id,
                home,
                history_before(bundle, payer_id, merchant_id, stamp),
                max_age=limit,
                device_id=choose_device(bundle, payer_id, "usual"),
                latitude=latitude,
                longitude=longitude,
            )
            st.session_state["pay_outcome"] = settled
            st.rerun()


guard(render)
