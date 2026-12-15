"""Identity check from the three MRZ lines. The photo and the name are not stored."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page

configure_page("nav.identity")

from app.common import guard, ltr_run, shell
from app.i18n import t
from src.kyc.mrz import mask_name, parse_td1, unreadable
from src.kyc.ocr import read_card
from src.kyc.store import record_check

_TONE = {
    "VALID": "approve",
    "EXPIRED": "review",
    "INVALID": "block",
    "UNREADABLE": "rejected",
}
_REASON = {
    "tesseract_missing": "kyc.unreadable.tesseract",
    "image": "kyc.unreadable.image",
    "lines": "kyc.unreadable.lines",
    "date": "kyc.unreadable.lines",
}
_CHECK_LABELS = (
    ("document_number", "kyc.check.document"),
    ("birth_date", "kyc.check.birth"),
    ("expiry_date", "kyc.check.expiry"),
    ("composite", "kyc.check.composite"),
)


def _detail(result: dict) -> str:
    if result["verdict"] != "UNREADABLE":
        return t("kyc.privacy")
    return t(_REASON.get(str(result.get("reason") or ""), "kyc.unreadable.lines"))


def _show(result: dict) -> None:
    tone = _TONE.get(str(result["verdict"]), "rejected")
    title = t(f"kyc.verdict.{str(result['verdict']).lower()}")
    st.markdown(
        f'<div class="pay-result {tone}">'
        f'<div class="pay-result-title">{escape(title)}</div>'
        f'<p>{escape(_detail(result))}</p></div>',
        unsafe_allow_html=True,
    )
    if result["verdict"] == "UNREADABLE":
        return
    sex = str(result.get("sex") or "")
    sex_shown = t("kyc.sex.unspecified") if sex in {"", "<"} else sex
    pairs = (
        (t("kyc.field.document"), ltr_run(str(result.get("document_number") or ""))),
        (t("kyc.field.nationality"), ltr_run(str(result.get("nationality") or ""))),
        (t("kyc.field.birth"), ltr_run(str(result.get("birth_date") or ""))),
        (t("kyc.field.sex"), ltr_run(sex_shown)),
        (t("kyc.field.expiry"), ltr_run(str(result.get("expiry_date") or ""))),
        (t("kyc.field.surname"), mask_name(str(result.get("surname") or ""))),
        (t("kyc.field.given"), mask_name(str(result.get("given_names") or ""))),
    )
    cells = "".join(
        f'<div class="fact"><span>{escape(label)}</span><strong class="ltr">{escape(value)}</strong></div>'
        for label, value in pairs
    )
    st.markdown(f'<div class="profile-grid">{cells}</div>', unsafe_allow_html=True)
    checks = result.get("checks") or {}
    marks = "".join(
        f'<div class="fact"><span>{escape(t(label))}</span>'
        f'<strong class="ltr">{"✅" if checks.get(code) else "❌"}</strong></div>'
        for code, label in _CHECK_LABELS
    )
    st.markdown(f'<div class="profile-grid">{marks}</div>', unsafe_allow_html=True)


def render() -> None:
    shell("identity", t("nav.identity"), t("kyc.subtitle"))
    agreed = st.checkbox(t("kyc.consent"), key="kyc_consent")
    if not agreed:
        st.info(t("kyc.consent.need"))
        return
    pending = st.session_state.get("kyc_for_review")
    if not isinstance(pending, dict):
        pending = {}
    payer_default = str(pending.get("payer_id") or "")
    transaction_id = str(pending.get("transaction_id") or "").strip()
    token = (payer_default, transaction_id)
    if st.session_state.get("kyc_review_token") != token:
        st.session_state["kyc_review_token"] = token
        st.session_state["kyc_payer"] = payer_default
    payer = st.text_input(t("kyc.payer"), key="kyc_payer")
    if transaction_id:
        st.caption(t("kyc.payment", transaction_id=ltr_run(transaction_id)))
    upload = st.file_uploader(t("kyc.upload"), type=["png", "jpg", "jpeg"], key="kyc_upload")
    pasted = st.text_area(t("kyc.paste"), key="kyc_lines", height=110)
    if not st.button(t("kyc.button"), type="primary", width="stretch"):
        return
    if upload is not None:
        result = read_card(upload.getvalue())
    else:
        typed = [line for line in str(pasted or "").splitlines() if line.strip()]
        result = parse_td1(typed) if typed else unreadable("lines")
    record_check(
        result,
        payer_id=str(payer or ""),
        transaction_id=transaction_id,
    )
    _show(result)


guard(render)
