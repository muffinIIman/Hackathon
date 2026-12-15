"""Payment QR codes: sign, scan, reject a tampered code, then score a valid one."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from src.db import list_decisions
from src.qr import (
    BLOCKED_ATTEMPT_REASON,
    build_payload,
    log_rejected_qr,
    make_qr_png,
    merchant_directory,
    payment_from_payload,
    read_qr,
    rejected_payment,
    signed_text,
    tamper,
    verify,
)
from src.scoring import score_payment


def _merchant_id() -> str:
    return sorted(merchant_directory())[0]


def _fresh(merchant_id: str, amount: float = 725.5, reference: str = "INV.2026.1") -> dict:
    return build_payload(merchant_id, amount, reference, datetime.now(timezone.utc))


def test_generate_read_verify_round_trip() -> None:
    payload = _fresh(_merchant_id())
    text = signed_text(payload)
    assert text.startswith("{")
    assert '"currency":"DZD"' in text
    png = make_qr_png(text)
    assert png.startswith(b"\x89PNG")
    read_back = read_qr(png)
    assert read_back == text
    checked = verify(read_back)
    assert checked["valid"] is True
    assert checked["reason"] == ""
    assert checked["payload"]["merchant_id"] == payload["merchant_id"]
    assert checked["payload"]["merchant_wilaya"] == payload["merchant_wilaya"]
    assert checked["payload"]["amount_dzd"] == payload["amount_dzd"]
    assert checked["payload"]["reference"] == "INV.2026.1"
    assert checked["payload"]["nonce"] == payload["nonce"]
    assert read_qr(b"this is not a picture") is None
    assert verify("not a code")["reason"] == "malformed"


def test_altered_amount_is_a_signature_mismatch() -> None:
    payload = _fresh(_merchant_id(), amount=500)
    text = signed_text(payload)
    altered = tamper(text, amount_dzd=payload["amount_dzd"] + 1000)
    assert altered.rsplit(".", 1)[1] == text.rsplit(".", 1)[1]
    checked = verify(altered)
    assert checked["valid"] is False
    assert checked["reason"] == "signature mismatch (QR altered)"
    assert checked["payload"]["amount_dzd"] == payload["amount_dzd"] + 1000


def test_altered_merchant_is_a_signature_mismatch() -> None:
    payload = _fresh(_merchant_id(), amount=800)
    text = signed_text(payload)
    altered = tamper(text, merchant_id=payload["merchant_id"] + "_OTHER")
    checked = verify(altered)
    assert checked["valid"] is False
    assert checked["reason"] == "signature mismatch (QR altered)"
    assert checked["payload"]["merchant_id"] != payload["merchant_id"]


def test_unknown_merchant_is_rejected() -> None:
    payload = _fresh(_merchant_id(), amount=300)
    payload["merchant_id"] = "M_NOT_A_MERCHANT"
    assert payload["merchant_id"] not in merchant_directory()
    checked = verify(signed_text(payload))
    assert checked["valid"] is False
    assert checked["reason"] == "unknown merchant"


def test_expired_code_is_rejected() -> None:
    created = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    payload = build_payload(_merchant_id(), 150, "OLD", created)
    text = signed_text(payload)
    still_good = verify(text, now=created + timedelta(minutes=15))
    assert still_good["valid"] is True
    expired = verify(text, now=created + timedelta(minutes=15, seconds=1))
    assert expired["valid"] is False
    assert expired["reason"] == "expired"


def test_valid_qr_payment_reaches_score_payment() -> None:
    merchant_id = _merchant_id()
    payload = _fresh(merchant_id, amount=640)
    checked = verify(read_qr(make_qr_png(signed_text(payload))))
    assert checked["valid"] is True
    wilaya = merchant_directory()[merchant_id][0]
    stamp = datetime.now(timezone.utc).replace(tzinfo=None)
    payment = payment_from_payload(
        checked["payload"],
        payer_id="P_QR",
        payer_home_wilaya=wilaya,
        timestamp=stamp,
        device_id="D_QR",
        latitude=36.75,
        longitude=3.06,
    )
    history = pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "payer_id": pd.Series(dtype="object"),
            "merchant_id": pd.Series(dtype="object"),
            "amount_dzd": pd.Series(dtype="float64"),
            "device_id": pd.Series(dtype="object"),
        }
    )
    result = score_payment(payment, history)
    assert payment["amount_dzd"] == payload["amount_dzd"]
    assert payment["merchant_id"] == merchant_id
    assert result["transaction_id"] == payment["transaction_id"]
    assert result["decision"] in ("approve", "review", "block")
    assert 0.0 <= result["score"] <= 1.0


def test_rejected_qr_is_logged_as_a_blocked_attempt(tmp_path) -> None:
    payload = _fresh(_merchant_id(), amount=420)
    altered = tamper(signed_text(payload), amount_dzd=9420)
    checked = verify(altered)
    assert checked["reason"] == "signature mismatch (QR altered)"
    payment = rejected_payment(
        payer_id="P_QR",
        payer_home_wilaya="Alger",
        payload=checked["payload"],
        reason=checked["reason"],
        timestamp=datetime.now(timezone.utc),
    )
    log_rejected_qr(payment, path=tmp_path / "qr.db")
    stored = list_decisions(path=tmp_path / "qr.db")[0]
    assert stored["decision"] == "block"
    assert stored["reasons"] == [BLOCKED_ATTEMPT_REASON]
    assert stored["payment"]["qr_reject_reason"] == "signature mismatch (QR altered)"
    assert stored["payment"]["amount_dzd"] == 9420
