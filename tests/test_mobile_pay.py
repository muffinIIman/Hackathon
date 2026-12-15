"""Phone payment: a valid code is scored, a tampered code is rejected."""
from __future__ import annotations

import ipaddress
from datetime import datetime, timezone

import pandas as pd

from app.phone_link import local_ipv4, phone_qr_png, phone_url
from app.mobile_pay import settle_qr
from src.db import list_decisions
from src.qr import build_payload, merchant_directory, signed_text, tamper


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "payer_id": pd.Series(dtype="object"),
            "merchant_id": pd.Series(dtype="object"),
            "amount_dzd": pd.Series(dtype="float64"),
            "device_id": pd.Series(dtype="object"),
        }
    )


def _text(amount: float = 640.0) -> str:
    merchant_id = sorted(merchant_directory())[0]
    payload = build_payload(merchant_id, amount, "INV.PHONE.1", datetime.now(timezone.utc))
    return signed_text(payload)


def test_valid_qr_is_scored_and_logged(tmp_path) -> None:
    outcome = settle_qr(
        _text(),
        "P_PHONE",
        "Alger",
        _history(),
        path=tmp_path / "pay.db",
        device_id="D_PHONE",
    )
    assert outcome["kind"] == "scored"
    result = outcome["result"]
    assert result["decision"] in ("approve", "review", "block")
    assert 0.0 <= result["score"] <= 1.0
    stored = list_decisions(path=tmp_path / "pay.db")
    assert len(stored) == 1
    assert stored[0]["transaction_id"] == result["transaction_id"]
    assert stored[0]["decision"] == result["decision"]
    assert stored[0]["payment"]["payer_id"] == "P_PHONE"


def test_tampered_qr_is_rejected_and_logged(tmp_path) -> None:
    altered = tamper(_text(500.0), amount_dzd=1500.0)
    outcome = settle_qr(
        altered,
        "P_PHONE",
        "Alger",
        _history(),
        path=tmp_path / "reject.db",
    )
    assert outcome["kind"] == "rejected"
    assert outcome["reason"] == "signature mismatch (QR altered)"
    stored = list_decisions(path=tmp_path / "reject.db")
    assert len(stored) == 1
    assert stored[0]["decision"] == "block"
    assert stored[0]["payment"]["qr_reject_reason"] == "signature mismatch (QR altered)"
    assert stored[0]["score"] == 0.0


def test_phone_url_uses_the_laptop_address() -> None:
    assert phone_url("192.168.4.20") == "http://192.168.4.20:8501"
    assert phone_url("10.8.0.2", port=8501) == "http://10.8.0.2:8501"
    host = local_ipv4()
    addr = ipaddress.ip_address(host)
    assert addr.version == 4
    assert addr.is_loopback or (addr.is_private and not addr.is_loopback)
    url = phone_url()
    assert url == "http://" + host + ":8501"
    png = phone_qr_png(url)
    assert png.startswith(b"\x89PNG")


def test_phone_layout_fits_a_narrow_screen() -> None:
    from pathlib import Path

    css = (Path(__file__).resolve().parents[1] / "app/common.py").read_text(encoding="utf-8")
    assert "@media (max-width: 767px)" in css
    assert "repeat(2, minmax(0, 1fr))" in css
    assert "min-height: 48px" in css
    assert "font-size: 16px" in css
    assert "overflow-x: auto" in css
    assert 'initial_sidebar_state="auto"' in css
