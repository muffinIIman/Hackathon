"""Customer QR payment. Uses the saved scorer and does not change it."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.db import log_decision
from src.qr import log_rejected_qr, payment_from_payload, rejected_payment, verify
from src.scoring import score_payment


def settle_qr(
    text: str,
    payer_id: str,
    home: str,
    history: pd.DataFrame,
    *,
    max_age: timedelta | None = None,
    path: Path | None = None,
    device_id: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    when: datetime | None = None,
) -> dict:
    """Verify a code, then score and log it, or log the rejection."""
    clock = when or datetime.now(timezone.utc)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=timezone.utc)
    checked = verify(text, now=clock, max_age=max_age)
    stamp = pd.Timestamp(clock.astimezone(timezone.utc).replace(tzinfo=None))
    if not checked["valid"]:
        payment = rejected_payment(
            payer_id=payer_id,
            payer_home_wilaya=home,
            payload=checked.get("payload") if isinstance(checked.get("payload"), dict) else None,
            reason=str(checked.get("reason") or "malformed"),
            timestamp=stamp,
        )
        log_rejected_qr(payment, path=path)
        return {
            "kind": "rejected",
            "reason": str(payment["qr_reject_reason"]),
            "payload": checked.get("payload"),
        }
    payload = checked["payload"]
    payment = payment_from_payload(
        payload,
        payer_id=payer_id,
        payer_home_wilaya=home,
        timestamp=stamp,
        device_id=device_id,
        latitude=latitude,
        longitude=longitude,
    )
    result = score_payment(payment, history)
    log_decision(result, payment, path=path)
    return {"kind": "scored", "result": result, "payload": payload}
