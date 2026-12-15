"""Signed payment QR codes. Generation, scanning, and checks stay on this machine.

The HMAC key is created in ``data/qr_secret.key`` the first time a code is
signed. The picture is drawn with segno and read with OpenCV. A code that
fails these checks is logged as a block and is not sent to the model.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.db import log_decision

VERSION = 1
MAX_AGE = timedelta(minutes=15)
BLOCKED_ATTEMPT_REASON = "Tampered or invalid QR"
_SECRET_PATH = config.DATA_DIR / "qr_secret.key"
_HEX_SIG = re.compile(r"[0-9a-f]{64}")
_FIELDS = (
    "version",
    "merchant_id",
    "merchant_wilaya",
    "amount_dzd",
    "currency",
    "reference",
    "created_at",
    "nonce",
)

_directory: dict[str, tuple[str, str, str]] | None = None


def _secret() -> bytes:
    """Read the local HMAC key, creating it the first time."""
    path = _SECRET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            try:
                os.write(fd, (secrets.token_hex(32) + "\n").encode("ascii"))
            finally:
                os.close(fd)
    raw = path.read_text(encoding="utf-8").strip()
    if len(raw) < 32:
        raise RuntimeError(f"{path.name} is missing a usable HMAC key.")
    return raw.encode("utf-8")


def _as_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _registered(value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return ""
    except TypeError:
        if value is None:
            return ""
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _directory_from_frame(frame: pd.DataFrame) -> dict[str, tuple[str, str, str]]:
    needed = (
        "merchant_id",
        "merchant_wilaya",
        "merchant_category",
        "merchant_registration_date",
    )
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise ValueError(f"merchant table is missing columns: {missing}.")
    slim = frame.loc[:, list(needed)].dropna(subset=["merchant_id"])
    slim = slim.drop_duplicates("merchant_id", keep="first")
    found: dict[str, tuple[str, str, str]] = {}
    for row in slim.itertuples(index=False):
        found[str(row.merchant_id)] = (
            str(row.merchant_wilaya),
            str(row.merchant_category),
            _registered(row.merchant_registration_date),
        )
    return found


def remember_merchants(frame: pd.DataFrame) -> None:
    """Keep merchant wilaya, category, and registration from a frame already in memory."""
    global _directory
    if _directory is None:
        _directory = _directory_from_frame(frame)


def merchant_directory() -> dict[str, tuple[str, str, str]]:
    """merchant_id -> (wilaya, category, registration date). Loaded once."""
    global _directory
    if _directory is None:
        frame = pd.read_csv(
            config.RAW_TRANSACTIONS_CSV,
            usecols=[
                "merchant_id",
                "merchant_wilaya",
                "merchant_category",
                "merchant_registration_date",
            ],
        )
        _directory = _directory_from_frame(frame)
    return _directory


def _canonical(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _result(valid: bool, reason: str, payload: dict | None) -> dict[str, Any]:
    return {"valid": valid, "reason": reason, "payload": payload}


def _split(text: str) -> tuple[str, str]:
    body, separator, signature = text.rpartition(".")
    if not separator or not body or not signature:
        raise ValueError("malformed")
    return body, signature


def build_payload(merchant_id: str, amount_dzd: float, reference: str, created_at: Any) -> dict[str, Any]:
    """Compact payment fields for one merchant code."""
    merchant = str(merchant_id).strip()
    record = merchant_directory().get(merchant)
    if record is None:
        raise ValueError("unknown merchant")
    amount = round(float(amount_dzd), 2)
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("amount_dzd must be a positive number.")
    created = _as_utc(created_at).replace(microsecond=0)
    return {
        "version": VERSION,
        "merchant_id": merchant,
        "merchant_wilaya": record[0],
        "amount_dzd": amount,
        "currency": "DZD",
        "reference": str(reference),
        "created_at": created.isoformat(timespec="seconds"),
        "nonce": secrets.token_hex(8),
    }


def sign_payload(payload: dict) -> str:
    """HMAC-SHA256 of the compact payload, as hex."""
    digest = hmac.new(_secret(), _canonical(payload).encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()


def signed_text(payload: dict) -> str:
    """QR text: compact JSON, a dot, then the signature."""
    return _canonical(payload) + "." + sign_payload(payload)


def tamper(
    text: str,
    *,
    amount_dzd: float | None = None,
    merchant_id: str | None = None,
) -> str:
    """Change the amount or the merchant and keep the old signature."""
    if amount_dzd is None and merchant_id is None:
        raise ValueError("nothing to change")
    body, signature = _split(text)
    if not _HEX_SIG.fullmatch(signature):
        raise ValueError("malformed")
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("malformed")
    if amount_dzd is not None:
        payload["amount_dzd"] = round(float(amount_dzd), 2)
    if merchant_id is not None:
        payload["merchant_id"] = str(merchant_id)
    return _canonical(payload) + "." + signature


def make_qr_png(text: str) -> bytes:
    """Draw a QR picture with segno. No network."""
    import segno

    code = segno.make(text, error="m")
    buffer = BytesIO()
    code.save(buffer, kind="png", scale=8, border=4)
    return buffer.getvalue()


def _decode_qr(image, detector) -> str | None:
    import cv2

    try:
        found = detector.detectAndDecode(image)
    except cv2.error:
        return None
    decoded = found[0] if isinstance(found, tuple) else found
    if not isinstance(decoded, str) or not decoded:
        return None
    return decoded


def read_qr(image_bytes: bytes) -> str | None:
    """Read one QR picture with OpenCV. None when the picture has no code."""
    if not image_bytes:
        return None
    import cv2

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8).copy(), cv2.IMREAD_COLOR)
    if image is None:
        return None
    detectors = []
    if hasattr(cv2, "QRCodeDetectorAruco"):
        detectors.append(cv2.QRCodeDetectorAruco())
    detectors.append(cv2.QRCodeDetector())
    for detector in detectors:
        decoded = _decode_qr(image, detector)
        if decoded:
            return decoded
    return None


def _structured(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return "malformed"
    if any(field not in payload for field in _FIELDS):
        return "malformed"
    if type(payload["version"]) is not int:
        return "malformed"
    if not isinstance(payload["merchant_id"], str) or not payload["merchant_id"].strip():
        return "malformed"
    if not isinstance(payload["merchant_wilaya"], str) or not payload["merchant_wilaya"].strip():
        return "malformed"
    if not _number(payload["amount_dzd"]):
        return "malformed"
    if not isinstance(payload["currency"], str):
        return "malformed"
    if not isinstance(payload["reference"], str):
        return "malformed"
    if not isinstance(payload["created_at"], str):
        return "malformed"
    if not isinstance(payload["nonce"], str) or not payload["nonce"]:
        return "malformed"
    try:
        _as_utc(payload["created_at"])
    except (TypeError, ValueError):
        return "malformed"
    return None


def verify(text: str, *, now: datetime | None = None, max_age: timedelta | None = None) -> dict[str, Any]:
    """Check the signature, the merchant, and the 15-minute lifetime.

    ``reason`` is empty when the code is valid. Otherwise it is one of
    ``malformed``, ``signature mismatch (QR altered)``, ``unknown merchant``,
    or ``expired``.
    """
    if not isinstance(text, str) or not text.strip():
        return _result(False, "malformed", None)
    try:
        body, signature = _split(text.strip())
        payload = json.loads(body)
    except (ValueError, json.JSONDecodeError):
        return _result(False, "malformed", None)
    if not _HEX_SIG.fullmatch(signature):
        return _result(False, "malformed", payload if isinstance(payload, dict) else None)
    problem = _structured(payload)
    if problem:
        return _result(False, problem, payload if isinstance(payload, dict) else None)
    expected = sign_payload(payload)
    if not hmac.compare_digest(expected, signature):
        return _result(False, "signature mismatch (QR altered)", payload)
    if payload["version"] != VERSION or payload["currency"] != "DZD" or float(payload["amount_dzd"]) <= 0:
        return _result(False, "malformed", payload)
    merchant = str(payload["merchant_id"]).strip()
    if merchant not in merchant_directory():
        return _result(False, "unknown merchant", payload)
    clock = _as_utc(now or datetime.now(timezone.utc))
    age = clock - _as_utc(payload["created_at"])
    limit = MAX_AGE if max_age is None else max_age
    if age > limit:
        return _result(False, "expired", payload)
    return _result(True, "", payload)


def _transaction_id() -> str:
    return "T" + uuid.uuid4().hex[:16].upper()


def payment_from_payload(
    payload: dict,
    *,
    payer_id: str,
    payer_home_wilaya: str,
    timestamp: Any,
    transaction_id: str | None = None,
    device_id: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> dict[str, Any]:
    """Build a scoreable payment from a code that ``verify`` accepted."""
    merchant = str(payload["merchant_id"]).strip()
    record = merchant_directory().get(merchant)
    if record is None:
        raise ValueError("unknown merchant")
    wilaya, category, registered = record
    payment: dict[str, Any] = {
        "transaction_id": transaction_id or _transaction_id(),
        "timestamp": _as_utc(timestamp).replace(tzinfo=None),
        "amount_dzd": float(payload["amount_dzd"]),
        "payer_id": str(payer_id),
        "payer_home_wilaya": str(payer_home_wilaya),
        "merchant_id": merchant,
        "merchant_category": category,
        "merchant_wilaya": wilaya,
        "merchant_registration_date": registered,
        "reference": str(payload.get("reference") or ""),
    }
    if device_id:
        payment["device_id"] = device_id
    if latitude is not None and longitude is not None:
        payment["tx_latitude"] = float(latitude)
        payment["tx_longitude"] = float(longitude)
    return payment


def rejected_payment(
    *,
    payer_id: str,
    payer_home_wilaya: str,
    payload: dict | None,
    reason: str,
    timestamp: Any,
) -> dict[str, Any]:
    """A payment row for a code that did not pass ``verify``."""
    merchant_id = "unknown"
    amount = 0.0
    if isinstance(payload, dict):
        merchant = payload.get("merchant_id")
        if isinstance(merchant, str) and merchant.strip():
            merchant_id = merchant.strip()
        try:
            parsed = float(payload.get("amount_dzd"))
        except (TypeError, ValueError):
            parsed = 0.0
        if math.isfinite(parsed) and parsed > 0:
            amount = parsed
    return {
        "transaction_id": _transaction_id(),
        "timestamp": _as_utc(timestamp).replace(tzinfo=None),
        "amount_dzd": amount,
        "payer_id": str(payer_id),
        "payer_home_wilaya": str(payer_home_wilaya or ""),
        "merchant_id": merchant_id,
        "qr_reject_reason": reason,
    }


def log_rejected_qr(payment: dict, *, path=None) -> int:
    """Log a blocked attempt. The model is not called.

    The saved thresholds are copied into the row so the log stays complete.
    They are not modified.
    """
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    thresholds = json.loads(config.THRESHOLDS_JSON.read_text(encoding="utf-8"))
    result = {
        "transaction_id": str(payment["transaction_id"]),
        "decision": "block",
        "score": 0.0,
        "model_decision": "approve",
        "rules_fired": [],
        "reasons": [BLOCKED_ATTEMPT_REASON],
        "model_version": version,
        "thresholds_used": {
            "review_threshold": float(thresholds["review_threshold"]),
            "block_threshold": float(thresholds["block_threshold"]),
        },
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "latency_ms": 0.0,
    }
    return log_decision(result, payment, path=path)
