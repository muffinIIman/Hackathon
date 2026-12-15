"""Build and score a burst without changing the model, thresholds, or rules.

Each payment is scored against the stored history plus the earlier payments
of this same burst, so the 10-minute count grows. A ``demo`` flag is stored
on the payment when the row is logged.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd

from src.db import log_decision
from src.explain import reason_text
from src.scoring import score_payment

_RANK = {"approve": 0, "review": 1, "block": 2}


def default_payer(raw: pd.DataFrame) -> str:
    """A payer with a long legitimate history and at least one real device."""
    legit = raw.loc[raw["is_fraud"].fillna(0).astype(int) == 0, ["payer_id", "device_id"]]
    device = legit["device_id"]
    has_device = device.notna() & device.astype(str).str.len().gt(0) & device.astype(str).ne("nan")
    counts = legit.loc[has_device].groupby("payer_id").size()
    if counts.empty:
        counts = raw.groupby("payer_id").size()
    return str(counts.idxmax())


def unused_merchant(raw: pd.DataFrame, payer_id: str) -> str:
    """A merchant this payer has never paid."""
    used = set(raw.loc[raw["payer_id"] == payer_id, "merchant_id"].astype(str))
    for merchant_id in raw["merchant_id"].drop_duplicates():
        if str(merchant_id) not in used:
            return str(merchant_id)
    raise ValueError("Every merchant already appears in this payer's history.")


def usual_device(raw: pd.DataFrame, payer_id: str) -> str:
    devices = raw.loc[raw["payer_id"] == payer_id, "device_id"].dropna().astype(str)
    devices = devices.loc[devices.str.len().gt(0) & devices.ne("nan")]
    if devices.empty:
        raise ValueError("This payer has no device in their history.")
    return str(devices.mode().iloc[0])


def unseen_devices(raw: pd.DataFrame, payer_id: str, n: int) -> list[str]:
    """One device id per attack payment, none of them in this payer's history.

    The burst rule marks a device as new only on the first payment that uses
    it. A later payment on that same phone is no longer new, so the count
    can grow and the device can still be new only if each payment uses its
    own unseen device.
    """
    seen = set(raw.loc[raw["payer_id"] == payer_id, "device_id"].dropna().astype(str))
    found: list[str] = []
    i = 1
    while len(found) < n:
        candidate = f"D_DEMO_NEW_{i}"
        i += 1
        if candidate not in seen:
            found.append(candidate)
            seen.add(candidate)
    return found


def burst_amounts(n: int, low: float, high: float) -> list[float]:
    """Evenly spaced amounts inside the chosen range. The same list for both runs."""
    if n < 1:
        raise ValueError("A burst needs at least one payment.")
    if high < low:
        raise ValueError("The amount range is reversed.")
    if n == 1:
        return [float(low)]
    step = (float(high) - float(low)) / (n - 1)
    return [round(float(low) + i * step, 2) for i in range(n)]


def burst_times(start: pd.Timestamp, n: int, gap_seconds: int) -> list[pd.Timestamp]:
    """First payment just after ``start``, then one gap between each payment."""
    origin = pd.Timestamp(start) + pd.Timedelta(1, unit="s")
    gap = pd.Timedelta(int(gap_seconds), unit="s")
    return [origin + i * gap for i in range(n)]


def base_history(
    raw: pd.DataFrame,
    payer_id: str,
    merchant_id: str,
    start: pd.Timestamp,
) -> pd.DataFrame:
    """Stored payments for this payer or merchant, strictly before the burst."""
    mask = (raw["payer_id"] == payer_id) | (raw["merchant_id"] == merchant_id)
    history = raw.loc[mask & (raw["timestamp"] < start)]
    if "transaction_id" in history.columns:
        history = history.drop_duplicates(subset=["transaction_id"])
    return history


def _profile(raw: pd.DataFrame, payer_id: str, merchant_id: str) -> dict:
    payer = raw.loc[raw["payer_id"] == payer_id].iloc[0]
    merchant = raw.loc[raw["merchant_id"] == merchant_id].iloc[0]
    return {
        "payer_home_wilaya": payer["payer_home_wilaya"],
        "merchant_category": merchant["merchant_category"],
        "merchant_wilaya": merchant["merchant_wilaya"],
        "merchant_registration_date": merchant["merchant_registration_date"],
    }


def score_burst(
    raw: pd.DataFrame,
    *,
    payer_id: str,
    merchant_id: str,
    device_id: str | list[str],
    amounts: list[float],
    timestamps: list[pd.Timestamp],
    log: bool = False,
    db_path: Path | None = None,
    on_row=None,
) -> list[dict]:
    """Score the burst one payment at a time. History grows with each one."""
    if len(amounts) != len(timestamps):
        raise ValueError("Each payment needs an amount and a time.")
    devices = [device_id] * len(amounts) if isinstance(device_id, str) else list(device_id)
    if len(devices) != len(amounts):
        raise ValueError("Each payment needs a device.")
    profile = _profile(raw, payer_id, merchant_id)
    history = base_history(raw, payer_id, merchant_id, timestamps[0])
    rows: list[dict] = []
    seen_burst = False
    previous = "approve"
    for index, (amount, stamp, device) in enumerate(zip(amounts, timestamps, devices), start=1):
        payment = {
            "transaction_id": "TD" + uuid.uuid4().hex[:16].upper(),
            "timestamp": pd.Timestamp(stamp),
            "amount_dzd": float(amount),
            "payer_id": payer_id,
            "merchant_id": merchant_id,
            "device_id": device,
            "demo": "demo",
            **profile,
        }
        result = score_payment(payment, history)
        if log:
            log_decision(result, payment, path=db_path)
        row = {
            "index": index,
            "time": pd.Timestamp(stamp),
            "amount": float(amount),
            "score": float(result["score"]),
            "decision": result["decision"],
            "rules_fired": result["rules_fired"],
            "reasons": [reason_text(item) for item in result["reasons"]],
        }
        names = [rule["name"] for rule in row["rules_fired"]]
        burst = "BURST" in names
        escalated = _RANK[row["decision"]] > _RANK[previous]
        if burst and not seen_burst:
            row["escalation"] = f"Payment {index}: BURST rule fired → {row['decision']}"
            seen_burst = True
        elif escalated:
            row["escalation"] = f"Payment {index}: decision escalated → {row['decision']}"
        else:
            row["escalation"] = ""
        if _RANK[row["decision"]] >= _RANK[previous]:
            previous = row["decision"]
        rows.append(row)
        if on_row is not None:
            on_row(rows)
        history = pd.concat(
            [
                history,
                pd.DataFrame(
                    [
                        {
                            "timestamp": pd.Timestamp(stamp),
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
    return rows


def escalation_text(row: dict) -> str:
    """Visible burst alert. The stored English line stays for tests."""
    from app.i18n import t

    text = str(row.get("escalation") or "")
    decision = str(row.get("decision") or "")
    if "BURST rule fired" in text:
        return t("burst.alert.rule", n=row.get("index"), decision=decision)
    if "decision escalated" in text:
        return t("burst.alert.escalated", n=row.get("index"), decision=decision)
    return text
