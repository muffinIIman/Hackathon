"""Plain-language reasons from SHAP on the saved XGBoost model.

``TreeExplainer`` is built once and reused. It reads the saved model and
does not refit it, and it does not change thresholds or rules.

The top three features that push the score up become analyst sentences.
Each fired rule's text is added after those sentences. A sentence already
produced by SHAP is not repeated.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pandas as pd
import shap

_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_NIGHT = "Payment during the night (01:00–05:00)"
_DUST = 1e-3

_explainer: Any = None
_explainer_model_id: int | None = None
_explainer_lock = threading.Lock()


def tree_explainer(model: Any) -> Any:
    """Return the cached TreeExplainer for this model object."""
    global _explainer, _explainer_model_id
    model_id = id(model)
    with _explainer_lock:
        if _explainer is None or _explainer_model_id != model_id:
            _explainer = shap.TreeExplainer(model)
            _explainer_model_id = model_id
        return _explainer


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _on(value: Any) -> bool:
    return not _missing(value) and float(value) >= 0.5


def _as_int(value: Any) -> int:
    return int(round(float(value)))


def _payments(count: int, window: str) -> str:
    if count == 1:
        return f"1 payment in the last {window}"
    return f"{count} payments in the last {window}"


def _since_previous(seconds: float) -> str:
    if seconds < 90:
        count = _as_int(seconds)
        unit = "second" if count == 1 else "seconds"
        return f"{count} {unit} since the previous payment"
    if seconds < 90 * 60:
        count = _as_int(seconds / 60.0)
        unit = "minute" if count == 1 else "minutes"
        return f"{count} {unit} since the previous payment"
    hours = seconds / 3600.0
    return f"{hours:.1f} hours since the previous payment"


def feature_sentence(name: str, value: Any) -> str:
    """One analyst sentence for a model feature and its actual value."""
    if name == "amount_over_payer_median":
        if _missing(value):
            return "No usual amount yet for this payer"
        return f"Amount is {float(value):.1f}× this payer's usual"
    if name == "is_new_device_for_payer":
        if _missing(value):
            return "Device information missing"
        if _on(value):
            return "First payment from this device"
        return "Payment from a device this payer has used"
    if name == "payer_cnt_10min":
        return _payments(_as_int(value), "10 minutes")
    if name == "payer_cnt_1h":
        return _payments(_as_int(value), "hour")
    if name == "payer_cnt_24h":
        return _payments(_as_int(value), "24 hours")
    if name == "payer_amt_sum_1h":
        return f"{float(value):,.0f} DZD paid in the last hour"
    if name == "secs_since_prev_payer_tx":
        if _missing(value):
            return "No earlier payment from this payer"
        return _since_previous(float(value))
    if name == "payer_distinct_devices_24h":
        count = _as_int(value)
        if count == 1:
            return "1 different device in the last 24 hours"
        return f"{count} different devices in the last 24 hours"
    if name == "device_id_is_missing":
        if _on(value):
            return "Device information missing"
        return "Device information is on the payment"
    if name == "amount_zscore_within_category":
        if _missing(value):
            return "Amount cannot be compared with this category yet"
        z = float(value)
        side = "above" if z >= 0 else "below"
        return (
            f"Amount is {abs(z):.1f} standard deviations {side} "
            "the usual for this category"
        )
    if name == "distance_from_home_km":
        if _missing(value):
            return "Distance from home is unavailable"
        return f"Payment {float(value):.0f} km from home"
    if name == "wilaya_mismatch":
        if _on(value):
            return "Merchant is outside this payer's home wilaya"
        return "Merchant is in this payer's home wilaya"
    if name == "location_is_missing":
        if _on(value):
            return "Location unavailable"
        return "Location is on the payment"
    if name == "merchant_age_days":
        if _missing(value):
            return "Merchant registration date is missing"
        days = _as_int(value)
        unit = "day" if days == 1 else "days"
        return f"Merchant registered {days} {unit} ago"
    if name == "merchant_new_payers_24h":
        count = _as_int(value)
        if count == 1:
            return "1 new payer at this merchant in the last 24 hours"
        return f"{count} new payers at this merchant in the last 24 hours"
    if name == "is_new_merchant_for_payer":
        if _on(value):
            return "First payment at this merchant"
        return "A merchant this payer has paid before"
    if name == "hour":
        return f"Payment at {_as_int(value) % 24:02d}:00"
    if name == "is_night":
        if _on(value):
            return _NIGHT
        return "Payment is outside the night window (01:00–05:00)"
    if name == "day_of_week":
        index = _as_int(value) % 7
        return f"Payment on {_WEEKDAYS[index]}"
    if name == "hour_deviation_from_payer_usual":
        if _missing(value):
            return "No usual time of day yet for this payer"
        return f"{float(value):.1f} hours from this payer's usual time"
    if name == "secs_since_prev_payer_tx_is_missing":
        if _on(value):
            return "No earlier payment from this payer"
        return "An earlier payment from this payer is on record"
    if name == "is_new_device_for_payer_is_missing":
        if _on(value):
            return "Device information missing"
        return "Device information is on the payment"
    if name == "amount_over_payer_median_is_missing":
        if _on(value):
            return "No usual amount yet for this payer"
        return "A usual amount is on record for this payer"
    if name == "distance_from_home_km_is_missing":
        if _on(value):
            return "Distance from home is unavailable"
        return "Distance from home is on record"
    if name == "hour_deviation_from_payer_usual_is_missing":
        if _on(value):
            return "No usual time of day yet for this payer"
        return "A usual time of day is on record for this payer"
    if name == "merchant_category":
        label = str(value).replace("_", " ")
        return f"Merchant category is {label}"
    shown = "missing" if _missing(value) else value
    return f"{name.replace('_', ' ')} is {shown}"


def _observed(name: str, features: dict[str, Any], model_row: pd.Series, merchant_category: str) -> Any:
    """Value the payer actually had. Imputed medians are not quoted."""
    if name == "merchant_category":
        return merchant_category
    if name in features:
        return features[name]
    return model_row[name]


def top_shap_reasons(
    model: Any,
    matrix: pd.DataFrame,
    features: dict[str, Any],
    merchant_category: str,
) -> list[dict[str, Any]]:
    """Up to three features that push this payment's score up."""
    if len(matrix) != 1:
        raise ValueError("SHAP reasons are computed for one payment at a time.")
    explainer = tree_explainer(model)
    values = explainer.shap_values(matrix, check_additivity=False)
    if isinstance(values, list):
        values = values[-1]
    grid = np.asarray(values, dtype=float)
    row = grid[0] if grid.ndim == 2 else grid.reshape(-1)
    names = [str(column) for column in matrix.columns]
    if len(row) != len(names):
        raise RuntimeError(
            f"SHAP returned {len(row)} values for {len(names)} features."
        )
    ranked = [
        (names[index], float(row[index]))
        for index in range(len(names))
        if float(row[index]) > _DUST
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    model_row = matrix.iloc[0]
    reasons = []
    seen: set[str] = set()
    for name, contribution in ranked[:3]:
        text = feature_sentence(name, _observed(name, features, model_row, merchant_category)).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        reasons.append(
            {
                "text": text,
                "contribution": contribution,
                "feature": name,
            }
        )
    return reasons


def merge_reasons(shap_reasons: list[dict[str, Any]], rules_fired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """SHAP sentences first, then each fired rule, without a repeated sentence."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in shap_reasons:
        text = str(item.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(
            {
                "text": text,
                "contribution": float(item["contribution"]),
                "feature": item.get("feature"),
            }
        )
    for rule in rules_fired:
        text = str(rule.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(
            {
                "text": text,
                "contribution": None,
                "feature": None,
                "rule": rule.get("name"),
            }
        )
    return out


def reason_text(item: Any) -> str:
    """Sentence from a stored reason, including older logs that kept a string."""
    if isinstance(item, dict):
        return str(item.get("text") or "")
    return str(item)


def reason_contribution(item: Any) -> float | None:
    """Positive SHAP contribution, or None for a rule sentence or an old log row."""
    if not isinstance(item, dict) or item.get("contribution") is None:
        return None
    try:
        value = float(item["contribution"])
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value <= 0:
        return None
    return value
