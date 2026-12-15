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


def _payment_parts(count: int, window: str) -> tuple[str, dict[str, Any]]:
    if window == "10 minutes":
        key = "reason.payments_10min"
    elif window == "hour":
        key = "reason.payments_1h"
    else:
        key = "reason.payments_24h"
    if count == 1:
        return f"{key}_one", {}
    return key, {"count": count}


def _since_parts(seconds: float) -> tuple[str, dict[str, Any]]:
    if seconds < 90:
        count = _as_int(seconds)
        if count == 1:
            return "reason.since_second_one", {}
        return "reason.since_seconds", {"count": count}
    if seconds < 90 * 60:
        count = _as_int(seconds / 60.0)
        if count == 1:
            return "reason.since_minute_one", {}
        return "reason.since_minutes", {"count": count}
    return "reason.since_hours", {"hours": f"{seconds / 3600.0:.1f}"}


def feature_parts(name: str, value: Any) -> tuple[str, dict[str, Any]]:
    """Template key and parameters for one feature sentence."""
    if name == "amount_over_payer_median":
        if _missing(value):
            return "reason.no_usual_amount", {}
        return "reason.amount_ratio", {"ratio": f"{float(value):.1f}"}
    if name == "is_new_device_for_payer":
        if _missing(value):
            return "reason.device_missing", {}
        if _on(value):
            return "reason.new_device", {}
        return "reason.known_device", {}
    if name == "payer_cnt_10min":
        return _payment_parts(_as_int(value), "10 minutes")
    if name == "payer_cnt_1h":
        return _payment_parts(_as_int(value), "hour")
    if name == "payer_cnt_24h":
        return _payment_parts(_as_int(value), "24 hours")
    if name == "payer_amt_sum_1h":
        return "reason.amount_1h", {"amount": f"{float(value):,.0f}"}
    if name == "secs_since_prev_payer_tx":
        if _missing(value):
            return "reason.no_earlier", {}
        return _since_parts(float(value))
    if name == "payer_distinct_devices_24h":
        count = _as_int(value)
        if count == 1:
            return "reason.devices_24h_one", {}
        return "reason.devices_24h", {"count": count}
    if name in {"device_id_is_missing", "is_new_device_for_payer_is_missing"}:
        if _on(value):
            return "reason.device_missing", {}
        return "reason.device_present", {}
    if name == "amount_zscore_within_category":
        if _missing(value):
            return "reason.zscore_unknown", {}
        z = float(value)
        key = "reason.zscore_above" if z >= 0 else "reason.zscore_below"
        return key, {"value": f"{abs(z):.1f}"}
    if name == "distance_from_home_km":
        if _missing(value):
            return "reason.distance_unknown", {}
        return "reason.distance", {"km": f"{float(value):.0f}"}
    if name == "wilaya_mismatch":
        if _on(value):
            return "reason.wilaya_out", {}
        return "reason.wilaya_home", {}
    if name == "location_is_missing":
        if _on(value):
            return "reason.location_unknown", {}
        return "reason.location_present", {}
    if name == "merchant_age_days":
        if _missing(value):
            return "reason.merchant_age_unknown", {}
        days = _as_int(value)
        if days == 1:
            return "reason.merchant_age_one", {}
        return "reason.merchant_age", {"days": days}
    if name == "merchant_new_payers_24h":
        count = _as_int(value)
        if count == 1:
            return "reason.new_payers_one", {}
        return "reason.new_payers", {"count": count}
    if name == "is_new_merchant_for_payer":
        if _on(value):
            return "reason.new_merchant", {}
        return "reason.known_merchant", {}
    if name == "hour":
        return "reason.hour", {"hour": f"{_as_int(value) % 24:02d}"}
    if name == "is_night":
        if _on(value):
            return "reason.night", {}
        return "reason.not_night", {}
    if name == "day_of_week":
        return f"reason.day.{_as_int(value) % 7}", {}
    if name == "hour_deviation_from_payer_usual":
        if _missing(value):
            return "reason.no_usual_time", {}
        return "reason.hour_deviation", {"hours": f"{float(value):.1f}"}
    if name == "secs_since_prev_payer_tx_is_missing":
        if _on(value):
            return "reason.no_earlier", {}
        return "reason.earlier_on_record", {}
    if name == "amount_over_payer_median_is_missing":
        if _on(value):
            return "reason.no_usual_amount", {}
        return "reason.usual_amount_on_record", {}
    if name == "distance_from_home_km_is_missing":
        if _on(value):
            return "reason.distance_unknown", {}
        return "reason.distance_on_record", {}
    if name == "hour_deviation_from_payer_usual_is_missing":
        if _on(value):
            return "reason.no_usual_time", {}
        return "reason.usual_time_on_record", {}
    if name == "merchant_category":
        return "reason.category", {"label": str(value).replace("_", " ")}
    shown = "missing" if _missing(value) else str(value)
    return "reason.generic", {"name": name.replace("_", " "), "shown": shown}


def render_reason(key: str, params: dict[str, Any] | None, language: str) -> str:
    """Fill one reason template. Numbers stay in a left-to-right run in Arabic."""
    from app.i18n import catalog

    if language not in {"en", "fr", "ar"}:
        language = "en"
    text = catalog(language).get(key)
    if text is None:
        text = catalog("en").get(key, key)
    values = dict(params or {})
    if language == "ar":
        values = {name: f"\u2066{value}\u2069" for name, value in values.items()}
    if not values:
        return text
    try:
        return text.format(**values)
    except (KeyError, IndexError, ValueError):
        return text


def feature_sentence(name: str, value: Any) -> str:
    """One analyst sentence for a model feature and its actual value."""
    key, params = feature_parts(name, value)
    return render_reason(key, params, "en")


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
        observed = _observed(name, features, model_row, merchant_category)
        key, params = feature_parts(name, observed)
        text = render_reason(key, params, "en").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        reasons.append(
            {
                "text": text,
                "key": key,
                "params": params,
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
        row = {
            "text": text,
            "contribution": float(item["contribution"]),
            "feature": item.get("feature"),
        }
        if item.get("key"):
            row["key"] = item["key"]
            row["params"] = dict(item.get("params") or {})
        out.append(row)
    for rule in rules_fired:
        text = str(rule.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        row = {
            "text": text,
            "contribution": None,
            "feature": None,
            "rule": rule.get("name"),
        }
        if rule.get("key"):
            row["key"] = rule["key"]
            row["params"] = dict(rule.get("params") or {})
        out.append(row)
    return out


def reason_text(item: Any, language: str | None = None) -> str:
    """Sentence from a stored reason, including older logs that kept a string."""
    if isinstance(item, dict) and item.get("key"):
        from app.i18n import ui_language

        chosen = language or ui_language()
        rendered = render_reason(str(item["key"]), dict(item.get("params") or {}), chosen)
        if rendered and rendered != str(item["key"]):
            return rendered
        return str(item.get("text") or rendered)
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
