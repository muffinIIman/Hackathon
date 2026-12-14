"""Score one QR payment with the saved model and the business rules.

``score_payment`` builds features with ``compute_online_features`` from the
bank's past payments, scores that one row through ``src.model_io``, and
returns the more severe of the model cutoff and the fired rules.

The validation report (``python -m src.scoring``) uses the already-built batch
features and the vectorized rules. Days 76–90 are dropped before scoring.

Run (local CPU, project venv):
    python -m src.scoring
"""
from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.features import FEATURE_COLUMNS, compute_online_features
from src.model_io import load_model, prepare_features
from src.rules import apply_rules, apply_rules_vectorized, load_rule_severities
from src.train_baseline import SCENARIOS

_DECISIONS = ("approve", "review", "block")
_RANK = {"approve": 0, "review": 1, "block": 2}

# Device and coordinates may be absent. Everything else is required to score.
_REQUIRED_FIELDS = (
    "transaction_id",
    "timestamp",
    "amount_dzd",
    "payer_id",
    "payer_home_wilaya",
    "merchant_id",
    "merchant_category",
    "merchant_wilaya",
    "merchant_registration_date",
)
_HISTORY_COLUMNS = ("timestamp", "payer_id", "merchant_id", "amount_dzd", "device_id")

_artifacts: dict[str, Any] | None = None


def _load_artifacts() -> dict[str, Any]:
    """Load the model, preprocessing, thresholds and category stats once."""
    global _artifacts
    if _artifacts is not None:
        return _artifacts

    model, preprocess = load_model()
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    if preprocess["model_version"] != version:
        raise RuntimeError(
            f"preprocess.json model_version {preprocess['model_version']!r} "
            f"does not match {version!r}."
        )
    thresholds = json.loads(config.THRESHOLDS_JSON.read_text(encoding="utf-8"))
    if thresholds.get("model_version") != version:
        raise RuntimeError(
            f"thresholds.json model_version {thresholds.get('model_version')!r} "
            f"does not match {version!r}."
        )
    review = float(thresholds["review_threshold"])
    block = float(thresholds["block_threshold"])
    if not review < block:
        raise RuntimeError(
            f"review threshold {review} is not below block threshold {block}."
        )
    if not config.CATEGORY_STATS_PKL.exists():
        raise FileNotFoundError(
            f"Missing {config.CATEGORY_STATS_PKL}. Run `python -m src.features` first."
        )
    with open(config.CATEGORY_STATS_PKL, "rb") as f:
        category_stats = pickle.load(f)

    _artifacts = {
        "model": model,
        "preprocess": preprocess,
        "model_version": version,
        "review_threshold": review,
        "block_threshold": block,
        "category_stats": category_stats,
    }
    return _artifacts


def _require_payment(payment: dict) -> float:
    if not isinstance(payment, dict):
        raise TypeError("payment must be a dict.")
    missing = [key for key in _REQUIRED_FIELDS if key not in payment]
    if missing:
        raise ValueError(f"Payment is missing required fields: {missing}.")
    if payment["transaction_id"] is None or str(payment["transaction_id"]).strip() == "":
        raise ValueError("transaction_id is empty.")
    try:
        amount = float(payment["amount_dzd"])
    except (TypeError, ValueError) as exc:
        raise ValueError("amount_dzd must be a positive number.") from exc
    if not np.isfinite(amount) or amount <= 0:
        raise ValueError("amount_dzd must be a positive number.")
    try:
        pd.Timestamp(payment["timestamp"])
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamp is not a valid datetime.") from exc
    return amount


def _prepare_history(history: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(history, pd.DataFrame):
        raise TypeError("history must be a pandas DataFrame of past payments.")
    absent = [col for col in _HISTORY_COLUMNS if col not in history.columns]
    if absent:
        raise ValueError(f"history is missing columns: {absent}.")
    if len(history) == 0:
        return history
    if pd.api.types.is_datetime64_any_dtype(history["timestamp"]):
        return history
    out = history.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _is_one(value: Any) -> bool:
    return _finite(value) and float(value) == 1.0


def _feature_reasons(features: dict[str, Any]) -> list[str]:
    """Up to three plain-language reasons, strongest signal first."""
    ranked: list[tuple[float, str]] = []

    ratio = features.get("amount_over_payer_median")
    if _finite(ratio) and float(ratio) >= 2:
        ranked.append((float(ratio), f"Amount is {float(ratio):.1f}× this payer's usual"))

    if _is_one(features.get("is_new_device_for_payer")):
        ranked.append((6.0, "First payment from this device"))

    cnt_10 = features.get("payer_cnt_10min")
    if _finite(cnt_10) and float(cnt_10) >= 3:
        ranked.append((float(cnt_10) + 2.0, f"{int(cnt_10)} payments in the last 10 minutes"))

    age = features.get("merchant_age_days")
    if _finite(age) and float(age) < 14:
        ranked.append((8.0, f"Merchant registered {int(age)} days ago"))

    distance = features.get("distance_from_home_km")
    if _finite(distance) and float(distance) >= 100:
        ranked.append((min(float(distance) / 100.0, 12.0), f"Payment {float(distance):.0f} km from home"))

    if _is_one(features.get("is_new_merchant_for_payer")):
        ranked.append((3.0, "First payment at this merchant"))

    if _is_one(features.get("wilaya_mismatch")):
        ranked.append((4.0, "Merchant is outside this payer's home wilaya"))

    if _is_one(features.get("is_night")):
        ranked.append((5.0, "Payment during the night (01:00–05:00)"))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in ranked[:3]]


def _model_decision(score: float, review: float, block: float) -> str:
    if score >= block:
        return "block"
    if score >= review:
        return "review"
    return "approve"


def _most_severe(decisions: list[str]) -> str:
    return max(decisions, key=lambda name: _RANK[name])


def _score_frame(frame: pd.DataFrame, artifacts: dict[str, Any]) -> np.ndarray:
    matrix = prepare_features(frame, artifacts["preprocess"])
    return artifacts["model"].predict_proba(matrix)[:, 1]


def score_payment(payment: dict, history: pd.DataFrame) -> dict[str, Any]:
    """Score one payment against strictly earlier history.

    ``history`` is the bank's past raw payments. Rows at or after this
    payment's timestamp are ignored.
    """
    started = time.perf_counter()
    _require_payment(payment)
    history = _prepare_history(history)
    artifacts = _load_artifacts()

    features = compute_online_features(
        payment,
        history,
        category_stats=artifacts["category_stats"],
    )
    frame = pd.DataFrame([{**features, "merchant_category": payment["merchant_category"]}])
    score = float(_score_frame(frame, artifacts)[0])
    model_decision = _model_decision(
        score, artifacts["review_threshold"], artifacts["block_threshold"]
    )
    rules_fired = apply_rules(payment, features)
    rule_decisions = [row["severity"] for row in rules_fired]
    decision = _most_severe([model_decision, *rule_decisions])
    # Every fired rule's text stays in the reasons, including when the model
    # has already sent the payment to review or block.
    reasons = _feature_reasons(features) + [row["text"] for row in rules_fired]

    return {
        "transaction_id": str(payment["transaction_id"]),
        "decision": decision,
        "score": score,
        "model_decision": model_decision,
        "rules_fired": rules_fired,
        "reasons": reasons,
        "model_version": artifacts["model_version"],
        "thresholds_used": {
            "review_threshold": artifacts["review_threshold"],
            "block_threshold": artifacts["block_threshold"],
        },
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
    }


def _day_index(timestamps: pd.Series) -> pd.Series:
    start = pd.Timestamp(config.START_DATE)
    return ((timestamps - start).dt.days + 1).astype(int)


def _load_validation() -> pd.DataFrame:
    """Validation payments with batch features. Test days are dropped first."""
    raw = pd.read_csv(config.RAW_TRANSACTIONS_CSV, parse_dates=["timestamp"])
    raw["day"] = _day_index(raw["timestamp"])
    test_lo, _test_hi = config.TEST_DAYS
    raw = raw.loc[raw["day"] < test_lo].copy()

    val_lo, val_hi = config.VAL_DAYS
    val = raw.loc[(raw["day"] >= val_lo) & (raw["day"] <= val_hi)].copy()
    if val.empty:
        raise RuntimeError("Validation slice is empty.")
    if int(val["day"].min()) < val_lo or int(val["day"].max()) > val_hi:
        raise RuntimeError(f"Validation frame is not restricted to days {val_lo}–{val_hi}.")
    if int(val["day"].max()) >= test_lo:
        raise RuntimeError("Validation frame contains test-period rows.")

    features = pd.read_pickle(config.PROCESSED_DIR / "features.pkl")
    keep = features.loc[
        features["transaction_id"].isin(set(val["transaction_id"])),
        ["transaction_id", *FEATURE_COLUMNS],
    ]
    merged = val.merge(keep, on="transaction_id", how="left", validate="one_to_one")
    if len(merged) != len(val):
        raise RuntimeError("Feature merge changed the validation row count.")
    if merged["payer_cnt_10min"].isna().any():
        raise RuntimeError("Some validation rows did not match features.pkl.")
    return merged


def _rule_ranks(payments: pd.DataFrame, features: pd.DataFrame) -> np.ndarray:
    fired = apply_rules_vectorized(payments, features)
    severities = load_rule_severities()
    rank = np.zeros(len(payments), dtype=np.int8)
    for name, severity in severities.items():
        mask = fired[f"{name}_fired"].to_numpy()
        level = np.int8(_RANK[severity])
        rank = np.maximum(rank, np.where(mask, level, 0).astype(np.int8))
    return rank


def _bucket(y: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    fraud = y == 1
    return {
        "payments": int(mask.sum()),
        "fraud": int((mask & fraud).sum()),
        "legit": int((mask & ~fraud).sum()),
    }


def _scenario_rows(val: pd.DataFrame, flagged: np.ndarray) -> list[dict[str, Any]]:
    scenario = val["fraud_scenario"].fillna("").str.replace("__label_noise", "", regex=False)
    is_fraud = val["is_fraud"].to_numpy() == 1
    rows = []
    for name in SCENARIOS:
        mask = is_fraud & (scenario.to_numpy() == name)
        total = int(mask.sum())
        caught = int((mask & flagged).sum())
        rows.append(
            {
                "scenario": name,
                "caught": caught,
                "fraud": total,
                "label": f"{caught}/{total}",
                "recall": (caught / total) if total else None,
            }
        )
    return rows


def evaluate_combined_validation() -> dict[str, Any]:
    """Model plus rules on days 61–75, using batch features."""
    artifacts = _load_artifacts()
    val = _load_validation()
    y = val["is_fraud"].to_numpy(dtype=int)
    n_payments = len(val)
    n_fraud = int(y.sum())
    n_legit = n_payments - n_fraud

    scores = _score_frame(val, artifacts)
    model_rank = np.array(
        [
            _RANK[_model_decision(float(score), artifacts["review_threshold"], artifacts["block_threshold"])]
            for score in scores
        ],
        dtype=np.int8,
    )
    rule_rank = _rule_ranks(val, val)
    final_rank = np.maximum(model_rank, rule_rank)
    names = np.array(_DECISIONS)

    decisions = {
        name: _bucket(y, final_rank == _RANK[name])
        for name in _DECISIONS
    }
    if sum(row["payments"] for row in decisions.values()) != n_payments:
        raise RuntimeError("approve / review / block do not partition validation.")

    block = final_rank == _RANK["block"]
    flagged = final_rank >= _RANK["review"]
    block_n = int(block.sum())
    block_tp = int((block & (y == 1)).sum())
    flagged_n = int(flagged.sum())
    flagged_tp = int((flagged & (y == 1)).sum())
    false_alarms = int((flagged & (y == 0)).sum())

    review = final_rank == _RANK["review"]
    rules_only = int((review & (model_rank == _RANK["approve"])).sum())
    from_model = int((review & (model_rank == _RANK["review"])).sum())
    if rules_only + from_model != int(review.sum()):
        raise RuntimeError("Review-source counts do not add up to the review bucket.")

    scenarios = _scenario_rows(val, flagged)
    payload = {
        "model_version": artifacts["model_version"],
        "chosen_on": "validation days 61-75",
        "system": "model + rules, most severe decision",
        "n_payments": n_payments,
        "n_fraud": n_fraud,
        "n_legit": n_legit,
        "thresholds_used": {
            "review_threshold": artifacts["review_threshold"],
            "block_threshold": artifacts["block_threshold"],
        },
        "decisions": decisions,
        "block_precision": (block_tp / block_n) if block_n else None,
        "block_recall": (block_tp / n_fraud) if n_fraud else None,
        "review_block_precision": (flagged_tp / flagged_n) if flagged_n else None,
        "review_block_recall": (flagged_tp / n_fraud) if n_fraud else None,
        "legit_wrongly_flagged": false_alarms,
        "legit_wrongly_flagged_rate": (false_alarms / n_legit) if n_legit else None,
        "per_scenario_recall": scenarios,
        "review_sources": {
            "review_payments": int(review.sum()),
            "rules_only": rules_only,
            "model": from_model,
        },
    }
    config.COMBINED_VAL_METRICS_JSON.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def _print_report(payload: dict[str, Any]) -> None:
    print()
    print("=" * 78)
    print("COMBINED model + rules on VALIDATION only (days 61–75)")
    print("=" * 78)
    print(
        f"Payments: {payload['n_payments']:,}    "
        f"fraud: {payload['n_fraud']:,}    legit: {payload['n_legit']:,}"
    )
    print()
    print(f"{'decision':<12}{'payments':>12}{'fraud':>12}{'legit':>12}")
    print("-" * 48)
    for name in _DECISIONS:
        row = payload["decisions"][name]
        print(f"{name:<12}{row['payments']:>12,}{row['fraud']:>12,}{row['legit']:>12,}")
    print()
    print(
        f"Block precision {payload['block_precision']:.2%}    "
        f"block recall {payload['block_recall']:.2%}"
    )
    print(
        f"Review+block precision {payload['review_block_precision']:.2%}    "
        f"review+block recall {payload['review_block_recall']:.2%}"
    )
    legit = payload["n_legit"]
    alarms = payload["legit_wrongly_flagged"]
    print(
        f"Legit wrongly flagged (review+block): {alarms:,} "
        f"({payload['legit_wrongly_flagged_rate']:.2%} of {legit:,} legit)"
    )
    print()
    print("Recall per fraud scenario at review+block (caught/fraud):")
    for row in payload["per_scenario_recall"]:
        recall = "n/a" if row["recall"] is None else f"{row['recall']:.2%}"
        print(f"  {row['scenario']:<22} {row['label']:>8}   {recall}")
    sources = payload["review_sources"]
    print()
    print(
        f"Review cases: {sources['review_payments']:,}    "
        f"rules only: {sources['rules_only']:,}    "
        f"from the model: {sources['model']:,}"
    )
    print()
    print(f"Saved: {config.COMBINED_VAL_METRICS_JSON}")


def _example_payment(val: pd.DataFrame, raw_history: pd.DataFrame) -> dict[str, Any]:
    """Score one validation fraud payment online, for the printed example."""
    fraud = val.loc[val["is_fraud"] == 1]
    row = (fraud if len(fraud) else val).iloc[0]
    payment = row.to_dict()
    history = raw_history.loc[raw_history["timestamp"] < payment["timestamp"]]
    return score_payment(payment, history)


def main() -> None:
    config.ensure_dirs()
    payload = evaluate_combined_validation()
    _print_report(payload)

    raw = pd.read_csv(config.RAW_TRANSACTIONS_CSV, parse_dates=["timestamp"])
    raw["day"] = _day_index(raw["timestamp"])
    raw = raw.loc[raw["day"] < config.TEST_DAYS[0]]
    val = _load_validation()
    example = _example_payment(val, raw)
    print()
    print("Example score_payment output:")
    print(json.dumps(example, indent=2))


if __name__ == "__main__":
    main()
