"""Final test-set report for the saved v1 model. Nothing is refit.

Scores days 76–90 with the saved model, preprocess.json and thresholds.json,
then applies the saved rule severities. The model and the rules are not
modified.

Run (local CPU, project venv):
    python -m src.evaluate
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config
from src.features import FEATURE_COLUMNS
from src.model_io import load_model, prepare_features
from src.rules import apply_rules_vectorized, load_rule_severities
from src.train_baseline import SCENARIOS

_DECISIONS = ("approve", "review", "block")
_RANK = {"approve": 0, "review": 1, "block": 2}
_OUT = config.MODELS_DIR / "test_metrics_v1.json"


def _day_index(timestamps: pd.Series) -> pd.Series:
    start = pd.Timestamp(config.START_DATE)
    return ((timestamps - start).dt.days + 1).astype(int)


def _model_decision(score: float, review: float, block: float) -> str:
    if score >= block:
        return "block"
    if score >= review:
        return "review"
    return "approve"


def _bucket(y: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    fraud = y == 1
    return {
        "payments": int(mask.sum()),
        "fraud": int((mask & fraud).sum()),
        "legit": int((mask & ~fraud).sum()),
    }


def _scenario_rows(frame: pd.DataFrame, flagged: np.ndarray) -> list[dict[str, Any]]:
    scenario = frame["fraud_scenario"].fillna("").str.replace("__label_noise", "", regex=False)
    is_fraud = frame["is_fraud"].to_numpy() == 1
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


def _rule_ranks(frame: pd.DataFrame) -> np.ndarray:
    fired = apply_rules_vectorized(frame, frame)
    severities = load_rule_severities()
    rank = np.zeros(len(frame), dtype=np.int8)
    for name, severity in severities.items():
        mask = fired[f"{name}_fired"].to_numpy()
        level = np.int8(_RANK[severity])
        rank = np.maximum(rank, np.where(mask, level, 0).astype(np.int8))
    return rank


def _load_saved_cutoffs(model_version: str) -> tuple[float, float]:
    thresholds = json.loads(config.THRESHOLDS_JSON.read_text(encoding="utf-8"))
    if thresholds.get("model_version") != model_version:
        raise RuntimeError(
            f"thresholds.json model_version {thresholds.get('model_version')!r} "
            f"does not match {model_version!r}."
        )
    review = float(thresholds["review_threshold"])
    block = float(thresholds["block_threshold"])
    if not review < block:
        raise RuntimeError(f"review threshold {review} is not below block threshold {block}.")
    return review, block


def _load_test() -> tuple[dict[str, int], pd.DataFrame]:
    """Full-file dataset size, then the test slice with batch features."""
    raw = pd.read_csv(config.RAW_TRANSACTIONS_CSV, parse_dates=["timestamp"])
    raw["day"] = _day_index(raw["timestamp"])
    dataset = {
        "rows": int(len(raw)),
        "payers": int(raw["payer_id"].nunique()),
        "merchants": int(raw["merchant_id"].nunique()),
        "fraud_count": int((raw["is_fraud"] == 1).sum()),
    }
    lo, hi = config.TEST_DAYS
    test = raw.loc[(raw["day"] >= lo) & (raw["day"] <= hi)].copy()
    if test.empty:
        raise RuntimeError("Test slice is empty.")
    if int(test["day"].min()) < lo or int(test["day"].max()) > hi:
        raise RuntimeError(f"Test frame is not restricted to days {lo}–{hi}.")

    features = pd.read_pickle(config.PROCESSED_DIR / "features.pkl")
    keep = features.loc[
        features["transaction_id"].isin(set(test["transaction_id"])),
        ["transaction_id", *FEATURE_COLUMNS],
    ]
    merged = test.merge(keep, on="transaction_id", how="left", validate="one_to_one")
    if len(merged) != len(test):
        raise RuntimeError("Feature merge changed the test row count.")
    if merged["payer_cnt_10min"].isna().any():
        raise RuntimeError("Some test rows did not match features.pkl.")
    return dataset, merged


def _operating_point(
    frame: pd.DataFrame,
    y: np.ndarray,
    rank: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    n_fraud = int(y.sum())
    n_legit = len(y) - n_fraud
    decisions = {name: _bucket(y, rank == _RANK[name]) for name in _DECISIONS}
    if sum(row["payments"] for row in decisions.values()) != len(y):
        raise RuntimeError("approve / review / block do not partition the test set.")

    block = rank == _RANK["block"]
    flagged = rank >= _RANK["review"]
    block_n = int(block.sum())
    block_tp = int((block & (y == 1)).sum())
    flagged_n = int(flagged.sum())
    flagged_tp = int((flagged & (y == 1)).sum())
    false_alarms = int((flagged & (y == 0)).sum())
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "decisions": decisions,
        "block_precision": (block_tp / block_n) if block_n else None,
        "block_recall": (block_tp / n_fraud) if n_fraud else None,
        "review_block_precision": (flagged_tp / flagged_n) if flagged_n else None,
        "review_block_recall": (flagged_tp / n_fraud) if n_fraud else None,
        "legit_wrongly_flagged": false_alarms,
        "legit_wrongly_flagged_rate": (false_alarms / n_legit) if n_legit else None,
        "per_scenario_recall": _scenario_rows(frame, flagged),
    }


def evaluate_test() -> dict[str, Any]:
    """Score days 76–90. Thresholds and rules stay as saved."""
    model, preprocess = load_model()
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    if preprocess["model_version"] != version:
        raise RuntimeError(
            f"preprocess.json model_version {preprocess['model_version']!r} "
            f"does not match {version!r}."
        )
    review, block = _load_saved_cutoffs(version)
    dataset, test = _load_test()

    y = test["is_fraud"].to_numpy(dtype=int)
    scores = model.predict_proba(prepare_features(test, preprocess))[:, 1]
    model_rank = np.array(
        [_RANK[_model_decision(float(score), review, block)] for score in scores],
        dtype=np.int8,
    )
    final_rank = np.maximum(model_rank, _rule_ranks(test))

    payload = {
        "model_version": version,
        "evaluated_on": "test days 76-90",
        "dataset": dataset,
        "test_period": {
            "rows": int(len(test)),
            "payers": int(test["payer_id"].nunique()),
            "merchants": int(test["merchant_id"].nunique()),
            "fraud_count": int(y.sum()),
            "legit_count": int((y == 0).sum()),
        },
        "thresholds_used": {
            "review_threshold": review,
            "block_threshold": block,
        },
        "model_alone": _operating_point(test, y, model_rank, scores),
        "model_plus_rules": _operating_point(test, y, final_rank, scores),
    }
    _OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _print_block(title: str, block: dict[str, Any], n_legit: int) -> None:
    print()
    print(title)
    print("-" * len(title))
    print(f"PR-AUC {block['pr_auc']:.4f}")
    print(f"{'decision':<12}{'payments':>12}{'fraud':>12}{'legit':>12}")
    print("-" * 48)
    for name in _DECISIONS:
        row = block["decisions"][name]
        print(f"{name:<12}{row['payments']:>12,}{row['fraud']:>12,}{row['legit']:>12,}")
    print(
        f"Block precision {block['block_precision']:.2%}    "
        f"block recall {block['block_recall']:.2%}"
    )
    print(
        f"Review+block precision {block['review_block_precision']:.2%}    "
        f"review+block recall {block['review_block_recall']:.2%}"
    )
    alarms = block["legit_wrongly_flagged"]
    print(
        f"Legit wrongly flagged (review+block): {alarms:,} "
        f"({block['legit_wrongly_flagged_rate']:.2%} of {n_legit:,} legit)"
    )
    print("Recall per fraud scenario at review+block (caught/fraud):")
    for row in block["per_scenario_recall"]:
        recall = "n/a" if row["recall"] is None else f"{row['recall']:.2%}"
        print(f"  {row['scenario']:<22} {row['label']:>8}   {recall}")


def main() -> None:
    payload = evaluate_test()
    test = payload["test_period"]
    data = payload["dataset"]
    print()
    print("=" * 78)
    print(f"TEST days 76–90    model {payload['model_version']}")
    print("=" * 78)
    print(
        f"Dataset: {data['rows']:,} rows, {data['payers']:,} payers, "
        f"{data['merchants']:,} merchants, {data['fraud_count']:,} fraud"
    )
    print(
        f"Test period: {test['rows']:,} rows, {test['payers']:,} payers, "
        f"{test['merchants']:,} merchants, {test['fraud_count']:,} fraud, "
        f"{test['legit_count']:,} legit"
    )
    _print_block("(a) model alone", payload["model_alone"], test["legit_count"])
    _print_block("(b) model + rules", payload["model_plus_rules"], test["legit_count"])
    print()
    print(f"Saved: {_OUT}")


if __name__ == "__main__":
    main()
