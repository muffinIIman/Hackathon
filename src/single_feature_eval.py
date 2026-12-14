"""Per-feature precision/recall sanity check.

For each feature, build a univariate classifier by thresholding the feature
value (trying both directions "higher = fraud" and "lower = fraud") and report
its best F1 on the training period, plus the (precision, recall) at that
threshold.

Flag any feature that can reach precision >= 0.95 AND recall >= 0.50 at the
SAME threshold: that single feature alone would be a near-perfect detector,
which means the data is too easy and the real model wouldn't be learning
anything interesting.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


TOO_EASY_PRECISION = 0.95
TOO_EASY_RECALL = 0.50


def _best_direction(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Try both 'higher means fraud' and 'lower means fraud'; pick the better F1."""
    best: dict[str, Any] | None = None
    for direction, sign in (("higher_is_fraud", 1.0), ("lower_is_fraud", -1.0)):
        try:
            precision, recall, _ = precision_recall_curve(y, sign * scores)
        except ValueError:
            continue
        # precision_recall_curve: precision/recall have len = n_thresholds + 1;
        # the last entry corresponds to recall=0 / precision=1, which is trivial.
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
        best_i = int(np.nanargmax(f1))
        too_easy_point = bool(np.any((precision >= TOO_EASY_PRECISION) & (recall >= TOO_EASY_RECALL)))
        summary = {
            "direction": direction,
            "best_f1": float(f1[best_i]),
            "best_precision": float(precision[best_i]),
            "best_recall": float(recall[best_i]),
            "has_95p_50r_point": too_easy_point,
        }
        if best is None or summary["best_f1"] > best["best_f1"]:
            best = summary
    return best or {
        "direction": "none",
        "best_f1": 0.0,
        "best_precision": 0.0,
        "best_recall": 0.0,
        "has_95p_50r_point": False,
    }


def evaluate_single_features(
    train_features: pd.DataFrame, feature_cols: list[str]
) -> dict[str, dict[str, Any]]:
    """Returns {feature: {direction, best_f1, best_precision, best_recall, has_95p_50r_point, too_easy}}."""
    y = train_features["is_fraud"].to_numpy().astype(int)
    if y.sum() == 0:
        raise RuntimeError("no fraud rows in training period — cannot evaluate")

    out: dict[str, dict[str, Any]] = {}
    for col in feature_cols:
        scores = train_features[col].to_numpy().astype(float)
        mask = ~np.isnan(scores)
        if mask.sum() == 0 or int(y[mask].sum()) == 0:
            out[col] = {
                "direction": "none",
                "best_f1": 0.0,
                "best_precision": 0.0,
                "best_recall": 0.0,
                "has_95p_50r_point": False,
                "too_easy": False,
                "n_valid": int(mask.sum()),
            }
            continue
        summary = _best_direction(y[mask], scores[mask])
        summary["n_valid"] = int(mask.sum())
        summary["too_easy"] = bool(summary["has_95p_50r_point"])
        out[col] = summary
    return out


def print_single_feature_table(results: dict[str, dict[str, Any]]) -> None:
    print()
    print("=" * 110)
    print(
        "SINGLE-FEATURE PR ANALYSIS on TRAIN (per-feature best F1 threshold; "
        f"flag if >={int(TOO_EASY_PRECISION*100)}% precision AND "
        f">={int(TOO_EASY_RECALL*100)}% recall are achievable at the same threshold)"
    )
    print("=" * 110)
    header = (
        f"{'feature':<34s} {'direction':<18s} {'best_f1':>8s} "
        f"{'best_P':>8s} {'best_R':>8s} {'too_easy?':<10s}"
    )
    print(header)
    print("-" * 110)
    flagged: list[str] = []
    for col, r in results.items():
        flag = "YES  <--" if r["too_easy"] else "no"
        print(
            f"{col:<34s} {r['direction']:<18s} "
            f"{r['best_f1']:>8.4f} {r['best_precision']:>8.4f} {r['best_recall']:>8.4f} "
            f"{flag:<10s}"
        )
        if r["too_easy"]:
            flagged.append(col)
    print("=" * 110)
    if flagged:
        print(
            f"\n[!] {len(flagged)} feature(s) flagged as TOO EASY on train: "
            f"{', '.join(flagged)}"
        )
        print(
            "    This means at least one threshold gives >=95% precision AND >=50% recall alone."
        )
        print("    Review the generator before trusting the model's apparent performance.")
    else:
        print("\n[ok] No single feature reaches the 95% precision / 50% recall bar on its own.")
