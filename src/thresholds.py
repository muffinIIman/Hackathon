"""Choose the approve / review / block cutoffs on the validation period.

Scores come from the saved XGBoost model via ``load_model`` and
``prepare_features``. Days 76–90 are not scored.

Block is the lowest score at which precision on validation is still at least
97%. Review is the highest score at which review+block recall is at least 95%
(fewest payments flagged). If that review band is more than 2% of validation
payments, the 2% cap wins and the recall actually reached is reported.

Run (local CPU, project venv):
    python -m src.thresholds
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config
from src.model_io import load_model, prepare_features
from src.train_baseline import SCENARIOS, _load_train_val

BLOCK_PRECISION_MIN = 0.97
REVIEW_RECALL_MIN = 0.95
TRADEOFF_RECALLS = (0.85, 0.90, 0.95, 0.98)


def _validation_only() -> pd.DataFrame:
    """Days 61–75. ``_load_train_val`` already drops the test period."""
    _train, val = _load_train_val()
    lo, hi = config.VAL_DAYS
    if int(val["day"].min()) < lo or int(val["day"].max()) > hi:
        raise RuntimeError(f"Validation frame is not restricted to days {lo}–{hi}.")
    if int(val["day"].max()) >= config.TEST_DAYS[0]:
        raise RuntimeError("Validation frame contains test-period rows.")
    return val


def _curve(scores: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """One row per distinct score. ``flagged`` is the count with score >= threshold."""
    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    fraud = (y[order] == 1).astype(np.int64)
    suffix_tp = np.cumsum(fraud[::-1])[::-1]
    suffix_n = np.arange(len(ordered_scores), 0, -1)
    thresholds, first = np.unique(ordered_scores, return_index=True)
    tp = suffix_tp[first]
    flagged = suffix_n[first]
    precision = np.divide(tp, flagged, out=np.zeros(len(thresholds)), where=flagged > 0)
    n_fraud = int(fraud.sum())
    recall = tp / n_fraud if n_fraud else np.zeros(len(thresholds))
    return {
        "threshold": thresholds,
        "tp": tp,
        "flagged": flagged,
        "precision": precision,
        "recall": recall,
    }


def _choose_block(curve: dict[str, np.ndarray]) -> float:
    ok = (curve["flagged"] > 0) & (curve["precision"] >= BLOCK_PRECISION_MIN)
    if not bool(ok.any()):
        best = float(curve["precision"].max()) if len(curve["precision"]) else 0.0
        raise RuntimeError(
            f"No validation threshold reaches precision {BLOCK_PRECISION_MIN:.0%}. "
            f"Best precision on the curve is {best:.2%}."
        )
    return float(curve["threshold"][ok].min())


def _recall_at(curve: dict[str, np.ndarray], threshold: float, block_threshold: float) -> float:
    """Recall of score >= threshold. A cutoff in a score gap matches the block recall."""
    thresholds = curve["threshold"]
    match = thresholds == threshold
    if bool(match.any()):
        return float(curve["recall"][match][0])
    return float(curve["recall"][thresholds == block_threshold][0])


def _band_count(curve: dict[str, np.ndarray], review_threshold: float, block_threshold: float) -> int:
    """Payments with review_threshold <= score < block_threshold."""
    thresholds = curve["threshold"]
    n_block = int(curve["flagged"][thresholds == block_threshold][0])
    match = thresholds == review_threshold
    if bool(match.any()):
        n_flagged = int(curve["flagged"][match][0])
    else:
        # Cutoff sits in a gap: the next observed score at or above it is the block.
        idx = int(np.searchsorted(thresholds, review_threshold, side="left"))
        n_flagged = int(curve["flagged"][idx]) if idx < len(thresholds) else 0
    return n_flagged - n_block


def _cap_review_threshold(
    curve: dict[str, np.ndarray],
    block_threshold: float,
    n_payments: int,
) -> float:
    """Lowest cutoff whose review band is still within the 2% cap.

    Spending the cap maximises recall once the 95% point does not fit.
    If even the tightest observed band is over the cap, sit in the gap under
    the block threshold so the review band stays empty.
    """
    thresholds = curve["threshold"]
    below = thresholds < block_threshold
    n_block = int(curve["flagged"][thresholds == block_threshold][0])
    review_count = curve["flagged"][below] - n_block
    cap = config.MAX_REVIEW_RATE_ON_VAL * n_payments
    fits = review_count <= cap
    if bool(fits.any()):
        return float(thresholds[below][fits].min())
    highest_below = float(thresholds[below].max())
    return float(np.nextafter(highest_below, block_threshold))


def _choose_review(curve: dict[str, np.ndarray], block_threshold: float, n_payments: int) -> tuple[float, bool]:
    """Tightest review cutoff that reaches the recall target, else the 2% cap.

    Returns the threshold and whether review+block recall still reaches the target.
    """
    thresholds = curve["threshold"]
    below = thresholds < block_threshold
    if not bool(below.any()):
        raise RuntimeError(
            "Every scored payment is at or above the block threshold, so there is "
            "no score left for a review band."
        )
    block_recall = float(curve["recall"][thresholds == block_threshold][0])
    cap = config.MAX_REVIEW_RATE_ON_VAL * n_payments
    if block_recall >= REVIEW_RECALL_MIN:
        # Block already catches the target. The fewest extra payments is an empty
        # review band, just under the block cutoff.
        review_threshold = float(np.nextafter(float(thresholds[below].max()), block_threshold))
    else:
        hits = below & (curve["recall"] >= REVIEW_RECALL_MIN)
        if bool(hits.any()):
            candidate = float(thresholds[hits].max())
            if _band_count(curve, candidate, block_threshold) <= cap:
                review_threshold = candidate
            else:
                review_threshold = _cap_review_threshold(curve, block_threshold, n_payments)
        else:
            review_threshold = _cap_review_threshold(curve, block_threshold, n_payments)
    if not review_threshold < block_threshold:
        raise RuntimeError(
            f"Review threshold {review_threshold} is not below block threshold {block_threshold}."
        )
    achieved = _recall_at(curve, review_threshold, block_threshold)
    return review_threshold, achieved >= REVIEW_RECALL_MIN


def _bucket_counts(scores: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    fraud = y == 1
    legit = ~fraud
    return {
        "payments": int(mask.sum()),
        "fraud": int((mask & fraud).sum()),
        "legit": int((mask & legit).sum()),
    }


def _scenario_recall(val: pd.DataFrame, flagged: np.ndarray) -> list[dict]:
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


def _tradeoff_row(curve: dict[str, np.ndarray], scores: np.ndarray, y: np.ndarray, target: float) -> dict:
    ok = curve["recall"] >= target
    n_legit = int((y == 0).sum())
    n_fraud = int((y == 1).sum())
    if not bool(ok.any()):
        return {"target_recall": target, "reached": False}
    # Highest threshold that still delivers the recall: fewest flags for that recall.
    idx = int(np.flatnonzero(ok)[np.argmax(curve["threshold"][ok])])
    threshold = float(curve["threshold"][idx])
    flagged = scores >= threshold
    false_alarms = int((flagged & (y == 0)).sum())
    caught = int((flagged & (y == 1)).sum())
    return {
        "target_recall": target,
        "reached": True,
        "threshold": threshold,
        "achieved_recall": caught / n_fraud,
        "flagged": int(flagged.sum()),
        "flagged_rate": float(flagged.mean()),
        "false_alarms": false_alarms,
        "false_alarm_rate_of_legit": false_alarms / n_legit if n_legit else None,
        "missed_fraud": n_fraud - caught,
    }


def main() -> None:
    config.ensure_dirs()
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    model, preprocess = load_model()
    if preprocess["model_version"] != version:
        raise RuntimeError(
            f"preprocess.json model_version {preprocess['model_version']!r} "
            f"does not match {config.MODEL_VERSION_TXT.name} ({version!r})."
        )

    val = _validation_only()
    scores = model.predict_proba(prepare_features(val, preprocess))[:, 1]
    y = val["is_fraud"].to_numpy(dtype=int)
    n_payments = len(val)
    n_fraud = int(y.sum())
    n_legit = n_payments - n_fraud

    curve = _curve(scores, y)
    block_threshold = _choose_block(curve)
    review_threshold, recall_target_met = _choose_review(curve, block_threshold, n_payments)

    block = scores >= block_threshold
    review = (scores >= review_threshold) & ~block
    approve = ~block & ~review
    if int(approve.sum() + review.sum() + block.sum()) != n_payments:
        raise RuntimeError("approve / review / block do not partition the validation set.")

    flagged = scores >= review_threshold
    block_fraud = int((block & (y == 1)).sum())
    block_n = int(block.sum())
    block_precision = block_fraud / block_n if block_n else 0.0
    block_recall = block_fraud / n_fraud if n_fraud else 0.0
    flagged_fraud = int((flagged & (y == 1)).sum())
    flagged_n = int(flagged.sum())
    combined_precision = flagged_fraud / flagged_n if flagged_n else 0.0
    combined_recall = flagged_fraud / n_fraud if n_fraud else 0.0
    false_alarms = int((flagged & (y == 0)).sum())
    review_n = int(review.sum())
    review_rate = review_n / n_payments

    if block_precision + 1e-12 < BLOCK_PRECISION_MIN:
        raise RuntimeError(
            f"Block precision {block_precision:.4%} is below {BLOCK_PRECISION_MIN:.0%}."
        )
    if review_rate > config.MAX_REVIEW_RATE_ON_VAL + 1e-12:
        raise RuntimeError(
            f"Review rate {review_rate:.4%} exceeds the {config.MAX_REVIEW_RATE_ON_VAL:.0%} cap."
        )

    decisions = {
        "approve": _bucket_counts(scores, y, approve),
        "review": _bucket_counts(scores, y, review),
        "block": _bucket_counts(scores, y, block),
    }
    scenarios = _scenario_recall(val, flagged)
    tradeoff = [_tradeoff_row(curve, scores, y, target) for target in TRADEOFF_RECALLS]

    criteria = {
        "block_precision_min": BLOCK_PRECISION_MIN,
        "block_rule": (
            "lowest score threshold whose validation precision "
            f"(score >= threshold) is at least {BLOCK_PRECISION_MIN:.0%}"
        ),
        "block_precision_achieved": block_precision,
        "block_recall_achieved": block_recall,
        "review_recall_min": REVIEW_RECALL_MIN,
        "max_review_rate": config.MAX_REVIEW_RATE_ON_VAL,
        "review_rule": (
            "highest score threshold at which review+block recall is at least "
            f"{REVIEW_RECALL_MIN:.0%} (fewest payments flagged); if that review "
            f"band exceeds {config.MAX_REVIEW_RATE_ON_VAL:.0%} of validation "
            "payments, keep the 2% cap and report the recall reached"
        ),
        "review_recall_target_met": recall_target_met,
        "review_recall_achieved": combined_recall,
        "review_count": review_n,
        "review_rate": review_rate,
        "combined_precision": combined_precision,
        "legit_wrongly_flagged": false_alarms,
        "legit_wrongly_flagged_rate": false_alarms / n_legit if n_legit else None,
    }
    payload = {
        "block_threshold": block_threshold,
        "review_threshold": review_threshold,
        "model_version": version,
        "chosen_on": "validation days 61-75",
        "criteria": criteria,
    }
    config.THRESHOLDS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print()
    print("=" * 78)
    print("THRESHOLDS on VALIDATION only (days 61–75)")
    print("=" * 78)
    print(f"Payments: {n_payments:,}    fraud: {n_fraud:,}    legit: {n_legit:,}")
    print(f"block  >= {block_threshold:.6f}    precision {block_precision:.2%}    recall {block_recall:.2%}")
    print(
        f"review >= {review_threshold:.6f} and < block    "
        f"{review_n:,} payments ({review_rate:.2%} of validation, cap {config.MAX_REVIEW_RATE_ON_VAL:.0%})"
    )
    if recall_target_met:
        print(f"Review+block recall {combined_recall:.2%} meets the {REVIEW_RECALL_MIN:.0%} target.")
    else:
        print(
            f"Review+block recall {combined_recall:.2%} is below the {REVIEW_RECALL_MIN:.0%} target. "
            "The 2% review cap was kept."
        )
    print()
    print(f"{'decision':<12}{'payments':>12}{'fraud':>12}{'legit':>12}")
    print("-" * 48)
    for name in ("approve", "review", "block"):
        row = decisions[name]
        print(f"{name:<12}{row['payments']:>12,}{row['fraud']:>12,}{row['legit']:>12,}")
    print()
    print(f"Block precision {block_precision:.2%}    block recall {block_recall:.2%}")
    print(
        f"Review+block precision {combined_precision:.2%}    "
        f"review+block recall {combined_recall:.2%}"
    )
    print(
        f"Legit wrongly flagged (review+block): {false_alarms:,} "
        f"({false_alarms / n_legit:.2%} of {n_legit:,} legit)"
    )
    print()
    print("Recall per fraud scenario at review+block (caught/fraud):")
    for row in scenarios:
        recall_txt = "n/a" if row["recall"] is None else f"{row['recall']:.2%}"
        print(f"  {row['scenario']:<22} {row['label']:>8}   {recall_txt}")
    print()
    print("Trade-off: score >= threshold is not approved (review or block)")
    print(
        f"{'recall':>8}{'achieved':>12}{'threshold':>12}{'flagged':>10}"
        f"{'flagged %':>12}{'false alarms':>14}{'FA % legit':>12}{'missed':>8}"
    )
    print("-" * 88)
    for row in tradeoff:
        if not row["reached"]:
            print(f"{row['target_recall']:>7.0%}{'not reached':>12}")
            continue
        print(
            f"{row['target_recall']:>7.0%}"
            f"{row['achieved_recall']:>12.2%}"
            f"{row['threshold']:>12.6f}"
            f"{row['flagged']:>10,}"
            f"{row['flagged_rate']:>12.2%}"
            f"{row['false_alarms']:>14,}"
            f"{row['false_alarm_rate_of_legit']:>12.2%}"
            f"{row['missed_fraud']:>8,}"
        )
    print()
    print(f"Saved: {config.THRESHOLDS_JSON}")


if __name__ == "__main__":
    main()
