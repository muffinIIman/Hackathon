"""Logistic-regression baseline.

Trains on days 1–60 and scores validation (days 61–75) only. The test period
(days 76–90) is dropped before fit and before any metric. No threshold file
and no XGBoost model are produced here.

Run (local CPU, project venv):
    python -m src.train_baseline
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

SCENARIOS: tuple[str, ...] = (
    "burst",
    "account_takeover",
    "mule_merchant",
    "tampered_qr",
    "night_high_amount",
    "social_engineering",
)
RECALL_TARGETS: tuple[float, ...] = (0.50, 0.70, 0.80)
PRECISION_TARGET: float = 0.90
OVERALL_RECALL_FOR_SCENARIOS: float = 0.80


def _day_index(timestamps: pd.Series) -> pd.Series:
    start = pd.Timestamp(config.START_DATE)
    return ((timestamps - start).dt.days + 1).astype(int)


def _load_train_val() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load features plus merchant_category. Test days are discarded here."""
    features = pd.read_pickle(config.PROCESSED_DIR / "features.pkl")
    categories = pd.read_csv(
        config.RAW_TRANSACTIONS_CSV,
        usecols=["transaction_id", "merchant_category"],
    )
    df = features.merge(categories, on="transaction_id", how="left", validate="one_to_one")
    df["day"] = _day_index(df["timestamp"])

    test_lo, test_hi = config.TEST_DAYS
    test_mask = (df["day"] >= test_lo) & (df["day"] <= test_hi)
    n_test = int(test_mask.sum())
    df = df.loc[~test_mask].copy()

    train_lo, train_hi = config.TRAIN_DAYS
    val_lo, val_hi = config.VAL_DAYS
    train = df[(df["day"] >= train_lo) & (df["day"] <= train_hi)].copy()
    val = df[(df["day"] >= val_lo) & (df["day"] <= val_hi)].copy()
    covered = len(train) + len(val)
    if covered != len(df):
        raise RuntimeError(
            f"{len(df) - covered} rows are outside train and validation after "
            f"dropping test days {test_lo}-{test_hi}."
        )
    if train.empty or val.empty:
        raise RuntimeError("Train or validation split is empty.")
    if train["day"].max() > train_hi or val["day"].min() < val_lo:
        raise RuntimeError("Split boundaries were not applied.")
    if val["merchant_category"].isna().any() or train["merchant_category"].isna().any():
        raise RuntimeError("merchant_category is missing; the one-hot encoder needs it.")

    print(
        f"Excluded test days {test_lo}-{test_hi}: {n_test:,} rows "
        "(not fit, not scored)."
    )
    print(
        f"Train days {train_lo}-{train_hi}: {len(train):,} rows, "
        f"{int(train['is_fraud'].sum()):,} fraud."
    )
    print(
        f"Validation days {val_lo}-{val_hi}: {len(val):,} rows, "
        f"{int(val['is_fraud'].sum()):,} fraud."
    )
    return train, val


def _make_pipeline() -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    prep = ColumnTransformer(
        transformers=[
            ("num", numeric, list(config.FEATURE_COLUMNS)),
            ("cat", categorical, ["merchant_category"]),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", prep),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=config.SEED,
                ),
            ),
        ]
    )


def _curve_points(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and threshold for `score >= threshold`.

    sklearn appends a sentinel point (precision 1, recall 0) with no threshold.
    That point predicts nothing, so it is dropped.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(precision) != len(thresholds) + 1:
        raise RuntimeError("precision_recall_curve returned an unexpected shape.")
    return precision[:-1], recall[:-1], thresholds


def _point_at_min_recall(
    precision: np.ndarray,
    recall: np.ndarray,
    thresholds: np.ndarray,
    target_recall: float,
) -> dict | None:
    """Highest-precision point whose recall is still at least `target_recall`."""
    ok = np.flatnonzero(recall >= target_recall)
    if len(ok) == 0:
        return None
    best_precision = precision[ok].max()
    tied = ok[precision[ok] == best_precision]
    # Among equal precision, stay closest to the requested recall.
    i = int(tied[np.argmin(np.abs(recall[tied] - target_recall))])
    return {
        "precision": float(precision[i]),
        "achieved_recall": float(recall[i]),
        "threshold": float(thresholds[i]),
    }


def _point_at_min_precision(
    precision: np.ndarray,
    recall: np.ndarray,
    thresholds: np.ndarray,
    target_precision: float,
) -> dict | None:
    """Highest-recall point whose precision is still at least `target_precision`."""
    ok = np.flatnonzero(precision >= target_precision)
    if len(ok) == 0:
        return None
    best_recall = recall[ok].max()
    tied = ok[recall[ok] == best_recall]
    i = int(tied[np.argmin(np.abs(precision[tied] - target_precision))])
    return {
        "recall": float(recall[i]),
        "achieved_precision": float(precision[i]),
        "threshold": float(thresholds[i]),
    }


def _scenario_recall(
    val: pd.DataFrame, scores: np.ndarray, threshold: float
) -> dict[str, dict]:
    flagged = scores >= threshold
    scenario = (
        val["fraud_scenario"].fillna("").str.replace("__label_noise", "", regex=False)
    )
    is_fraud = val["is_fraud"].to_numpy() == 1
    out: dict[str, dict] = {}
    for name in SCENARIOS:
        mask = is_fraud & (scenario.to_numpy() == name)
        total = int(mask.sum())
        caught = int((mask & flagged).sum())
        out[name] = {
            "caught": caught,
            "fraud": total,
            "recall": (caught / total) if total else None,
            "label": f"{caught}/{total}",
        }
    return out


def _confirm_threshold(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, expected_recall: float
) -> float:
    """Recompute recall from the threshold so the curve index cannot be off."""
    recall = float((scores[y_true == 1] >= threshold).mean())
    if abs(recall - expected_recall) > 1e-6:
        raise RuntimeError(
            f"Threshold {threshold} gives recall {recall}, "
            f"curve said {expected_recall}."
        )
    return recall


def main() -> None:
    config.ensure_dirs()
    train, val = _load_train_val()
    feature_cols = list(config.FEATURE_COLUMNS)
    model_cols = feature_cols + ["merchant_category"]

    x_train = train[model_cols].copy()
    x_val = val[model_cols].copy()
    x_train[feature_cols] = x_train[feature_cols].replace([np.inf, -np.inf], np.nan)
    x_val[feature_cols] = x_val[feature_cols].replace([np.inf, -np.inf], np.nan)
    y_train = train["is_fraud"].to_numpy(dtype=int)
    y_val = val["is_fraud"].to_numpy(dtype=int)

    pipe = _make_pipeline()
    pipe.fit(x_train, y_train)
    n_iter = int(np.max(pipe.named_steps["clf"].n_iter_))
    print(f"LogisticRegression iterations: {n_iter} (max_iter=1000).")

    scores = pipe.predict_proba(x_val)[:, 1]
    pr_auc = float(average_precision_score(y_val, scores))
    precision, recall, thresholds = _curve_points(y_val, scores)

    precision_at_recall = {}
    for target in RECALL_TARGETS:
        point = _point_at_min_recall(precision, recall, thresholds, target)
        if point is not None:
            _confirm_threshold(y_val, scores, point["threshold"], point["achieved_recall"])
        precision_at_recall[f"{target:.2f}"] = point

    recall_at_precision = _point_at_min_precision(
        precision, recall, thresholds, PRECISION_TARGET
    )
    if recall_at_precision is not None:
        _confirm_threshold(
            y_val, scores, recall_at_precision["threshold"], recall_at_precision["recall"]
        )

    scenario_point = precision_at_recall[f"{OVERALL_RECALL_FOR_SCENARIOS:.2f}"]
    if scenario_point is None:
        raise RuntimeError("Validation recall never reaches 80%; no scenario threshold.")
    per_scenario = _scenario_recall(val, scores, scenario_point["threshold"])

    metrics = {
        "model": "LogisticRegression",
        "params": {
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": config.SEED,
        },
        "features": feature_cols,
        "categorical_one_hot": ["merchant_category"],
        "preprocessing": ["median_imputation", "standard_scaler", "one_hot"],
        "split": {
            "train_days": list(config.TRAIN_DAYS),
            "validation_days": list(config.VAL_DAYS),
            "test_set_used": False,
        },
        "n_train": int(len(train)),
        "n_train_fraud": int(y_train.sum()),
        "n_val": int(len(val)),
        "n_val_fraud": int(y_val.sum()),
        "iterations": n_iter,
        "pr_auc": pr_auc,
        "precision_at_recall": precision_at_recall,
        "recall_at_precision_0.90": recall_at_precision,
        "per_scenario_at_overall_recall_0.80": {
            "threshold": scenario_point["threshold"],
            "precision": scenario_point["precision"],
            "achieved_recall": scenario_point["achieved_recall"],
            "scenarios": per_scenario,
        },
    }
    config.BASELINE_METRICS_JSON.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    print()
    print("=" * 78)
    print("BASELINE LogisticRegression — VALIDATION only (days 61–75)")
    print("=" * 78)
    print(f"PR-AUC (average precision): {pr_auc:.4f}")
    print()
    print("Precision at a target recall:")
    for target in RECALL_TARGETS:
        point = precision_at_recall[f"{target:.2f}"]
        if point is None:
            print(f"  recall {target:.0%}: not reached")
            continue
        print(
            f"  recall {target:.0%}: precision {point['precision']:.2%} "
            f"(achieved recall {point['achieved_recall']:.2%}, "
            f"threshold {point['threshold']:.4f})"
        )
    print()
    if recall_at_precision is None:
        print("Recall at precision 90%: not reached")
    else:
        print(
            f"Recall at precision 90%: {recall_at_precision['recall']:.2%} "
            f"(achieved precision {recall_at_precision['achieved_precision']:.2%}, "
            f"threshold {recall_at_precision['threshold']:.4f})"
        )
    print()
    print(
        "Recall per fraud scenario at the threshold for 80% overall recall "
        f"({scenario_point['threshold']:.4f}, "
        f"overall {scenario_point['achieved_recall']:.2%}):"
    )
    for name in SCENARIOS:
        row = per_scenario[name]
        recall_txt = "n/a" if row["recall"] is None else f"{row['recall']:.2%}"
        print(f"  {name:<22} {row['label']:>8}   {recall_txt}")
    print()
    print(f"Saved: {config.BASELINE_METRICS_JSON}")


if __name__ == "__main__":
    main()
