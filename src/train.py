"""XGBoost fraud model.

Trains on days 1–60 with early stopping on days 61–75. The test period
(days 76–90) is dropped before either fit. Two variants are compared on
validation PR-AUC: native NaN handling, and median imputation plus missingness
flags. The better one is saved.

No thresholds, no rule combination, no app.

Run (local CPU, project venv):
    python -m src.train
"""
from __future__ import annotations

import json
import time
from datetime import date

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config
from src.train_baseline import (
    OVERALL_RECALL_FOR_SCENARIOS,
    PRECISION_TARGET,
    RECALL_TARGETS,
    SCENARIOS,
    _confirm_threshold,
    _curve_points,
    _load_train_val,
    _point_at_min_precision,
    _point_at_min_recall,
    _scenario_recall,
)


def _scale_pos_weight(y: np.ndarray) -> float:
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0:
        raise RuntimeError("Training set has no fraud rows; scale_pos_weight is undefined.")
    return neg / pos


def _as_train_categorical(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """merchant_category as a pandas category, levels taken from train only."""
    levels = sorted(train["merchant_category"].astype(str).unique())
    train["merchant_category"] = pd.Categorical(
        train["merchant_category"].astype(str), categories=levels
    )
    val["merchant_category"] = pd.Categorical(
        val["merchant_category"].astype(str), categories=levels
    )
    if val["merchant_category"].isna().any():
        raise RuntimeError(
            "Validation has a merchant_category that does not appear in training."
        )


def _prepare_frames(
    train: pd.DataFrame, val: pd.DataFrame, *, impute: bool
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Return model frames, the column order, and the missing-flag names.

    Imputation is a train-fitted sklearn Pipeline. Flags are computed from the
    pre-imputation NaNs, and only for columns that are missing somewhere in train.
    """
    numeric = list(config.FEATURE_COLUMNS)
    train = train.copy()
    val = val.copy()
    flag_names: list[str] = []
    if impute:
        flag_names = [c for c in numeric if bool(train[c].isna().any())]
        for col in flag_names:
            name = f"{col}_is_missing"
            train[name] = train[col].isna().astype(np.int8)
            val[name] = val[col].isna().astype(np.int8)
        imputer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
        train[numeric] = imputer.fit_transform(train[numeric])
        val[numeric] = imputer.transform(val[numeric])
    _as_train_categorical(train, val)
    columns = numeric + [f"{c}_is_missing" for c in flag_names] + ["merchant_category"]
    return train, val, columns, [f"{c}_is_missing" for c in flag_names]


def _make_model(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        tree_method="hist",
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=6,
        random_state=config.SEED,
        enable_categorical=True,
        device="cpu",
        verbosity=0,
    )


def _fit_variant(
    name: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    scale_pos_weight: float,
    *,
    impute: bool,
) -> dict:
    x_train, x_val, columns, flag_cols = _prepare_frames(train, val, impute=impute)
    model = _make_model(scale_pos_weight)
    t0 = time.perf_counter()
    model.fit(
        x_train[columns],
        y_train,
        eval_set=[(x_val[columns], y_val)],
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    scores = model.predict_proba(x_val[columns])[:, 1]
    pr_auc = float(average_precision_score(y_val, scores))
    best_iteration = int(model.best_iteration)
    print(
        f"  {name:<28} PR-AUC {pr_auc:.4f}  "
        f"best_iteration {best_iteration}  "
        f"train {elapsed:.1f}s"
    )
    return {
        "name": name,
        "impute": impute,
        "model": model,
        "scores": scores,
        "pr_auc": pr_auc,
        "best_iteration": best_iteration,
        "best_score": float(model.best_score),
        "train_seconds": elapsed,
        "columns": columns,
        "missing_flags": flag_cols,
        "x_val": x_val,
    }


def _operating_points(y_val: np.ndarray, scores: np.ndarray, val: pd.DataFrame) -> dict:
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
        per_scenario = None
    else:
        per_scenario = _scenario_recall(val, scores, scenario_point["threshold"])
    return {
        "precision_at_recall": precision_at_recall,
        "recall_at_precision_0.90": recall_at_precision,
        "per_scenario_at_overall_recall_0.80": None
        if scenario_point is None
        else {
            "threshold": scenario_point["threshold"],
            "precision": scenario_point["precision"],
            "achieved_recall": scenario_point["achieved_recall"],
            "scenarios": per_scenario,
        },
    }


def _pct(point: dict | None, key: str) -> str:
    if not point:
        return "not reached"
    return f"{point[key]:.2%}"


def _print_comparison(baseline: dict, xgb: dict, points: dict) -> None:
    b_pr = baseline["precision_at_recall"]
    x_pr = points["precision_at_recall"]
    b_rp = baseline["recall_at_precision_0.90"]
    x_rp = points["recall_at_precision_0.90"]
    b_sc = baseline["per_scenario_at_overall_recall_0.80"]
    x_sc = points["per_scenario_at_overall_recall_0.80"]

    print()
    print("=" * 78)
    print("VALIDATION (days 61–75): baseline vs chosen XGBoost")
    print("=" * 78)
    print(f"{'metric':<36}{'baseline':>18}{'xgboost':>18}")
    print("-" * 72)
    print(f"{'PR-AUC':<36}{baseline['pr_auc']:>18.4f}{xgb['pr_auc']:>18.4f}")
    for target in RECALL_TARGETS:
        key = f"{target:.2f}"
        label = f"precision at recall {target:.0%}"
        print(f"{label:<36}{_pct(b_pr[key], 'precision'):>18}{_pct(x_pr[key], 'precision'):>18}")
    print(
        f"{'recall at precision 90%':<36}"
        f"{_pct(b_rp, 'recall'):>18}{_pct(x_rp, 'recall'):>18}"
    )
    print(f"{'best iteration':<36}{'-':>18}{xgb['best_iteration']:>18d}")
    print(f"{'training time (s)':<36}{'-':>18}{xgb['train_seconds']:>18.1f}")

    print()
    print(
        "Recall per fraud scenario at the 80% overall-recall threshold "
        "(caught/fraud):"
    )
    print(f"{'scenario':<22}{'baseline':>16}{'xgboost':>16}")
    print("-" * 54)
    x_map = {} if x_sc is None else x_sc["scenarios"]
    for name in SCENARIOS:
        b_label = b_sc["scenarios"][name]["label"]
        x_label = "n/a" if name not in x_map else x_map[name]["label"]
        print(f"{name:<22}{b_label:>16}{x_label:>16}")
    if x_sc is not None:
        print(
            f"  xgboost threshold {x_sc['threshold']:.4f}, "
            f"overall recall {x_sc['achieved_recall']:.2%}, "
            f"precision {x_sc['precision']:.2%}"
        )


def main() -> None:
    config.ensure_dirs()
    if not config.BASELINE_METRICS_JSON.exists():
        raise RuntimeError(
            f"Missing {config.BASELINE_METRICS_JSON}. Run python -m src.train_baseline first."
        )
    baseline = json.loads(config.BASELINE_METRICS_JSON.read_text(encoding="utf-8"))

    train, val = _load_train_val()
    if int(train["day"].max()) > config.TRAIN_DAYS[1]:
        raise RuntimeError("Training frame contains rows after day 60.")
    if int(val["day"].min()) < config.VAL_DAYS[0] or int(val["day"].max()) > config.VAL_DAYS[1]:
        raise RuntimeError("Validation frame is not restricted to days 61–75.")

    y_train = train["is_fraud"].to_numpy(dtype=int)
    y_val = val["is_fraud"].to_numpy(dtype=int)
    spw = _scale_pos_weight(y_train)
    print(f"scale_pos_weight (train neg/pos): {spw:.2f}")
    print("Variants (validation PR-AUC, early stopping on days 61–75):")

    native = _fit_variant(
        "native NaN", train, val, y_train, y_val, spw, impute=False
    )
    imputed = _fit_variant(
        "median + missing flags", train, val, y_train, y_val, spw, impute=True
    )
    winner = imputed if imputed["pr_auc"] > native["pr_auc"] else native
    loser = native if winner is imputed else imputed
    print(f"Kept: {winner['name']} (validation PR-AUC {winner['pr_auc']:.4f}).")

    points = _operating_points(y_val, winner["scores"], val)
    version = f"xgb-v1-{date.today().isoformat()}"

    # sklearn 1.10 dropped `_estimator_type`; XGBoost 2.1 still reads it when saving.
    winner["model"]._estimator_type = "classifier"
    winner["model"].save_model(config.MODEL_JSON)
    feature_list = {
        "model_version": version,
        "variant": winner["name"],
        "columns": winner["columns"],
        "numeric": list(config.FEATURE_COLUMNS),
        "categorical": ["merchant_category"],
        "missing_flags": winner["missing_flags"],
        "enable_categorical": True,
    }
    config.FEATURE_LIST_JSON.write_text(
        json.dumps(feature_list, indent=2) + "\n", encoding="utf-8"
    )
    config.MODEL_VERSION_TXT.write_text(version + "\n", encoding="utf-8")

    def _variant_summary(result: dict) -> dict:
        return {
            "name": result["name"],
            "pr_auc": result["pr_auc"],
            "best_iteration": result["best_iteration"],
            "xgb_best_score_aucpr": result["best_score"],
            "train_seconds": result["train_seconds"],
            "missing_flags": result["missing_flags"],
            "n_columns": len(result["columns"]),
        }

    metrics = {
        "model": "XGBClassifier",
        "model_version": version,
        "params": {
            "tree_method": "hist",
            "n_jobs": -1,
            "device": "cpu",
            "scale_pos_weight": spw,
            "eval_metric": "aucpr",
            "early_stopping_rounds": 50,
            "n_estimators": 2000,
            "learning_rate": 0.05,
            "max_depth": 6,
            "random_state": config.SEED,
            "enable_categorical": True,
        },
        "split": {
            "train_days": list(config.TRAIN_DAYS),
            "validation_days": list(config.VAL_DAYS),
            "early_stopping": "validation",
            "test_set_used": False,
        },
        "n_train": int(len(train)),
        "n_train_fraud": int(y_train.sum()),
        "n_val": int(len(val)),
        "n_val_fraud": int(y_val.sum()),
        "variants": [_variant_summary(native), _variant_summary(imputed)],
        "chosen_variant": winner["name"],
        "pr_auc": winner["pr_auc"],
        "best_iteration": winner["best_iteration"],
        "train_seconds": winner["train_seconds"],
        **points,
    }
    config.XGB_METRICS_JSON.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    _print_comparison(baseline, winner, points)
    print()
    print(f"Chosen variant's rival ({loser['name']}) PR-AUC: {loser['pr_auc']:.4f}")
    print(f"model_version: {version}")
    print(f"Saved: {config.MODEL_JSON}")
    print(f"Saved: {config.FEATURE_LIST_JSON}")
    print(f"Saved: {config.XGB_METRICS_JSON}")
    print(f"Saved: {config.MODEL_VERSION_TXT}")


if __name__ == "__main__":
    main()
