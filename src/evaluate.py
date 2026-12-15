"""Final test-set report for the saved model. Nothing is refit.

Scores days 76–90 with the saved model, preprocess.json and thresholds.json,
then applies the saved rule severities. The model and the rules are not
modified. This writes the v2 report and leaves models/test_metrics_v1.json
untouched, then writes models/comparison_v1_v2.md and models/test_curve_v2.json
(the test precision-recall curve, about 200 points, and the two saved thresholds).

Run (local CPU, project venv):
    python -m src.evaluate

Refresh only the curve, without rewriting the metrics report:
    python -c "from src.evaluate import save_test_curve; save_test_curve()"
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config
from src.features import FEATURE_COLUMNS
from src.model_io import load_model, prepare_features
from src.rules import apply_rules_vectorized, load_rule_severities
from src.thresholds import TRADEOFF_RECALLS
from src.train_baseline import SCENARIOS

_DECISIONS = ("approve", "review", "block")
_RANK = {"approve": 0, "review": 1, "block": 2}
_OUT = config.MODELS_DIR / "test_metrics_v2.json"
_FINAL = config.MODELS_DIR / "test_metrics_final.json"
_V1_OUT = config.MODELS_DIR / "test_metrics_v1.json"
_COMPARISON = config.MODELS_DIR / "comparison_v1_v2.md"
_CURVE_OUT = config.MODELS_DIR / "test_curve_v2.json"
_CURVE_TARGET = 200
_SCORE_FILES = (
    config.MODELS_DIR / "test_scores_v2.npz",
    config.PROCESSED_DIR / "test_scores_v2.npz",
)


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


def _rule_ranks(fired: pd.DataFrame) -> np.ndarray:
    severities = load_rule_severities()
    rank = np.zeros(len(fired), dtype=np.int8)
    for name, severity in severities.items():
        mask = fired[f"{name}_fired"].to_numpy()
        level = np.int8(_RANK[severity])
        rank = np.maximum(rank, np.where(mask, level, 0).astype(np.int8))
    return rank


def _reviews_where_model_approved(
    y: np.ndarray,
    model_rank: np.ndarray,
    fired: pd.DataFrame,
) -> dict[str, Any]:
    """Payments a review rule caught that the model had approved.

    A payment also hit by a block rule is left out: the rules sent that
    payment to block, not to review. Per-rule rows can overlap.
    """
    severities = load_rule_severities()
    fraud = y == 1
    model_approved = model_rank == _RANK["approve"]
    block_also = np.zeros(len(y), dtype=bool)
    review_any = np.zeros(len(y), dtype=bool)
    for name, severity in severities.items():
        mask = fired[f"{name}_fired"].to_numpy()
        if severity == "block":
            block_also |= mask
        else:
            review_any |= mask
    sent = model_approved & review_any & ~block_also
    per_rule = []
    for name, severity in severities.items():
        if severity != "review":
            continue
        mask = model_approved & fired[f"{name}_fired"].to_numpy() & ~block_also
        per_rule.append(
            {
                "rule": name,
                "payments": int(mask.sum()),
                "fraud": int((mask & fraud).sum()),
                "legit": int((mask & ~fraud).sum()),
            }
        )
    return {
        "unique_payments": int(sent.sum()),
        "fraud": int((sent & fraud).sum()),
        "legit": int((sent & ~fraud).sum()),
        "per_rule": per_rule,
    }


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


def _pr_curve(scores: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """One row per distinct score. ``flagged`` counts payments with score >= threshold."""
    order = np.argsort(scores, kind="mergesort")
    ordered = scores[order]
    fraud = (y[order] == 1).astype(np.int64)
    suffix_tp = np.cumsum(fraud[::-1])[::-1]
    suffix_n = np.arange(len(ordered), 0, -1)
    thresholds, first = np.unique(ordered, return_index=True)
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


def _select_indexes(n: int, anchors: list[int | None], target: int) -> np.ndarray:
    keep = sorted({int(i) for i in anchors if i is not None and 0 <= int(i) < n})
    if n <= target:
        return np.arange(n)
    budget = max(target - len(keep), 2)
    grid = np.linspace(0, n - 1, budget).round().astype(int)
    return np.unique(np.concatenate([grid, np.asarray(keep, dtype=int)]))


def _cutoff_point(
    curve: dict[str, np.ndarray],
    n_fraud: int,
    cutoff: float,
) -> tuple[dict[str, Any], int | None]:
    """Precision and recall for every test score at or above ``cutoff``."""
    thresholds = curve["threshold"]
    idx = int(np.searchsorted(thresholds, cutoff, side="left"))
    if idx >= len(thresholds):
        return {
            "threshold": float(cutoff),
            "precision": None,
            "recall": 0.0,
            "flagged": 0,
            "fraud": 0,
            "legit": 0,
            "missed_fraud": n_fraud,
        }, None
    tp = int(curve["tp"][idx])
    flagged = int(curve["flagged"][idx])
    return {
        "threshold": float(cutoff),
        "precision": float(curve["precision"][idx]),
        "recall": float(curve["recall"][idx]),
        "flagged": flagged,
        "fraud": tp,
        "legit": flagged - tp,
        "missed_fraud": n_fraud - tp,
    }, idx


def _tradeoff_from_curve(
    curve: dict[str, np.ndarray],
    n_fraud: int,
    target: float,
) -> tuple[dict[str, Any], int | None]:
    """Highest threshold whose recall is still at least ``target``."""
    ok = curve["recall"] >= target
    if not bool(np.any(ok)):
        return {"target_recall": float(target), "reached": False}, None
    idx = int(np.flatnonzero(ok)[np.argmax(curve["threshold"][ok])])
    tp = int(curve["tp"][idx])
    flagged = int(curve["flagged"][idx])
    return {
        "target_recall": float(target),
        "reached": True,
        "threshold": float(curve["threshold"][idx]),
        "achieved_recall": tp / n_fraud,
        "flagged": flagged,
        "false_alarms": flagged - tp,
        "missed_fraud": n_fraud - tp,
    }, idx


def build_test_curve(
    y: np.ndarray,
    scores: np.ndarray,
    review: float,
    block: float,
    model_version: str,
) -> dict[str, Any]:
    """Downsample the test precision-recall curve and mark the two thresholds.

    Recall targets are 85, 90, 95 and 98 percent. Each trade-off row is the
    highest score that still reaches that recall on these labels.
    """
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores):
        raise RuntimeError("Scores and labels have different lengths.")
    n_fraud = int((y == 1).sum())
    if n_fraud == 0:
        raise RuntimeError("Test curve needs at least one fraud label.")
    curve = _pr_curve(scores, y)
    review_point, review_idx = _cutoff_point(curve, n_fraud, float(review))
    block_point, block_idx = _cutoff_point(curve, n_fraud, float(block))
    tradeoff: list[dict[str, Any]] = []
    trade_idx: list[int] = []
    for target in TRADEOFF_RECALLS:
        row, idx = _tradeoff_from_curve(curve, n_fraud, float(target))
        tradeoff.append(row)
        if idx is not None:
            trade_idx.append(idx)
    chosen = _select_indexes(
        len(curve["threshold"]),
        [0, len(curve["threshold"]) - 1, review_idx, block_idx, *trade_idx],
        _CURVE_TARGET,
    )
    points = [
        {
            "threshold": float(curve["threshold"][i]),
            "precision": float(curve["precision"][i]),
            "recall": float(curve["recall"][i]),
        }
        for i in chosen
    ]
    points.sort(key=lambda row: (row["recall"], -row["threshold"]))
    return {
        "model_version": model_version,
        "evaluated_on": "test days 76-90",
        "n_scores": int(len(scores)),
        "n_points_full": int(len(curve["threshold"])),
        "n_points": len(points),
        "points": points,
        "operating_points": {"review": review_point, "block": block_point},
        "tradeoff": tradeoff,
    }


def _write_curve_file(payload: dict[str, Any]) -> None:
    _CURVE_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _saved_test_scores(test: pd.DataFrame) -> np.ndarray | None:
    """Scores already stored for these test rows, or None."""
    ids = test["transaction_id"].astype(str).to_numpy()
    for path in _SCORE_FILES:
        if not path.is_file():
            continue
        blob = np.load(path, allow_pickle=False)
        if "scores" not in blob.files:
            continue
        scores = np.asarray(blob["scores"], dtype=float)
        if "transaction_id" in blob.files:
            saved_ids = np.asarray(blob["transaction_id"]).astype(str)
            if len(saved_ids) != len(ids) or not np.array_equal(saved_ids, ids):
                continue
        if len(scores) != len(test):
            continue
        return scores
    return None


def _score_test_rows(test: pd.DataFrame) -> np.ndarray:
    saved = _saved_test_scores(test)
    if saved is not None:
        return saved
    model, preprocess = load_model()
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    if preprocess["model_version"] != version:
        raise RuntimeError(
            f"preprocess.json model_version {preprocess['model_version']!r} "
            f"does not match {version!r}."
        )
    return model.predict_proba(prepare_features(test, preprocess))[:, 1]


def _require_curve_matches_saved_metrics(payload: dict[str, Any]) -> None:
    """Refuse to publish a curve that disagrees with the saved test report."""
    saved = json.loads(_OUT.read_text(encoding="utf-8"))
    alone = saved["model_alone"]
    used = saved["thresholds_used"]
    review = payload["operating_points"]["review"]
    block = payload["operating_points"]["block"]
    problems: list[str] = []
    if abs(float(review["threshold"]) - float(used["review_threshold"])) > 1e-12:
        problems.append("review threshold")
    if abs(float(block["threshold"]) - float(used["block_threshold"])) > 1e-12:
        problems.append("block threshold")
    review_flagged = int(alone["decisions"]["review"]["payments"]) + int(
        alone["decisions"]["block"]["payments"]
    )
    review_fraud = int(alone["decisions"]["review"]["fraud"]) + int(alone["decisions"]["block"]["fraud"])
    if int(review["flagged"]) != review_flagged or int(review["fraud"]) != review_fraud:
        problems.append(
            f"review operating point (curve {review['flagged']} flagged / {review['fraud']} fraud, "
            f"report {review_flagged} flagged / {review_fraud} fraud)"
        )
    block_flagged = int(alone["decisions"]["block"]["payments"])
    block_fraud = int(alone["decisions"]["block"]["fraud"])
    if int(block["flagged"]) != block_flagged or int(block["fraud"]) != block_fraud:
        problems.append(
            f"block operating point (curve {block['flagged']} flagged / {block['fraud']} fraud, "
            f"report {block_flagged} flagged / {block_fraud} fraud)"
        )
    if problems:
        raise RuntimeError(
            "Test curve does not match models/test_metrics_v2.json ("
            + "; ".join(problems)
            + "). The curve file was not written."
        )


def save_test_curve() -> dict[str, Any]:
    """Write models/test_curve_v2.json and leave the metrics report untouched.

    Uses saved test scores when ``test_scores_v2.npz`` matches the test
    transaction ids. Otherwise the frozen model is scored on days 76–90.
    Thresholds and rules are read, not changed.
    """
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    review, block = _load_saved_cutoffs(version)
    _dataset, test = _load_test()
    y = test["is_fraud"].to_numpy(dtype=int)
    scores = _score_test_rows(test)
    payload = build_test_curve(y, scores, review, block, version)
    _require_curve_matches_saved_metrics(payload)
    _write_curve_file(payload)
    return payload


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
    fired = apply_rules_vectorized(test, test)
    final_rank = np.maximum(model_rank, _rule_ranks(fired))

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
        "rules_review_where_model_approved": _reviews_where_model_approved(y, model_rank, fired),
    }
    _OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_curve_file(build_test_curve(y, scores, review, block, version))
    return payload


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=config.PROJECT_ROOT,
        text=True,
    ).strip()


def evaluate_final() -> tuple[dict[str, Any], dict[str, float]]:
    """Score days 76–90 once with the current rules.

    Writes ``models/test_metrics_final.json`` and leaves the v2 report, the
    curve, and the comparison note untouched. The model and the thresholds
    are read, not changed.
    """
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
    fired = apply_rules_vectorized(test, test)
    final_rank = np.maximum(model_rank, _rule_ranks(fired))

    payload = {
        "model_version": version,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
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
        "rules_review_where_model_approved": _reviews_where_model_approved(y, model_rank, fired),
    }
    amounts = test["amount_dzd"].to_numpy(dtype=float)
    fraud = y == 1
    caught = fraud & (final_rank >= _RANK["review"])
    missed = fraud & (final_rank == _RANK["approve"])
    money = {
        "fraud_dzd": float(amounts[fraud].sum()),
        "caught_dzd": float(amounts[caught].sum()),
        "missed_dzd": float(amounts[missed].sum()),
    }
    _FINAL.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload, money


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


def _print_rule_reviews(report: dict[str, Any]) -> None:
    print()
    print("Rules that sent a model-approved payment to review")
    print("-" * 62)
    print(f"{'rule':<24}{'payments':>12}{'fraud':>12}{'legit':>12}")
    print("-" * 62)
    for row in report["per_rule"]:
        print(
            f"{row['rule']:<24}{row['payments']:>12,}{row['fraud']:>12,}{row['legit']:>12,}"
        )
    print("-" * 62)
    print(
        f"{'unique payments':<24}{report['unique_payments']:>12,}"
        f"{report['fraud']:>12,}{report['legit']:>12,}"
    )


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def _scenario_cell(rows: list[dict[str, Any]], name: str) -> str:
    for row in rows:
        if row["scenario"] == name:
            recall = "n/a" if row["recall"] is None else _pct(row["recall"])
            return f"{row['label']} ({recall})"
    return "n/a"


def _load_v1_training() -> dict[str, Any]:
    """Training fraud count and validation PR-AUC from the tagged v1 model."""
    text = subprocess.check_output(
        ["git", "show", "v1-baseline-dataset:models/xgb_metrics.json"],
        cwd=config.PROJECT_ROOT,
        text=True,
    )
    return json.loads(text)


def _comparison_markdown(v1: dict[str, Any], v2: dict[str, Any]) -> str:
    v1_train = _load_v1_training()
    v2_train = json.loads(config.XGB_METRICS_JSON.read_text(encoding="utf-8"))
    rows = [
        ("Dataset rows", f"{v1['dataset']['rows']:,}", f"{v2['dataset']['rows']:,}"),
        ("Training frauds", f"{v1_train['n_train_fraud']:,}", f"{v2_train['n_train_fraud']:,}"),
        ("Test frauds", f"{v1['test_period']['fraud_count']:,}", f"{v2['test_period']['fraud_count']:,}"),
        ("Validation PR-AUC", f"{v1_train['pr_auc']:.4f}", f"{v2_train['pr_auc']:.4f}"),
        ("Test PR-AUC", f"{v1['model_alone']['pr_auc']:.4f}", f"{v2['model_alone']['pr_auc']:.4f}"),
        (
            "Block precision (model)",
            _pct(v1["model_alone"]["block_precision"]),
            _pct(v2["model_alone"]["block_precision"]),
        ),
        (
            "Block recall (model)",
            _pct(v1["model_alone"]["block_recall"]),
            _pct(v2["model_alone"]["block_recall"]),
        ),
        (
            "Review+block precision (model)",
            _pct(v1["model_alone"]["review_block_precision"]),
            _pct(v2["model_alone"]["review_block_precision"]),
        ),
        (
            "Review+block recall (model)",
            _pct(v1["model_alone"]["review_block_recall"]),
            _pct(v2["model_alone"]["review_block_recall"]),
        ),
        (
            "Legit flagged (model)",
            (
                f"{v1['model_alone']['legit_wrongly_flagged']:,} "
                f"({_pct(v1['model_alone']['legit_wrongly_flagged_rate'])})"
            ),
            (
                f"{v2['model_alone']['legit_wrongly_flagged']:,} "
                f"({_pct(v2['model_alone']['legit_wrongly_flagged_rate'])})"
            ),
        ),
        (
            "Block precision (model + rules)",
            _pct(v1["model_plus_rules"]["block_precision"]),
            _pct(v2["model_plus_rules"]["block_precision"]),
        ),
        (
            "Block recall (model + rules)",
            _pct(v1["model_plus_rules"]["block_recall"]),
            _pct(v2["model_plus_rules"]["block_recall"]),
        ),
        (
            "Review+block precision (model + rules)",
            _pct(v1["model_plus_rules"]["review_block_precision"]),
            _pct(v2["model_plus_rules"]["review_block_precision"]),
        ),
        (
            "Review+block recall (model + rules)",
            _pct(v1["model_plus_rules"]["review_block_recall"]),
            _pct(v2["model_plus_rules"]["review_block_recall"]),
        ),
        (
            "Legit flagged (model + rules)",
            (
                f"{v1['model_plus_rules']['legit_wrongly_flagged']:,} "
                f"({_pct(v1['model_plus_rules']['legit_wrongly_flagged_rate'])})"
            ),
            (
                f"{v2['model_plus_rules']['legit_wrongly_flagged']:,} "
                f"({_pct(v2['model_plus_rules']['legit_wrongly_flagged_rate'])})"
            ),
        ),
    ]
    lines = [
        "# v1 vs v2",
        "",
        "Test period is days 76–90. Validation PR-AUC and training frauds come from",
        "`models/xgb_metrics.json` (v2 on disk, v1 from git tag `v1-baseline-dataset`).",
        "The other rows come from `models/test_metrics_v1.json` and `models/test_metrics_v2.json`.",
        "Both datasets are synthetic.",
        "",
        "| | v1 | v2 |",
        "|---|---:|---:|",
    ]
    for label, left, right in rows:
        lines.append(f"| {label} | {left} | {right} |")
    lines.extend(
        [
            "",
            "Recall at review+block, caught/fraud.",
            "",
            "| Scenario | v1 model | v2 model | v1 model + rules | v2 model + rules |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name in SCENARIOS:
        lines.append(
            "| {name} | {a} | {b} | {c} | {d} |".format(
                name=name,
                a=_scenario_cell(v1["model_alone"]["per_scenario_recall"], name),
                b=_scenario_cell(v2["model_alone"]["per_scenario_recall"], name),
                c=_scenario_cell(v1["model_plus_rules"]["per_scenario_recall"], name),
                d=_scenario_cell(v2["model_plus_rules"]["per_scenario_recall"], name),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _print_comparison(markdown: str) -> None:
    print()
    print(markdown)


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
    _print_rule_reviews(payload["rules_review_where_model_approved"])
    v1 = json.loads(_V1_OUT.read_text(encoding="utf-8"))
    markdown = _comparison_markdown(v1, payload)
    _COMPARISON.write_text(markdown, encoding="utf-8")
    _print_comparison(markdown)
    print(f"Saved: {_OUT}")
    print(f"Saved: {_CURVE_OUT}")
    print(f"Saved: {_COMPARISON}")


if __name__ == "__main__":
    main()
