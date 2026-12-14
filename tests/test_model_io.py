"""Scoring from disk must reproduce the training matrix.

Days 76–90 are not loaded into the scored frame. Validation (days 61–75)
is the only period used here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config
from src.model_io import load_model, prepare_features
from src.train_baseline import _load_train_val


def _validation_frame() -> pd.DataFrame:
    """Days 61–75 only. The test period is dropped inside _load_train_val."""
    _train, val = _load_train_val()
    lo, hi = config.VAL_DAYS
    if int(val["day"].min()) < lo or int(val["day"].max()) > hi:
        raise AssertionError(f"Validation frame is not restricted to days {lo}-{hi}.")
    if int(val["day"].max()) >= config.TEST_DAYS[0]:
        raise AssertionError("Validation frame contains test-period rows.")
    return val


def test_rescore_validation_pr_auc_matches_saved_metrics() -> None:
    model, preprocess = load_model()
    saved = json.loads(config.XGB_METRICS_JSON.read_text(encoding="utf-8"))
    assert preprocess["model_version"] == saved["model_version"]
    assert preprocess["medians"], "Chosen variant should persist train medians."
    assert preprocess["merchant_category_levels"] == sorted(preprocess["merchant_category_levels"])

    val = _validation_frame()
    ready = prepare_features(val, preprocess)
    assert list(ready.columns) == preprocess["column_order"]
    scores = model.predict_proba(ready)[:, 1]
    pr_auc = float(average_precision_score(val["is_fraud"].to_numpy(), scores))
    assert abs(pr_auc - float(saved["pr_auc"])) <= 1e-6


def test_single_row_scores_match_batch() -> None:
    model, preprocess = load_model()
    val = _validation_frame()
    rows = val.iloc[:20]
    batch = model.predict_proba(prepare_features(rows, preprocess))[:, 1]
    singles = np.array(
        [
            model.predict_proba(prepare_features(rows.iloc[[i]], preprocess))[0, 1]
            for i in range(len(rows))
        ]
    )
    np.testing.assert_allclose(singles, batch, rtol=0, atol=1e-6)


def test_single_row_pharmacy_keeps_saved_category_code() -> None:
    _model, preprocess = load_model()
    val = _validation_frame()
    levels = preprocess["merchant_category_levels"]
    assert "pharmacy" in levels

    pharmacy = val.loc[val["merchant_category"].astype(str) == "pharmacy"]
    assert not pharmacy.empty, "Validation has no pharmacy row to compare."
    raw = pharmacy.iloc[[0]]
    batch = prepare_features(val, preprocess)
    single = prepare_features(raw, preprocess)

    assert list(single["merchant_category"].cat.categories) == levels
    assert list(batch["merchant_category"].cat.categories) == levels
    expected = levels.index("pharmacy")
    assert int(single["merchant_category"].cat.codes.iloc[0]) == expected
    assert int(batch["merchant_category"].cat.codes.loc[raw.index[0]]) == expected
