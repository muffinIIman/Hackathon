"""Saved cutoffs, and the review rule: tightest 95% recall, else the 2% cap."""
from __future__ import annotations

import json

import numpy as np

from src import config
from src.thresholds import _band_count, _choose_review


def test_thresholds_json_loads_and_matches_model_version() -> None:
    payload = json.loads(config.THRESHOLDS_JSON.read_text(encoding="utf-8"))
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    assert payload["block_threshold"] > payload["review_threshold"]
    assert payload["model_version"] == version
    assert payload["chosen_on"] == "validation days 61-75"
    rule = payload["criteria"]["review_rule"]
    assert "highest score threshold" in rule
    assert payload["criteria"]["review_rate"] <= config.MAX_REVIEW_RATE_ON_VAL + 1e-12


def test_review_picks_highest_threshold_that_hits_95_percent() -> None:
    """A wider net also fits in 2%. The cutoff stays at the tightest 95% point."""
    curve = {
        "threshold": np.array([0.40, 0.80, 0.99]),
        "flagged": np.array([119, 110, 100]),
        "recall": np.array([0.99, 0.96, 0.90]),
    }
    review, met = _choose_review(curve, 0.99, n_payments=1000)
    assert review == 0.80
    assert met is True


def test_review_falls_back_to_two_percent_cap() -> None:
    """The 95% point flags more than 2% for review, so the cap is used."""
    curve = {
        "threshold": np.array([0.50, 0.70, 0.85, 0.99]),
        "flagged": np.array([200, 120, 110, 100]),
        "recall": np.array([0.96, 0.90, 0.85, 0.80]),
    }
    review, met = _choose_review(curve, 0.99, n_payments=1000)
    assert review == 0.70
    assert met is False


def test_review_stays_empty_when_block_already_has_95_percent_recall() -> None:
    curve = {
        "threshold": np.array([0.10, 0.50, 0.99]),
        "flagged": np.array([300, 150, 100]),
        "recall": np.array([1.0, 0.97, 0.96]),
    }
    review, met = _choose_review(curve, 0.99, n_payments=1000)
    assert review < 0.99
    assert _band_count(curve, review, 0.99) == 0
    assert met is True
