"""The saved test curve is a downsample of the frozen model's test scores."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.evaluate import build_test_curve
from src.thresholds import TRADEOFF_RECALLS

ROOT = Path(__file__).resolve().parents[1]
_BANNER = (
    "Measured once on test days 76–90 (never used for training or tuning). Synthetic data."
)


def test_curve_downsamples_and_keeps_the_thresholds() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(800)
    labels = np.zeros(800, dtype=int)
    labels[:80] = 1
    rng.shuffle(labels)
    scores = scores * 0.2
    scores[labels == 1] += 0.75
    payload = build_test_curve(labels, scores, 0.7, 0.9, "unit")
    assert payload["evaluated_on"] == "test days 76-90"
    assert payload["n_points_full"] > payload["n_points"]
    assert 150 <= payload["n_points"] <= 200
    assert [row["target_recall"] for row in payload["tradeoff"]] == list(TRADEOFF_RECALLS)
    for name, cutoff in (("review", 0.7), ("block", 0.9)):
        point = payload["operating_points"][name]
        assert point["threshold"] == cutoff
        assert point["precision"] is not None
        assert any(
            abs(row["recall"] - point["recall"]) < 1e-12
            and abs(row["precision"] - point["precision"]) < 1e-12
            for row in payload["points"]
        )


def test_saved_v2_curve_matches_the_metrics_report() -> None:
    curve = json.loads((ROOT / "models" / "test_curve_v2.json").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "models" / "test_metrics_v2.json").read_text(encoding="utf-8"))
    alone = metrics["model_alone"]
    used = metrics["thresholds_used"]
    assert curve["model_version"] == metrics["model_version"]
    assert curve["evaluated_on"] == "test days 76-90"
    assert 150 <= curve["n_points"] <= 220
    assert len(curve["points"]) == curve["n_points"]
    review = curve["operating_points"]["review"]
    block = curve["operating_points"]["block"]
    assert review["threshold"] == used["review_threshold"]
    assert block["threshold"] == used["block_threshold"]
    assert review["flagged"] == (
        alone["decisions"]["review"]["payments"] + alone["decisions"]["block"]["payments"]
    )
    assert review["fraud"] == alone["decisions"]["review"]["fraud"] + alone["decisions"]["block"]["fraud"]
    assert block["flagged"] == alone["decisions"]["block"]["payments"]
    assert block["fraud"] == alone["decisions"]["block"]["fraud"]
    assert abs(review["precision"] - alone["review_block_precision"]) < 1e-12
    assert abs(review["recall"] - alone["review_block_recall"]) < 1e-12
    assert abs(block["precision"] - alone["block_precision"]) < 1e-12
    assert abs(block["recall"] - alone["block_recall"]) < 1e-12
    assert [row["target_recall"] for row in curve["tradeoff"]] == list(TRADEOFF_RECALLS)
    assert all(row["reached"] for row in curve["tradeoff"])


def test_pages_prefer_the_final_report_and_keep_v2() -> None:
    common = (ROOT / "app" / "common.py").read_text(encoding="utf-8")
    assert "test_metrics_final.json" in common
    assert "test_metrics_v2.json" in common
    home = (ROOT / "app" / "Home.py").read_text(encoding="utf-8")
    page = (ROOT / "app" / "pages" / "4_Model_performance.py").read_text(encoding="utf-8")
    assert "evaluation()" in home
    assert "evaluation()" in page
    assert "_rules_card(report)" in page


def test_performance_page_uses_the_holdout_banner() -> None:
    page = (ROOT / "app" / "pages" / "4_Model_performance.py").read_text(encoding="utf-8")
    catalog = json.loads((ROOT / "app" / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert 't("perf.banner")' in page
    assert catalog["perf.banner"] == _BANNER
    assert "test_curve" in page
    assert "get_metrics" in page
    assert "test_metrics_v1.json" in page
