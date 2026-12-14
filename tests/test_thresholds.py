"""The saved cutoffs are ordered and belong to the saved model."""
from __future__ import annotations

import json

from src import config


def test_thresholds_json_loads_and_matches_model_version() -> None:
    payload = json.loads(config.THRESHOLDS_JSON.read_text(encoding="utf-8"))
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    assert payload["block_threshold"] > payload["review_threshold"]
    assert payload["model_version"] == version
    assert payload["chosen_on"] == "validation days 61-75"
