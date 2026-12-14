"""Business-rule predicates. The model and the test period are not involved."""
from __future__ import annotations

import pandas as pd

from src.rules import apply_rules, apply_rules_vectorized


def _burst_features(new_device: float) -> dict:
    """Five earlier payments plus this one: six small payments in 10 minutes."""
    return {
        "payer_cnt_10min": 5.0,
        "is_new_device_for_payer": new_device,
        "wilaya_mismatch": 0.0,
        "amount_over_payer_median": 1.0,
        "merchant_age_days": 400.0,
        "merchant_new_payers_24h": 0.0,
        "is_night": 0.0,
    }


def _payment() -> dict:
    return {"amount_dzd": 200.0}


def test_burst_of_six_from_the_usual_device_does_not_fire() -> None:
    fired = apply_rules(_payment(), _burst_features(0.0))
    assert all(rule["name"] != "BURST" for rule in fired)


def test_burst_of_six_from_a_new_device_fires_and_keeps_its_text() -> None:
    fired = apply_rules(_payment(), _burst_features(1.0))
    burst = [rule for rule in fired if rule["name"] == "BURST"]
    assert len(burst) == 1
    assert "new device" in burst[0]["text"]
    assert burst[0]["severity"] == "review"


def test_vectorized_burst_matches_the_new_device_requirement() -> None:
    features = pd.DataFrame(
        [
            _burst_features(0.0),
            _burst_features(1.0),
        ]
    )
    payments = pd.DataFrame({"amount_dzd": [200.0, 200.0]})
    fired = apply_rules_vectorized(payments, features)
    assert fired["BURST_fired"].tolist() == [False, True]
