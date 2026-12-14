"""Analyst sentences for SHAP features, and rule text that is not repeated."""
from __future__ import annotations

from html import unescape

from src.explain import feature_sentence, merge_reasons, reason_contribution, reason_text


def test_feature_sentences_use_the_actual_value() -> None:
    assert feature_sentence("amount_over_payer_median", 8) == "Amount is 8.0× this payer's usual"
    assert feature_sentence("is_new_device_for_payer", 1) == "First payment from this device"
    assert feature_sentence("payer_cnt_10min", 6) == "6 payments in the last 10 minutes"
    assert feature_sentence("distance_from_home_km", 706) == "Payment 706 km from home"
    assert feature_sentence("merchant_age_days", 4) == "Merchant registered 4 days ago"
    assert feature_sentence("is_night", 1) == "Payment during the night (01:00–05:00)"
    assert feature_sentence("device_id_is_missing", 1) == "Device information missing"
    assert feature_sentence("location_is_missing", 1) == "Location unavailable"


def test_rule_text_is_kept_and_a_repeated_sentence_is_dropped() -> None:
    shap_rows = [
        {
            "text": "First payment from this device",
            "contribution": 1.2,
            "feature": "is_new_device_for_payer",
        }
    ]
    rules = [
        {
            "name": "BURST",
            "severity": "review",
            "text": "6 payments in the last 10 minutes from a new device",
        },
        {
            "name": "DUP",
            "severity": "review",
            "text": "First payment from this device",
        },
    ]
    reasons = merge_reasons(shap_rows, rules)
    assert [reason_text(item) for item in reasons] == [
        "First payment from this device",
        "6 payments in the last 10 minutes from a new device",
    ]
    assert reason_contribution(reasons[0]) == 1.2
    assert reason_contribution(reasons[1]) is None


def test_an_older_log_string_stays_a_sentence_without_a_bar() -> None:
    from app.common import reason_bar_html

    html = reason_bar_html(["Amount is 2.0× this payer's usual"])
    assert "Amount is 2.0× this payer's usual" in unescape(html)
    assert "reason-fill" not in html


def test_reason_bars_scale_to_the_strongest_contribution() -> None:
    from app.common import reason_bar_html

    html = reason_bar_html(
        [
            {"text": "First payment from this device", "contribution": 2.0, "feature": "a"},
            {"text": "Amount is 8.0× this payer's usual", "contribution": 1.0, "feature": "b"},
            {"text": "6 payments in the last 10 minutes from a new device", "contribution": None, "rule": "BURST"},
        ]
    )
    assert "First payment from this device" in html
    assert "width:100.0%" in html
    assert "width:50.0%" in html
    assert html.count("reason-fill") == 2
    assert "from a new device" in html
