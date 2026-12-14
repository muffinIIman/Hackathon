"""Online scoring: schema, a burst, a normal payment, and batch agreement.

Days 76–90 are dropped before any of these checks.
"""
from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd
import pytest

from src import config
from src.features import FEATURE_COLUMNS
from src.model_io import load_model, prepare_features
from src.scoring import score_payment


_REQUIRED_KEYS = {
    "transaction_id",
    "decision",
    "score",
    "model_decision",
    "rules_fired",
    "reasons",
    "model_version",
    "thresholds_used",
    "scored_at",
    "latency_ms",
}


def _day_index(timestamps: pd.Series) -> pd.Series:
    start = pd.Timestamp(config.START_DATE)
    return ((timestamps - start).dt.days + 1).astype(int)


@pytest.fixture(scope="module")
def raw_through_val() -> pd.DataFrame:
    csv = config.RAW_TRANSACTIONS_CSV
    if not csv.exists():
        pytest.fail(f"{csv} not found; run `python -m src.generate_data` first.")
    df = pd.read_csv(csv, parse_dates=["timestamp", "merchant_registration_date"])
    df["day"] = _day_index(df["timestamp"])
    # Test days stay out of history and out of the rows we score.
    return df.loc[df["day"] <= config.VAL_DAYS[1]].reset_index(drop=True)


@pytest.fixture(scope="module")
def val_frame(raw_through_val: pd.DataFrame) -> pd.DataFrame:
    features = pd.read_pickle(config.PROCESSED_DIR / "features.pkl")
    val = raw_through_val.loc[raw_through_val["day"] >= config.VAL_DAYS[0]].copy()
    keep = features.loc[
        features["transaction_id"].isin(set(val["transaction_id"])),
        ["transaction_id", *FEATURE_COLUMNS],
    ]
    merged = val.merge(keep, on="transaction_id", how="left", validate="one_to_one")
    if merged["payer_cnt_10min"].isna().any():
        pytest.fail("Validation rows did not match features.pkl.")
    return merged


def _burst_payment(device_id: str = "D_NEW") -> tuple[dict, pd.DataFrame]:
    """Six small payments in 10 minutes. History uses the usual device."""
    when = pd.Timestamp("2026-11-20 12:00:00")
    rows = []
    for minutes_ago in (8, 6, 4, 2, 1):
        rows.append(
            {
                "timestamp": when - timedelta(minutes=minutes_ago),
                "amount_dzd": 200.0,
                "payer_id": "P_SCORE",
                "merchant_id": "M_SCORE",
                "device_id": "D_OLD",
            }
        )
    history = pd.DataFrame(rows)
    payment = {
        "transaction_id": "T_BURST",
        "timestamp": when,
        "amount_dzd": 200.0,
        "payer_id": "P_SCORE",
        "payer_home_wilaya": "Oran",
        "merchant_id": "M_SCORE",
        "merchant_category": "grocery",
        "merchant_wilaya": "Oran",
        "merchant_registration_date": "2020-01-01",
        "device_id": device_id,
        "tx_latitude": 35.70,
        "tx_longitude": -0.63,
    }
    return payment, history


def _reason_texts(reasons: list) -> list[str]:
    texts = []
    for item in reasons:
        if isinstance(item, str):
            texts.append(item)
            continue
        assert isinstance(item, dict)
        assert isinstance(item["text"], str) and item["text"]
        texts.append(item["text"])
    return texts


def test_score_payment_returns_a_valid_dict() -> None:
    payment, history = _burst_payment()
    result = score_payment(payment, history)

    assert set(result) >= _REQUIRED_KEYS
    assert result["transaction_id"] == "T_BURST"
    assert result["decision"] in ("approve", "review", "block")
    assert result["model_decision"] in ("approve", "review", "block")
    assert 0.0 <= result["score"] <= 1.0
    assert result["model_version"] == config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    assert result["thresholds_used"]["review_threshold"] < result["thresholds_used"]["block_threshold"]
    assert result["latency_ms"] >= 0
    assert isinstance(result["reasons"], list)
    assert _reason_texts(result["reasons"])
    for rule in result["rules_fired"]:
        assert set(rule) >= {"name", "severity", "text"}
        assert rule["severity"] in ("review", "block")

    with pytest.raises(ValueError):
        score_payment({**payment, "amount_dzd": 0}, history)
    with pytest.raises(ValueError):
        bad = dict(payment)
        del bad["payer_id"]
        score_payment(bad, history)


def test_burst_from_a_new_device_is_at_least_review() -> None:
    payment, history = _burst_payment("D_NEW")
    result = score_payment(payment, history)
    assert result["decision"] in ("review", "block")
    burst = [rule for rule in result["rules_fired"] if rule["name"] == "BURST"]
    assert len(burst) == 1
    # The rule text stays in the reasons even when the model already flagged it.
    assert burst[0]["text"] in _reason_texts(result["reasons"])


def test_flagged_payment_has_reasons_and_a_burst_mentions_the_device(tmp_path) -> None:
    from src.db import list_decisions, log_decision

    payment, history = _burst_payment("D_NEW")
    result = score_payment(payment, history)
    assert result["decision"] in ("review", "block")
    texts = _reason_texts(result["reasons"])
    assert texts
    blob = " ".join(texts).lower()
    assert "new device" in blob or "first payment from this device" in blob
    shap_rows = [
        item
        for item in result["reasons"]
        if isinstance(item, dict) and item.get("contribution") is not None
    ]
    assert 1 <= len(shap_rows) <= 3
    assert all(float(item["contribution"]) > 0 for item in shap_rows)
    assert all(item.get("feature") for item in shap_rows)

    log_decision(result, payment, path=tmp_path / "log.db")
    stored = list_decisions(path=tmp_path / "log.db")[0]["reasons"]
    stored_shap = [item for item in stored if isinstance(item, dict) and item.get("contribution")]
    assert [item["feature"] for item in stored_shap] == [item["feature"] for item in shap_rows]
    assert stored_shap[0]["contribution"] == shap_rows[0]["contribution"]


def test_a_warm_score_stays_under_a_second() -> None:
    payment, history = _burst_payment()
    score_payment(payment, history)
    result = score_payment(payment, history)
    assert result["latency_ms"] < 1000


def test_burst_from_the_usual_device_does_not_fire() -> None:
    payment, history = _burst_payment("D_OLD")
    result = score_payment(payment, history)
    assert all(rule["name"] != "BURST" for rule in result["rules_fired"])


def test_regular_payment_is_approved(raw_through_val: pd.DataFrame, val_frame: pd.DataFrame) -> None:
    calm = val_frame.loc[
        (val_frame["is_fraud"] == 0)
        & (val_frame["is_new_device_for_payer"] == 0)
        & (val_frame["is_new_merchant_for_payer"] == 0)
        & (val_frame["wilaya_mismatch"] == 0)
        & (val_frame["is_night"] == 0)
        & (val_frame["payer_cnt_10min"] == 0)
        & (val_frame["payer_cnt_1h"] <= 1)
        & val_frame["amount_over_payer_median"].between(0.5, 1.5)
        & (val_frame["merchant_age_days"] >= 30)
        & (val_frame["distance_from_home_km"].fillna(0) < 30)
    ]
    assert len(calm) > 0, "No ordinary validation payment matched the calm profile."
    row = calm.iloc[0]
    payment = raw_through_val.loc[
        raw_through_val["transaction_id"] == row["transaction_id"]
    ].iloc[0].to_dict()
    history = raw_through_val.loc[raw_through_val["timestamp"] < payment["timestamp"]]
    result = score_payment(payment, history)
    assert result["decision"] == "approve"
    assert result["model_decision"] == "approve"
    assert result["rules_fired"] == []


def test_online_score_matches_batch_on_20_validation_rows(
    raw_through_val: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> None:
    picked = val_frame.sample(n=20, random_state=config.SEED)
    model, preprocess = load_model()
    batch_scores = model.predict_proba(prepare_features(picked, preprocess))[:, 1]
    expected = dict(zip(picked["transaction_id"], batch_scores))

    raw_by_id = raw_through_val.set_index("transaction_id", drop=False)
    for transaction_id, batch_score in expected.items():
        payment = raw_by_id.loc[transaction_id].to_dict()
        history = raw_through_val.loc[raw_through_val["timestamp"] < payment["timestamp"]]
        online = score_payment(payment, history)
        assert math.isclose(online["score"], float(batch_score), rel_tol=1e-5, abs_tol=1e-5), (
            f"{transaction_id}: online {online['score']} != batch {batch_score}"
        )
