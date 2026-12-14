"""The guide's hard case: a short burst is suspicious from a new device only."""
from __future__ import annotations

import pandas as pd

from app.burst_demo import (
    burst_amounts,
    burst_times,
    default_payer,
    score_burst,
    unseen_devices,
    unused_merchant,
    usual_device,
)
from src import config
from src.db import list_decisions


def _raw() -> pd.DataFrame:
    return pd.read_csv(
        config.RAW_TRANSACTIONS_CSV,
        parse_dates=["timestamp", "merchant_registration_date"],
    )


def test_new_device_burst_reaches_review_and_usual_device_does_not(tmp_path) -> None:
    raw = _raw()
    payer_id = default_payer(raw)
    merchant_id = unused_merchant(raw, payer_id)
    amounts = burst_amounts(6, 200, 1500)
    times = burst_times(raw["timestamp"].max(), 6, 90)
    fresh = unseen_devices(raw, payer_id, 6)
    usual = usual_device(raw, payer_id)
    db_path = tmp_path / "burst.db"

    new_rows = score_burst(
        raw,
        payer_id=payer_id,
        merchant_id=merchant_id,
        device_id=fresh,
        amounts=amounts,
        timestamps=times,
        log=True,
        db_path=db_path,
    )
    usual_rows = score_burst(
        raw,
        payer_id=payer_id,
        merchant_id=merchant_id,
        device_id=usual,
        amounts=amounts,
        timestamps=times,
        log=True,
        db_path=db_path,
    )

    fifth = new_rows[4]
    assert fifth["decision"] in {"review", "block"}
    assert any(rule["name"] == "BURST" for rule in fifth["rules_fired"])
    first_burst = next(row for row in new_rows if "BURST rule fired" in row["escalation"])
    assert first_burst["index"] <= 5
    for row in usual_rows:
        assert all(rule["name"] != "BURST" for rule in row["rules_fired"])

    logged = list_decisions(path=db_path)
    assert len(logged) == 12
    for row in logged:
        assert row["payment"]["demo"] == "demo"
