"""Every fraud scenario must show up in validation and in test.

Per-scenario recall on a 15-day window is noise if that window holds only a
handful of fraud rows. The bar here is 30 labelled fraud rows (is_fraud=1)
in each of days 61-75 and days 76-90. The generator aims higher (50, before
the 2% label flip) so this test has margin.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src import config

SCENARIOS = (
    "burst",
    "account_takeover",
    "mule_merchant",
    "tampered_qr",
    "night_high_amount",
    "social_engineering",
)
MIN_ROWS = 30


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    csv = config.RAW_TRANSACTIONS_CSV
    if not csv.exists():
        pytest.fail(f"{csv} not found; run `python -m src.generate_data` first.")
    return pd.read_csv(csv, parse_dates=["timestamp"])


def test_every_scenario_has_at_least_30_fraud_rows_in_val_and_test(raw_df: pd.DataFrame) -> None:
    start = pd.Timestamp(config.START_DATE)
    fraud = raw_df.loc[raw_df["is_fraud"] == 1].copy()
    fraud["scenario"] = (
        fraud["fraud_scenario"].fillna("").str.replace("__label_noise", "", regex=False)
    )
    day = ((fraud["timestamp"] - start).dt.days + 1).astype(int)
    windows = {
        "val": config.VAL_DAYS,
        "test": config.TEST_DAYS,
    }
    short: list[str] = []
    for scenario in SCENARIOS:
        in_scenario = fraud["scenario"] == scenario
        for name, (lo, hi) in windows.items():
            n = int((in_scenario & (day >= lo) & (day <= hi)).sum())
            if n < MIN_ROWS:
                short.append(f"{scenario} {name} (days {lo}-{hi}) has {n}")
    assert not short, "scenario cells below 30 labelled fraud rows: " + "; ".join(short)
