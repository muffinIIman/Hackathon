"""Feature-engineering correctness tests (Phase 3 acceptance).

Two guarantees proven here, per the brief and the user's spec:

1. **No leakage.** For any row, every feature value depends only on rows
   with `timestamp < row.timestamp`. Verified two ways:
     a. Mutating future rows does not change the current row's features.
     b. Truncating the data to strictly-past-plus-current reproduces the
        same features for the current row as the full data.

2. **Batch == online.** The vectorized batch path and the single-payment
   online path (`compute_online_features`) produce identical values for
   the same row.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import (
    FEATURE_COLUMNS,
    build_batch_features,
    compute_category_stats,
    compute_online_features,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    csv = config.RAW_TRANSACTIONS_CSV
    if not csv.exists():
        pytest.skip(f"{csv} not found; run `python -m src.generate_data` first.")
    df = pd.read_csv(csv, parse_dates=["timestamp"])
    # Use a modest slice sorted by time so the tests are fast but still exercise
    # multi-payer / multi-merchant history.
    df = df.sort_values("timestamp").reset_index(drop=True)
    # Take a contiguous window of ~25k rows from the middle of the period so there
    # is plenty of history both before and after any candidate row.
    lo = len(df) // 4
    hi = lo + 25_000
    return df.iloc[lo:hi].reset_index(drop=True)


@pytest.fixture(scope="module")
def category_stats(raw_df: pd.DataFrame) -> dict:
    """Shared category stats so batch and online use the SAME reference distribution."""
    return compute_category_stats(raw_df)


@pytest.fixture(scope="module")
def batch_features(raw_df: pd.DataFrame, category_stats: dict) -> pd.DataFrame:
    return build_batch_features(raw_df, category_stats=category_stats, verbose=False)


def _pick_row_with_history(raw_df: pd.DataFrame, min_payer_hist: int = 3, min_future: int = 5) -> int:
    """Return the index of a row that has at least `min_payer_hist` prior
    transactions from the same payer and at least `min_future` rows after it
    in the dataset (so there is something to leak from)."""
    for i in range(len(raw_df) // 2, len(raw_df) - min_future):
        row = raw_df.iloc[i]
        before = raw_df.iloc[:i]
        ph = before[(before["payer_id"] == row["payer_id"])]
        if len(ph) >= min_payer_hist:
            return i
    raise RuntimeError("could not find a suitable row for leakage tests")


# ---------------------------------------------------------------------------
# No-leakage: mutating future rows
# ---------------------------------------------------------------------------
def test_leakage_future_mutation_does_not_change_current_features(
    raw_df: pd.DataFrame, batch_features: pd.DataFrame, category_stats: dict
) -> None:
    idx = _pick_row_with_history(raw_df)
    row = raw_df.iloc[idx]
    expected = batch_features.iloc[idx][FEATURE_COLUMNS]

    # Mutate every row strictly after the chosen row: same payer_id, many
    # transactions in a tight window, outlier amounts, new devices, far locations.
    mutated = raw_df.copy()
    future_mask = mutated["timestamp"] > row["timestamp"]
    mutated.loc[future_mask, "payer_id"] = row["payer_id"]
    mutated.loc[future_mask, "amount_dzd"] = 999_999.0
    mutated.loc[future_mask, "device_id"] = "DEVICE_FROM_FUTURE"
    mutated.loc[future_mask, "merchant_id"] = "M_FROM_FUTURE"
    mutated.loc[future_mask, "tx_latitude"] = 0.0
    mutated.loc[future_mask, "tx_longitude"] = 0.0

    mutated_features = build_batch_features(
        mutated, category_stats=category_stats, verbose=False
    )
    actual = mutated_features.iloc[idx][FEATURE_COLUMNS]

    _assert_feature_rows_equal(actual, expected, context="future-mutation")


# ---------------------------------------------------------------------------
# No-leakage: truncating to past + current row reproduces the same features
# ---------------------------------------------------------------------------
def test_leakage_truncation_reproduces_current_features(
    raw_df: pd.DataFrame, batch_features: pd.DataFrame, category_stats: dict
) -> None:
    idx = _pick_row_with_history(raw_df)
    row = raw_df.iloc[idx]
    t = row["timestamp"]
    expected = batch_features.iloc[idx][FEATURE_COLUMNS]

    # Keep only rows strictly before t, plus the current row appended last.
    before = raw_df[raw_df["timestamp"] < t]
    truncated = pd.concat(
        [before, row.to_frame().T], ignore_index=True
    )
    # Re-type the appended row consistently.
    truncated["timestamp"] = pd.to_datetime(truncated["timestamp"])
    truncated["amount_dzd"] = pd.to_numeric(truncated["amount_dzd"])

    truncated_features = build_batch_features(
        truncated, category_stats=category_stats, verbose=False
    )
    actual = truncated_features.iloc[-1][FEATURE_COLUMNS]

    _assert_feature_rows_equal(actual, expected, context="truncation")


# ---------------------------------------------------------------------------
# Batch == online
# ---------------------------------------------------------------------------
def test_batch_matches_online(
    raw_df: pd.DataFrame, batch_features: pd.DataFrame, category_stats: dict
) -> None:
    idx = _pick_row_with_history(raw_df)
    row = raw_df.iloc[idx]
    t = row["timestamp"]
    expected = batch_features.iloc[idx][FEATURE_COLUMNS]

    # History: all rows strictly before t.
    history = raw_df[raw_df["timestamp"] < t].copy()
    payment = row.to_dict()
    # Ensure types align with what score_payment will receive.
    payment["timestamp"] = pd.Timestamp(payment["timestamp"])
    online = compute_online_features(payment, history, category_stats=category_stats)

    for col in FEATURE_COLUMNS:
        _assert_scalar_equal(online[col], expected[col], col=col, context="batch-vs-online")


# ---------------------------------------------------------------------------
# Feature list stability
# ---------------------------------------------------------------------------
def test_feature_columns_present_and_in_order(batch_features: pd.DataFrame) -> None:
    for c in FEATURE_COLUMNS:
        assert c in batch_features.columns, f"missing feature column: {c}"
    # Order of the first len(FEATURE_COLUMNS) columns matches.
    assert list(batch_features.columns[: len(FEATURE_COLUMNS)]) == FEATURE_COLUMNS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _assert_scalar_equal(a, b, *, col: str, context: str) -> None:
    """Loose equality that handles NaN on both sides and floating-point drift."""
    a_nan = _is_nan(a)
    b_nan = _is_nan(b)
    if a_nan and b_nan:
        return
    assert not (a_nan ^ b_nan), f"[{context}] {col}: one side NaN (a={a!r}, b={b!r})"
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        assert int(a) == int(b), f"[{context}] {col}: {a} != {b}"
        return
    # Float comparison with a relative tolerance to absorb float32/float64 drift.
    assert math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5), (
        f"[{context}] {col}: {a} != {b}"
    )


def _assert_feature_rows_equal(
    actual: pd.Series, expected: pd.Series, *, context: str
) -> None:
    for col in FEATURE_COLUMNS:
        _assert_scalar_equal(actual[col], expected[col], col=col, context=context)


def _is_nan(x) -> bool:
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False
