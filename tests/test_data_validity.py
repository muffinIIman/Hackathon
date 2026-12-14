"""Validity checks on the synthetic raw file.

About 2% of fraud rows are intentionally labelled ``is_fraud=0`` and keep a
``fraud_scenario`` ending in ``__label_noise``. That label noise stays. These
tests do not treat it as a data error, and the noisy rows still have to be
valid payments: a real merchant already registered on that date, a positive
amount, and a timestamp at least 5 seconds away from the same payer's other
payments.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.generate_data import CATEGORIES
from src.wilaya_data import WILAYA_CENTROIDS

# Generator jitter is Normal(0, 0.05°). One degree covers that with margin
# around the 58 wilaya centroids used to place every coordinate.
_COORD_MARGIN_DEG = 1.0
_LATS = [lat for lat, _lng in WILAYA_CENTROIDS.values()]
_LONS = [lng for _lat, lng in WILAYA_CENTROIDS.values()]
LAT_MIN, LAT_MAX = min(_LATS) - _COORD_MARGIN_DEG, max(_LATS) + _COORD_MARGIN_DEG
LON_MIN, LON_MAX = min(_LONS) - _COORD_MARGIN_DEG, max(_LONS) + _COORD_MARGIN_DEG


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    csv = config.RAW_TRANSACTIONS_CSV
    if not csv.exists():
        pytest.fail(f"{csv} not found; run `python -m src.generate_data` first.")
    return pd.read_csv(
        csv,
        parse_dates=["timestamp", "merchant_registration_date"],
    )


def test_no_payment_before_merchant_registration(raw_df: pd.DataFrame) -> None:
    bad = raw_df["timestamp"].dt.normalize() < raw_df["merchant_registration_date"].dt.normalize()
    n = int(bad.sum())
    assert n == 0, f"{n} payments are dated before the merchant registered"


def test_merchant_age_days_non_negative() -> None:
    path = config.PROCESSED_DIR / "features.pkl"
    if not path.exists():
        pytest.fail(f"{path} not found; run `python -m src.features` first.")
    age = pd.read_pickle(path)["merchant_age_days"]
    assert age.notna().all()
    assert (age >= 0).all()


def test_transaction_id_unique(raw_df: pd.DataFrame) -> None:
    assert raw_df["transaction_id"].is_unique


def test_amount_positive(raw_df: pd.DataFrame) -> None:
    assert (raw_df["amount_dzd"] > 0).all()


def test_coordinates_inside_algeria_box(raw_df: pd.DataFrame) -> None:
    lat_present = raw_df["tx_latitude"].notna()
    lon_present = raw_df["tx_longitude"].notna()
    one_sided = lat_present ^ lon_present
    assert not one_sided.any(), f"{int(one_sided.sum())} rows have only one coordinate"
    present = raw_df.loc[lat_present & lon_present]
    assert present["tx_latitude"].between(LAT_MIN, LAT_MAX).all()
    assert present["tx_longitude"].between(LON_MIN, LON_MAX).all()


def test_wilaya_names_are_in_reference_table(raw_df: pd.DataFrame) -> None:
    allowed = set(pd.read_csv(config.WILAYA_WEIGHTS_CSV)["wilaya"])
    assert set(raw_df["payer_home_wilaya"]).issubset(allowed)
    assert set(raw_df["merchant_wilaya"]).issubset(allowed)


def test_categories_are_known(raw_df: pd.DataFrame) -> None:
    assert set(raw_df["merchant_category"]).issubset(set(CATEGORIES))


def test_same_payer_payments_at_least_5_seconds_apart(raw_df: pd.DataFrame) -> None:
    ordered = raw_df.sort_values(["payer_id", "timestamp"], kind="mergesort")
    same_payer = ordered["payer_id"].eq(ordered["payer_id"].shift())
    gap_seconds = ordered["timestamp"].diff().dt.total_seconds()
    too_close = same_payer & (gap_seconds < 5)
    n = int(too_close.sum())
    assert n == 0, f"{n} same-payer pairs are under 5 seconds apart (including shared seconds)"


def test_label_noise_stays(raw_df: pd.DataFrame) -> None:
    """The 2% flip is deliberate: scenario kept, is_fraud set to 0."""
    noise = raw_df["fraud_scenario"].fillna("").str.endswith("__label_noise")
    assert noise.any(), "expected the intentional 2% label-noise rows"
    assert (raw_df.loc[noise, "is_fraud"] == 0).all()
