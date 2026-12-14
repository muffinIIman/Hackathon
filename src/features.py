"""Past-only behavioural features for QR transactions (Phase 3).

All features are strictly past-only: for each row with timestamp `t`, every
feature uses only rows with timestamp `< t`. The current payment itself and any
rows at `t` or later never contribute to its own features.

Two public entry points share the same mathematical definitions:

- `build_batch_features(df)`: vectorized computation over a whole DataFrame.
  Uses `groupby(...).rolling(..., closed='left')` for the velocity and
  merchant-new-payer features; no Python per-row loops.

- `compute_online_features(payment, history)`: computes features for a single
  new payment against the full history (used by `score_payment`). Produces the
  same values as the batch path for the equivalent row.

A pytest in `tests/test_features.py` proves both of these.

Run:
    python -m src.features
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.wilaya_data import WILAYA_CENTROIDS, haversine_km


# ---------------------------------------------------------------------------
# Canonical feature list (the order the model will see)
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = [
    # Velocity (past-only)
    "payer_cnt_10min",
    "payer_cnt_1h",
    "payer_cnt_24h",
    "payer_amt_sum_1h",
    "secs_since_prev_payer_tx",
    "payer_distinct_devices_24h",
    # Device
    "is_new_device_for_payer",
    "device_id_is_missing",
    # device_os_is_missing dropped: identical signal to device_id_is_missing
    # (the generator and all real-world ingestion drop both together).
    # Amount
    "amount_over_payer_median",
    "amount_zscore_within_category",
    # Location
    "distance_from_home_km",
    "wilaya_mismatch",
    "location_is_missing",
    # Merchant
    "merchant_age_days",
    "merchant_new_payers_24h",
    "is_new_merchant_for_payer",
    # Time
    "hour",
    "is_night",
    "day_of_week",
    "hour_deviation_from_payer_usual",
]

# Night window per the brief: 01:00-05:00 inclusive-exclusive (hours 1-4).
NIGHT_HOURS = {1, 2, 3, 4}


# ---------------------------------------------------------------------------
# Category stats (for amount_zscore_within_category)
# ---------------------------------------------------------------------------
def compute_category_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return {category: {'mean': ..., 'std': ...}} for `amount_dzd`.

    Pass the TRAINING-period slice of the data when computing these; the result
    must then be reused for validation and test rows (no train/test contamination).
    """
    grp = df.groupby("merchant_category")["amount_dzd"].agg(["mean", "std"])
    out: dict[str, dict[str, float]] = {}
    for cat, row in grp.iterrows():
        mean = float(row["mean"])
        std = float(row["std"]) if row["std"] and not np.isnan(row["std"]) else 1.0
        out[cat] = {"mean": mean, "std": max(std, 1e-6)}
    return out


def _apply_category_zscore(
    amounts: np.ndarray,
    categories: np.ndarray,
    stats: dict[str, dict[str, float]],
) -> np.ndarray:
    """Vectorized z-score of `amounts` using per-category mean/std from `stats`."""
    # Build aligned mean/std arrays via a vectorized lookup.
    mean_map = {k: v["mean"] for k, v in stats.items()}
    std_map = {k: v["std"] for k, v in stats.items()}
    mean_arr = np.array([mean_map.get(c, np.nan) for c in categories], dtype=np.float64)
    std_arr = np.array([std_map.get(c, np.nan) for c in categories], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (amounts - mean_arr) / std_arr
    return z


# ---------------------------------------------------------------------------
# Vectorized helpers (batch path)
# ---------------------------------------------------------------------------
def _vectorized_rolling(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    value_col: str,
    window: str,
    agg: str,
    closed: str = "left",
) -> np.ndarray:
    """Time-based per-group rolling. Returns a numpy array aligned with df's row order.

    No Python per-row loops; uses pandas' C-level groupby+rolling.
    `closed='left'` excludes the current row, so every output is strictly past-only.
    """
    pos = np.arange(len(df), dtype=np.int64)
    sub = df[[group_col, time_col, value_col]].assign(_pos=pos)
    sub = sub.sort_values([group_col, time_col], kind="mergesort")
    sorted_pos = sub["_pos"].to_numpy()

    indexed = sub.set_index(time_col)
    grouped = (
        indexed.groupby(group_col, sort=False, group_keys=False)[value_col]
        .rolling(window, closed=closed)
    )
    if agg == "count":
        rolled_series = grouped.count()
    elif agg == "sum":
        rolled_series = grouped.sum()
    else:
        raise ValueError(f"Unknown agg: {agg}")

    # Result is in sort order; scatter to original positions.
    rolled_vals = rolled_series.to_numpy()
    assert len(rolled_vals) == len(df), (
        f"rolling length mismatch: {len(rolled_vals)} vs {len(df)}"
    )
    out = np.empty(len(df), dtype=rolled_vals.dtype)
    out[sorted_pos] = rolled_vals
    return out


def _haversine_km_vec(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized great-circle distance in km; NaN inputs propagate to NaN."""
    R = 6371.0
    lat1r = np.radians(lat1)
    lat2r = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlam / 2.0) ** 2
    # Clip to [0, 1] to avoid sqrt of tiny negatives from floating-point error.
    return 2.0 * R * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Batch path
# ---------------------------------------------------------------------------
def build_batch_features(
    df: pd.DataFrame,
    *,
    category_stats: dict[str, dict[str, float]] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute all features in batch. Returns a DataFrame aligned with df.index.

    If `category_stats` is None, stats are computed from `df` itself — this is
    only safe when `df` is the training-period slice. Downstream code should
    always pass explicit stats fitted on the training period so val/test use
    the same reference distribution.

    Columns: FEATURE_COLUMNS plus `transaction_id`, `timestamp`, `payer_id`,
    `is_fraud`, `fraud_scenario` (for downstream convenience).
    """
    df = df.copy()
    # Ensure types.
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["merchant_registration_date"] = pd.to_datetime(
        df["merchant_registration_date"], errors="coerce"
    )

    t_start = time.perf_counter()

    # --- Velocity (past-only via closed='left') -----------------------------
    # Note: pandas rolling.count()/.sum() on an empty window can return NaN;
    # logically "no prior events" means count=0 / sum=0. Fill NaN with 0 so
    # the batch path matches the online path.
    t0 = time.perf_counter()
    cnt_10min = np.nan_to_num(
        _vectorized_rolling(df, "payer_id", "timestamp", "amount_dzd", "10min", "count"), nan=0.0
    )
    cnt_1h = np.nan_to_num(
        _vectorized_rolling(df, "payer_id", "timestamp", "amount_dzd", "1h", "count"), nan=0.0
    )
    cnt_24h = np.nan_to_num(
        _vectorized_rolling(df, "payer_id", "timestamp", "amount_dzd", "24h", "count"), nan=0.0
    )
    amt_sum_1h = np.nan_to_num(
        _vectorized_rolling(df, "payer_id", "timestamp", "amount_dzd", "1h", "sum"), nan=0.0
    )
    if verbose:
        print(f"  velocity (4 rolling windows): {time.perf_counter() - t0:.2f}s")

    # --- secs_since_prev_payer_tx ------------------------------------------
    t0 = time.perf_counter()
    pos = np.arange(len(df), dtype=np.int64)
    sub_t = df[["payer_id", "timestamp"]].assign(_pos=pos).sort_values(
        ["payer_id", "timestamp"], kind="mergesort"
    )
    prev_ts = sub_t.groupby("payer_id", sort=False)["timestamp"].shift(1)
    secs = (sub_t["timestamp"] - prev_ts).dt.total_seconds().to_numpy()
    secs_since_prev = np.full(len(df), np.nan, dtype=np.float64)
    secs_since_prev[sub_t["_pos"].to_numpy()] = secs
    if verbose:
        print(f"  secs_since_prev_payer_tx    : {time.perf_counter() - t0:.2f}s")

    # --- payer_distinct_devices_24h ----------------------------------------
    t0 = time.perf_counter()
    dev_codes, _ = pd.factorize(df["device_id"])  # NaN -> -1
    sub_dd = df[["payer_id", "timestamp"]].assign(_pos=pos, _dev=dev_codes).sort_values(
        ["payer_id", "timestamp"], kind="mergesort"
    )

    def _nunique_nonneg(arr: np.ndarray) -> float:
        a = arr[arr >= 0]
        if len(a) == 0:
            return 0.0
        return float(len(np.unique(a)))

    indexed_dd = sub_dd.set_index("timestamp")
    rolled_dd = (
        indexed_dd.groupby("payer_id", sort=False, group_keys=False)["_dev"]
        .rolling("24h", closed="left")
        .apply(_nunique_nonneg, raw=True)
        .to_numpy()
    )
    distinct_devices_24h = np.full(len(df), 0.0, dtype=np.float64)
    distinct_devices_24h[sub_dd["_pos"].to_numpy()] = np.nan_to_num(rolled_dd, nan=0.0)
    if verbose:
        print(f"  payer_distinct_devices_24h  : {time.perf_counter() - t0:.2f}s")

    # --- Device -------------------------------------------------------------
    t0 = time.perf_counter()
    # is_new_device_for_payer: first (payer_id, device_id) occurrence within payer history.
    pos = np.arange(len(df), dtype=np.int64)
    sub = df[["payer_id", "device_id", "timestamp"]].assign(_pos=pos).sort_values(
        ["payer_id", "timestamp"], kind="mergesort"
    )
    cc = sub.groupby(["payer_id", "device_id"], dropna=False, sort=False).cumcount().to_numpy()
    is_new_device_sorted = np.where(cc == 0, 1.0, 0.0)
    # If device_id is missing, we can't know → NaN (XGBoost handles natively).
    is_new_device_sorted[sub["device_id"].isna().to_numpy()] = np.nan
    is_new_device = np.empty(len(df), dtype=np.float64)
    is_new_device[sub["_pos"].to_numpy()] = is_new_device_sorted

    device_id_missing = df["device_id"].isna().astype("int8").to_numpy()
    if verbose:
        print(f"  device                      : {time.perf_counter() - t0:.2f}s")

    # --- Amount: expanding median (shifted by 1) within each payer ---------
    t0 = time.perf_counter()
    sub_a = df[["payer_id", "amount_dzd", "timestamp"]].assign(_pos=pos).sort_values(
        ["payer_id", "timestamp"], kind="mergesort"
    )
    median_before = (
        sub_a.groupby("payer_id", sort=False, group_keys=False)["amount_dzd"]
        .transform(lambda s: s.expanding().median().shift(1))
        .to_numpy()
    )
    amt_sorted = sub_a["amount_dzd"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_sorted = np.where(
            np.isfinite(median_before) & (median_before > 0),
            amt_sorted / median_before,
            np.nan,
        )
    amount_over_median = np.empty(len(df), dtype=np.float64)
    amount_over_median[sub_a["_pos"].to_numpy()] = ratio_sorted

    # amount_zscore_within_category: uses train-fit stats if provided, otherwise
    # falls back to stats of `df` (emit a warning so callers know the risk).
    if category_stats is None:
        category_stats = compute_category_stats(df)
        if verbose:
            print(
                "  [warn] category_stats not provided; computing from df (train/test leak risk)"
            )
    amount_zscore = _apply_category_zscore(
        df["amount_dzd"].to_numpy(dtype=np.float64),
        df["merchant_category"].to_numpy(),
        category_stats,
    )
    if verbose:
        print(f"  amount features (2)         : {time.perf_counter() - t0:.2f}s")

    # --- Location -----------------------------------------------------------
    t0 = time.perf_counter()
    home_lat = df["payer_home_wilaya"].map(lambda w: WILAYA_CENTROIDS.get(w, (np.nan, np.nan))[0]).to_numpy(dtype=float)
    home_lon = df["payer_home_wilaya"].map(lambda w: WILAYA_CENTROIDS.get(w, (np.nan, np.nan))[1]).to_numpy(dtype=float)
    tx_lat = df["tx_latitude"].to_numpy(dtype=float)
    tx_lon = df["tx_longitude"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        distance = _haversine_km_vec(home_lat, home_lon, tx_lat, tx_lon)
    # Nan inputs → nan distance.
    nan_mask = np.isnan(tx_lat) | np.isnan(tx_lon) | np.isnan(home_lat) | np.isnan(home_lon)
    distance[nan_mask] = np.nan
    wilaya_mismatch = (df["payer_home_wilaya"] != df["merchant_wilaya"]).astype("int8").to_numpy()
    location_missing = (df["tx_latitude"].isna() | df["tx_longitude"].isna()).astype("int8").to_numpy()
    if verbose:
        print(f"  location                    : {time.perf_counter() - t0:.2f}s")

    # --- Merchant age + merchant_new_payers_24h + is_new_merchant_for_payer -
    t0 = time.perf_counter()
    merchant_age = (df["timestamp"].dt.normalize() - df["merchant_registration_date"].dt.normalize()).dt.days
    merchant_age = merchant_age.clip(lower=0).to_numpy(dtype="float64")

    # merchant_new_payers_24h: count of first-occurrence (merchant, payer) events
    # in the last 24h strictly before current row, per merchant.
    sub_m = df[["merchant_id", "payer_id", "timestamp"]].assign(_pos=pos).sort_values(
        ["merchant_id", "timestamp"], kind="mergesort"
    )
    # Flag first occurrence of (merchant_id, payer_id) in this merchant-sorted frame.
    cc_mp = sub_m.groupby(["merchant_id", "payer_id"], sort=False).cumcount().to_numpy()
    sub_m["_first_mp"] = (cc_mp == 0).astype(np.int64)
    rolled_mp = np.nan_to_num(
        _vectorized_rolling(sub_m, "merchant_id", "timestamp", "_first_mp", "24h", "sum"),
        nan=0.0,
    )
    # rolled_mp returned in sub_m-original order; but sub_m was constructed from df via
    # positions, so we re-scatter by _pos. However, _vectorized_rolling scatters based
    # on the DataFrame it receives — i.e. sub_m's row order. We need sub_m indexed 0..N-1
    # to get back to df order via _pos.
    sub_m_reset = sub_m.reset_index(drop=True)
    # _vectorized_rolling re-sorts internally; its output is aligned with sub_m_reset row order.
    # sub_m_reset row i corresponds to df row sub_m_reset.iloc[i]['_pos'].
    merchant_new_payers_24h = np.empty(len(df), dtype=np.float64)
    merchant_new_payers_24h[sub_m_reset["_pos"].to_numpy()] = rolled_mp

    # is_new_merchant_for_payer (per-payer cumcount of merchant_id).
    sub_pm = df[["payer_id", "merchant_id", "timestamp"]].assign(_pos=pos).sort_values(
        ["payer_id", "timestamp"], kind="mergesort"
    )
    cc_pm = sub_pm.groupby(["payer_id", "merchant_id"], sort=False).cumcount().to_numpy()
    is_new_merchant_sorted = (cc_pm == 0).astype(np.int8)
    is_new_merchant = np.empty(len(df), dtype=np.int8)
    is_new_merchant[sub_pm["_pos"].to_numpy()] = is_new_merchant_sorted
    if verbose:
        print(f"  merchant                    : {time.perf_counter() - t0:.2f}s")

    # --- Time ---------------------------------------------------------------
    t0 = time.perf_counter()
    hour = df["timestamp"].dt.hour.to_numpy(dtype="int8")
    is_night = np.isin(hour, list(NIGHT_HOURS)).astype("int8")
    day_of_week = df["timestamp"].dt.dayofweek.to_numpy(dtype="int8")

    # hour_deviation_from_payer_usual: expanding mean of hour per payer (shifted
    # by 1), then circular distance |cur - usual|_{mod 24}.
    sub_h = df[["payer_id", "timestamp"]].assign(_pos=pos, _hour=hour.astype(np.float64)).sort_values(
        ["payer_id", "timestamp"], kind="mergesort"
    )
    usual_hour = (
        sub_h.groupby("payer_id", sort=False, group_keys=False)["_hour"]
        .transform(lambda s: s.expanding().mean().shift(1))
        .to_numpy()
    )
    cur_hour = sub_h["_hour"].to_numpy()
    diff = np.abs(cur_hour - usual_hour)
    circ = np.minimum(diff, 24.0 - diff)
    hour_dev_full = np.full(len(df), np.nan, dtype=np.float64)
    hour_dev_full[sub_h["_pos"].to_numpy()] = circ
    if verbose:
        print(f"  time features (4)           : {time.perf_counter() - t0:.2f}s")

    # --- Assemble -----------------------------------------------------------
    out = pd.DataFrame(
        {
            "payer_cnt_10min": cnt_10min.astype(np.float32),
            "payer_cnt_1h": cnt_1h.astype(np.float32),
            "payer_cnt_24h": cnt_24h.astype(np.float32),
            "payer_amt_sum_1h": amt_sum_1h.astype(np.float32),
            "secs_since_prev_payer_tx": secs_since_prev.astype(np.float32),
            "payer_distinct_devices_24h": distinct_devices_24h.astype(np.float32),
            "is_new_device_for_payer": is_new_device.astype(np.float32),
            "device_id_is_missing": device_id_missing.astype(np.int8),
            "amount_over_payer_median": amount_over_median.astype(np.float32),
            "amount_zscore_within_category": amount_zscore.astype(np.float32),
            "distance_from_home_km": distance.astype(np.float32),
            "wilaya_mismatch": wilaya_mismatch.astype(np.int8),
            "location_is_missing": location_missing.astype(np.int8),
            "merchant_age_days": merchant_age.astype(np.float32),
            "merchant_new_payers_24h": merchant_new_payers_24h.astype(np.float32),
            "is_new_merchant_for_payer": is_new_merchant.astype(np.int8),
            "hour": hour.astype(np.int8),
            "is_night": is_night.astype(np.int8),
            "day_of_week": day_of_week.astype(np.int8),
            "hour_deviation_from_payer_usual": hour_dev_full.astype(np.float32),
        },
        index=df.index,
    )

    # Carry label + id columns for downstream convenience.
    for carry in ("transaction_id", "timestamp", "payer_id", "merchant_id",
                  "is_fraud", "fraud_scenario"):
        if carry in df.columns:
            out[carry] = df[carry].to_numpy()

    if verbose:
        print(f"  TOTAL                       : {time.perf_counter() - t_start:.2f}s")

    return out


# ---------------------------------------------------------------------------
# Online path (one new payment against a history DataFrame)
# ---------------------------------------------------------------------------
def compute_online_features(
    payment: dict[str, Any],
    history: pd.DataFrame,
    *,
    category_stats: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute features for a single new payment against `history`.

    `history` MUST have the same schema as the raw transactions table and MUST
    NOT include the current payment (or any row with timestamp >= payment['timestamp']).
    This function additionally filters strictly past rows to be defensive.

    `category_stats` is required to compute `amount_zscore_within_category`
    correctly. Pass the stats fitted on the training period; if None, the
    z-score falls back to a crude pooled estimate over `history`.

    The returned dict has exactly `FEATURE_COLUMNS` keys. Values match the
    batch computation (see `tests/test_features.py`).
    """
    t = pd.Timestamp(payment["timestamp"])
    pid = payment["payer_id"]
    mid = payment["merchant_id"]
    amt = float(payment["amount_dzd"])

    # Defensive filter: strictly past rows only.
    past = history[history["timestamp"] < t]
    past_payer = past[past["payer_id"] == pid]
    past_merchant = past[past["merchant_id"] == mid]

    one_h = pd.Timedelta("1h")
    ten_m = pd.Timedelta("10min")
    one_d = pd.Timedelta("24h")

    # --- Velocity ---
    payer_ts = past_payer["timestamp"]
    cnt_10min = float(((payer_ts >= t - ten_m) & (payer_ts < t)).sum())
    cnt_1h = float(((payer_ts >= t - one_h) & (payer_ts < t)).sum())
    cnt_24h = float(((payer_ts >= t - one_d) & (payer_ts < t)).sum())
    amt_sum_1h = float(past_payer.loc[(payer_ts >= t - one_h) & (payer_ts < t), "amount_dzd"].sum())

    # secs_since_prev_payer_tx
    if len(past_payer) == 0:
        secs_since_prev_payer_tx = float("nan")
    else:
        prev_ts = past_payer["timestamp"].max()
        secs_since_prev_payer_tx = float((t - prev_ts).total_seconds())

    # payer_distinct_devices_24h
    window_p = past_payer[past_payer["timestamp"] >= t - one_d]
    devs_in_window = window_p["device_id"].dropna().astype(str)
    payer_distinct_devices_24h = float(devs_in_window.nunique())

    # --- Device ---
    device = payment.get("device_id")
    device_id_missing = int(pd.isna(device))
    if pd.isna(device):
        is_new_device = float("nan")
    else:
        seen_devices = set(past_payer["device_id"].dropna().astype(str))
        is_new_device = float(0.0 if str(device) in seen_devices else 1.0)

    # --- Amount over payer median ---
    if len(past_payer) == 0:
        amount_over_median = float("nan")
    else:
        median = float(past_payer["amount_dzd"].median())
        amount_over_median = float(amt / median) if median > 0 else float("nan")

    # --- Amount z-score within category (train-fit stats) ---
    cat = payment["merchant_category"]
    if category_stats is not None and cat in category_stats:
        cat_mean = category_stats[cat]["mean"]
        cat_std = category_stats[cat]["std"]
    else:
        # Fallback: pooled stats across history for this category (only used if
        # caller forgot to pass stats; emit nothing so tests stay quiet).
        same_cat = history[history["merchant_category"] == cat]
        if len(same_cat) < 2:
            cat_mean, cat_std = float("nan"), float("nan")
        else:
            cat_mean = float(same_cat["amount_dzd"].mean())
            cat_std = max(float(same_cat["amount_dzd"].std()), 1e-6)
    if np.isnan(cat_mean) or np.isnan(cat_std) or cat_std == 0:
        amount_zscore_within_category = float("nan")
    else:
        amount_zscore_within_category = float((amt - cat_mean) / cat_std)

    # --- Location ---
    home_lat, home_lon = WILAYA_CENTROIDS.get(
        payment["payer_home_wilaya"], (float("nan"), float("nan"))
    )
    tx_lat = payment.get("tx_latitude")
    tx_lon = payment.get("tx_longitude")
    if any(pd.isna(x) for x in (tx_lat, tx_lon, home_lat, home_lon)):
        distance = float("nan")
    else:
        distance = float(haversine_km(home_lat, home_lon, float(tx_lat), float(tx_lon)))
    wilaya_mismatch = int(payment["payer_home_wilaya"] != payment["merchant_wilaya"])
    location_missing = int(pd.isna(tx_lat) or pd.isna(tx_lon))

    # --- Merchant ---
    reg = payment.get("merchant_registration_date")
    reg_ts = pd.Timestamp(reg) if reg is not None and not pd.isna(reg) else None
    if reg_ts is None:
        merchant_age_days = float("nan")
    else:
        merchant_age_days = float(max(0, (t.normalize() - reg_ts.normalize()).days))

    # merchant_new_payers_24h: distinct payers at this merchant whose first-ever
    # occurrence at this merchant is in [t-24h, t).
    window_m = past_merchant[past_merchant["timestamp"] >= t - one_d]
    older_m = past_merchant[past_merchant["timestamp"] < t - one_d]
    earlier_payers = set(older_m["payer_id"])
    window_payers = set(window_m["payer_id"])
    merchant_new_payers_24h = float(len(window_payers - earlier_payers))

    is_new_merchant_for_payer = int(mid not in set(past_payer["merchant_id"]))

    # --- Time ---
    hour = int(t.hour)
    is_night = int(hour in NIGHT_HOURS)
    day_of_week = int(t.dayofweek)

    # hour_deviation_from_payer_usual
    if len(past_payer) == 0:
        hour_deviation_from_payer_usual = float("nan")
    else:
        usual_hour = float(past_payer["timestamp"].dt.hour.mean())
        diff = abs(float(hour) - usual_hour)
        hour_deviation_from_payer_usual = float(min(diff, 24.0 - diff))

    return {
        "payer_cnt_10min": cnt_10min,
        "payer_cnt_1h": cnt_1h,
        "payer_cnt_24h": cnt_24h,
        "payer_amt_sum_1h": amt_sum_1h,
        "secs_since_prev_payer_tx": secs_since_prev_payer_tx,
        "payer_distinct_devices_24h": payer_distinct_devices_24h,
        "is_new_device_for_payer": is_new_device,
        "device_id_is_missing": device_id_missing,
        "amount_over_payer_median": amount_over_median,
        "amount_zscore_within_category": amount_zscore_within_category,
        "distance_from_home_km": distance,
        "wilaya_mismatch": wilaya_mismatch,
        "location_is_missing": location_missing,
        "merchant_age_days": merchant_age_days,
        "merchant_new_payers_24h": merchant_new_payers_24h,
        "is_new_merchant_for_payer": is_new_merchant_for_payer,
        "hour": hour,
        "is_night": is_night,
        "day_of_week": day_of_week,
        "hour_deviation_from_payer_usual": hour_deviation_from_payer_usual,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def _print_sanity_table(feat: pd.DataFrame) -> None:
    print("\n--- Per-feature mean: fraud vs legit (quick sanity check) ---")
    legit_mean = feat.loc[feat["is_fraud"] == 0, FEATURE_COLUMNS].mean(numeric_only=True)
    fraud_mean = feat.loc[feat["is_fraud"] == 1, FEATURE_COLUMNS].mean(numeric_only=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = fraud_mean / legit_mean.replace(0, np.nan)
    tbl = pd.DataFrame({
        "legit_mean": legit_mean,
        "fraud_mean": fraud_mean,
        "ratio_fraud_over_legit": ratio,
    })
    tbl.index.name = "feature"
    # Format numerically.
    with pd.option_context("display.float_format", lambda v: f"{v:>12.4f}"):
        print(tbl.to_string())


def _day_of_period(ts: pd.Series, start_dt: pd.Timestamp) -> pd.Series:
    return ((ts - start_dt).dt.days + 1).astype(int)


def main() -> None:
    import json
    from src.single_feature_eval import evaluate_single_features, print_single_feature_table

    config.ensure_dirs()
    print(f"Loading {config.RAW_TRANSACTIONS_CSV} ...")
    df = pd.read_csv(config.RAW_TRANSACTIONS_CSV, parse_dates=["timestamp"])
    print(f"Loaded {len(df):,} rows.")

    # --- Train-period mask + category stats (no leakage into val/test) ------
    start_dt = pd.Timestamp(config.START_DATE)
    day = _day_of_period(df["timestamp"], start_dt)
    train_mask = (day >= config.TRAIN_DAYS[0]) & (day <= config.TRAIN_DAYS[1])
    print(f"Training rows (days {config.TRAIN_DAYS[0]}-{config.TRAIN_DAYS[1]}): {int(train_mask.sum()):,}")

    category_stats = compute_category_stats(df.loc[train_mask])
    stats_path = config.PROCESSED_DIR / "category_stats.pkl"
    with open(stats_path, "wb") as f:
        import pickle
        pickle.dump(category_stats, f)
    print(f"Saved train-period category stats to: {stats_path}")

    # --- 1. 10% sample first ------------------------------------------------
    print(f"\n[dev] Building features on a 10% sample (n={len(df)//10:,}) ...")
    sample = df.sample(frac=0.10, random_state=config.SEED).sort_values("timestamp").reset_index(drop=True)
    t0 = time.perf_counter()
    _ = build_batch_features(sample, category_stats=category_stats, verbose=True)
    print(f"[dev] 10% sample total elapsed: {time.perf_counter() - t0:.2f}s")

    # --- 2. Full dataset ----------------------------------------------------
    print(f"\n[full] Building features on the full dataset (n={len(df):,}) ...")
    t0 = time.perf_counter()
    feat = build_batch_features(df, category_stats=category_stats, verbose=True)
    print(f"[full] total elapsed: {time.perf_counter() - t0:.2f}s")

    # --- 3. Save ------------------------------------------------------------
    out_path = config.PROCESSED_DIR / "features.pkl"
    feat.to_pickle(out_path)
    print(f"\nSaved features to: {out_path}  ({out_path.stat().st_size / 1_048_576:.1f} MB)")

    print("\n--- FEATURE_COLUMNS ---")
    for c in FEATURE_COLUMNS:
        print(f"  - {c}")

    _print_sanity_table(feat)

    # --- 4. Single-feature precision/recall analysis on TRAIN only ----------
    train_feat = feat.loc[train_mask.to_numpy()]
    results = evaluate_single_features(train_feat, FEATURE_COLUMNS)
    print_single_feature_table(results)
    with open(config.PROCESSED_DIR / "single_feature_eval.json", "w") as f:
        json.dump(results, f, indent=2, default=float)


if __name__ == "__main__":
    main()
