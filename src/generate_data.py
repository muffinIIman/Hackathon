"""Synthetic QR-payment transaction generator (Phase 1 of the brief).

Produces `data/raw/transactions.csv` with ~500k rows over 90 days, ~0.8% fraud
across 6 scenarios plus legitimate look-alikes, informative missingness, and 2%
label noise. Every payment goes to a merchant already registered on that date,
and two payments by the same payer are at least 5 seconds apart. The 2% label
noise (fraud rows flipped to is_fraud=0) is intentional and is kept.

All settings are seeded (``src.config.SEED``) so the run is reproducible.
Calibration sources are cited in ``data/reference/calibration.md`` and
``data/reference/wilaya_weights.csv``.

Everything the dataset contains is SYNTHETIC. Nothing here should be presented
as real customer data or as statistically representative of Algeria.

Run:
    python -m src.generate_data
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.wilaya_data import WILAYA_CENTROIDS


# ---------------------------------------------------------------------------
# Merchant categories: shares of the merchant pool + log-normal amount params.
# Trade/retail dominates (calibration: trade = 47.91% of businesses).
# Amount params chosen to give an overall median ~700 DZD / mean ~900 DZD for
# everyday categories, with a long tail in electronics/clothing (~8-13k DZD).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CategorySpec:
    share: float            # share of the 400 merchants in this category
    amount_mu: float        # log-normal mean of log(amount)
    amount_sigma: float     # log-normal std of log(amount)
    typical_tx_weight: float  # relative likelihood of being chosen as a tx target


CATEGORIES: dict[str, CategorySpec] = {
    "grocery":          CategorySpec(0.28, math.log(500),  0.70, 1.30),
    "mobile_top_up":    CategorySpec(0.15, math.log(500),  0.45, 1.40),
    "cafe_restaurant":  CategorySpec(0.15, math.log(700),  0.60, 1.20),
    "pharmacy":         CategorySpec(0.10, math.log(800),  0.55, 0.80),
    "fuel_station":     CategorySpec(0.10, math.log(2_000), 0.50, 0.70),
    "clothing":         CategorySpec(0.09, math.log(3_000), 0.90, 0.40),
    "e_commerce":       CategorySpec(0.08, math.log(1_500), 0.90, 0.50),
    "electronics":      CategorySpec(0.05, math.log(5_000), 1.10, 0.20),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _load_wilaya_weights() -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(config.WILAYA_WEIGHTS_CSV)
    names = df["wilaya"].to_numpy()
    weights = df["share_of_registered_businesses_pct"].to_numpy(dtype=float)
    weights = weights / weights.sum()
    # Sanity: every wilaya must have a centroid.
    missing = [w for w in names if w not in WILAYA_CENTROIDS]
    if missing:
        raise RuntimeError(f"Missing centroid for wilayas: {missing}")
    return names, weights


def _jittered_coords(
    rng: np.random.Generator,
    wilaya: str,
    scale_deg: float = 0.05,
) -> tuple[float, float]:
    lat, lng = WILAYA_CENTROIDS[wilaya]
    return (
        float(lat + rng.normal(0.0, scale_deg)),
        float(lng + rng.normal(0.0, scale_deg)),
    )


def _day_activity_multiplier(day: int, start_dt: datetime) -> float:
    """Volume multiplier for a given day-of-period (1..N_DAYS)."""
    mult = 1.0
    # Linear trend from 1.0 on day 1 to TREND_END_MULTIPLIER on the last day.
    frac = (day - 1) / max(1, config.N_DAYS - 1)
    mult *= 1.0 + frac * (config.TREND_END_MULTIPLIER - 1.0)
    # Ramadan/Eid-style uplift window.
    lo, hi = config.UPLIFT_DAYS
    if lo <= day <= hi:
        mult *= config.UPLIFT_MULTIPLIER
    # Weekday effect: Friday is quieter (weekday == 4 in Python's Mon=0 convention).
    dt = start_dt + timedelta(days=day - 1)
    if dt.weekday() == 4:
        mult *= config.FRIDAY_MULTIPLIER
    # Month-start spike (first 3 days of each real calendar month).
    if dt.day <= 3:
        mult *= config.MONTH_START_MULTIPLIER
    return mult


def _sample_hour(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample hours-of-day with midday + evening peaks and a 01-05 lull."""
    # Hourly intensities, roughly: lull 00-05, ramp 06-11, peak 12-14, dip, peak 18-21, taper 22-23.
    hourly = np.array(
        [0.4, 0.3, 0.2, 0.2, 0.2, 0.3,   # 0-5
         0.6, 1.0, 1.4, 1.8, 2.0, 2.2,   # 6-11
         2.6, 2.4, 2.0, 1.8, 1.8, 2.0,   # 12-17
         2.4, 2.4, 2.0, 1.4, 1.0, 0.6],  # 18-23
        dtype=float,
    )
    p = hourly / hourly.sum()
    return rng.choice(24, size=n, p=p)


# ---------------------------------------------------------------------------
# Population generation
# ---------------------------------------------------------------------------
def _generate_payers(
    rng: np.random.Generator,
    wilaya_names: np.ndarray,
    wilaya_weights: np.ndarray,
) -> pd.DataFrame:
    n = config.N_PAYERS
    payer_ids = np.array([f"P{idx:06d}" for idx in range(n)])
    home_wilaya = rng.choice(wilaya_names, size=n, p=wilaya_weights)
    # Account age at start of the period: median ~500 days, long tail.
    account_age_days = rng.integers(low=30, high=3_000, size=n)
    # Per-payer typical log-amount centre (adds personal variance on top of category).
    personal_log_bias = rng.normal(0.0, 0.25, size=n)
    # Per-payer base daily rate (mean ≈ 0.4 tx/day → ~430k over 12_000 payers × 90 days).
    base_lambda = rng.gamma(shape=2.0, scale=0.2, size=n)
    # Each payer has 1 or 2 usual devices (10% have 2).
    n_devices = np.where(rng.random(n) < 0.10, 2, 1)
    # Devices get stable ids; store as a small list per payer.
    # OS mix: Android dominates in the region.
    os_choices = rng.choice(["Android", "iOS"], size=n, p=[0.85, 0.15])
    return pd.DataFrame(
        {
            "payer_id": payer_ids,
            "payer_home_wilaya": home_wilaya,
            "payer_account_age_days": account_age_days,
            "_personal_log_bias": personal_log_bias,
            "_base_lambda": base_lambda,
            "_n_devices": n_devices,
            "_primary_os": os_choices,
        }
    )


def _assign_devices(
    rng: np.random.Generator,
    payers: pd.DataFrame,
) -> dict[str, list[tuple[str, str]]]:
    """Return {payer_id: [(device_id, device_os), ...]} for usual devices."""
    out: dict[str, list[tuple[str, str]]] = {}
    for _, row in payers.iterrows():
        n = int(row["_n_devices"])
        primary_os = row["_primary_os"]
        devs: list[tuple[str, str]] = []
        for k in range(n):
            did = f"D{rng.integers(10**11, 10**12):012d}"
            # If the payer has 2 devices, the secondary has a 25% chance of a different OS.
            if k == 0 or rng.random() > 0.25:
                dos = primary_os
            else:
                dos = "iOS" if primary_os == "Android" else "Android"
            devs.append((did, dos))
        out[row["payer_id"]] = devs
    return out


def _generate_merchants(
    rng: np.random.Generator,
    wilaya_names: np.ndarray,
    wilaya_weights: np.ndarray,
    start_dt: datetime,
    payer_wilayas: np.ndarray | None = None,
) -> pd.DataFrame:
    """Produce N_MERCHANTS merchants, guaranteeing at least
    ``config.MIN_MERCHANTS_PER_PAYER_WILAYA`` merchants in every wilaya that
    appears in ``payer_wilayas``. Remaining merchants are drawn by ONS weights.
    """
    n = config.N_MERCHANTS
    # Category assignment via a weighted multinomial.
    cat_names = list(CATEGORIES.keys())
    cat_probs = np.array([CATEGORIES[c].share for c in cat_names], dtype=float)
    cat_probs = cat_probs / cat_probs.sum()
    cats = rng.choice(cat_names, size=n, p=cat_probs)

    # Step 1: guarantee a local-merchant pool for every wilaya with payers.
    reserved: list[str] = []
    if payer_wilayas is not None:
        unique_payer_wilayas = sorted(set(payer_wilayas))
        per_wilaya = config.MIN_MERCHANTS_PER_PAYER_WILAYA
        reserved_total = per_wilaya * len(unique_payer_wilayas)
        if reserved_total > n - 100:
            raise RuntimeError(
                f"Reserved {reserved_total} merchants would leave <100 free "
                f"for weighted sampling. Lower MIN_MERCHANTS_PER_PAYER_WILAYA "
                f"or raise N_MERCHANTS."
            )
        for w in unique_payer_wilayas:
            reserved.extend([w] * per_wilaya)

    # Step 2: fill the rest from the ONS weights.
    remaining_count = n - len(reserved)
    extra = rng.choice(wilaya_names, size=remaining_count, p=wilaya_weights)
    all_wilayas = np.concatenate([np.array(reserved), extra])
    # Shuffle so merchant_id ordering is not clustered by wilaya.
    perm = rng.permutation(n)
    wilayas = all_wilayas[perm]

    merchant_ids = np.array([f"M{idx:05d}" for idx in range(n)])

    # Registration dates: 85% old / 10% medium / 5% recent (for scenario 3).
    # Recent merchants are SPREAD across the simulation window so that the
    # mule-merchant fraud (which anchors its spike to a recent merchant's
    # registration) lands in every split (train/val/test), not just the first
    # few days. ages_before_start is negative for merchants registered after
    # start_dt (i.e. inside the simulation period).
    kind = rng.choice(["old", "medium", "recent"], size=n, p=[0.85, 0.10, 0.05])
    recent_age_lo = -(config.N_DAYS - 5)   # register up to ~5 days before period end
    recent_age_hi = 15                      # or up to 14 days before start
    ages_before_start = np.where(
        kind == "old", rng.integers(180, 1_800, size=n),
        np.where(kind == "medium", rng.integers(30, 180, size=n),
                 rng.integers(recent_age_lo, recent_age_hi, size=n)),
    )
    reg_dates = [start_dt - timedelta(days=int(a)) for a in ages_before_start]

    return pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "merchant_category": cats,
            "merchant_wilaya": wilayas,
            "merchant_registration_date": [d.date().isoformat() for d in reg_dates],
            "_reg_dt": reg_dates,
            "_kind": kind,
        }
    )


def _pick_favourite_merchants(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Each payer gets 3-5 favourite merchants. Target
    ``config.FAVOURITE_TARGET_LOCAL_SHARE`` of them from the payer's home
    wilaya (capped by the local pool size). Remainder sampled from any
    merchant with category weighting.
    """
    merchant_ids = merchants["merchant_id"].to_numpy()
    merchant_wilayas = merchants["merchant_wilaya"].to_numpy()
    merchant_cats = merchants["merchant_category"].to_numpy()
    cat_weights = np.array(
        [CATEGORIES[c].typical_tx_weight for c in merchant_cats], dtype=float
    )

    # Precompute per-wilaya merchant indices for a fast local-pool lookup.
    local_idx_by_wilaya: dict[str, np.ndarray] = {}
    for i, w in enumerate(merchant_wilayas):
        local_idx_by_wilaya.setdefault(w, []).append(i)
    local_idx_by_wilaya = {w: np.asarray(v, dtype=np.int64) for w, v in local_idx_by_wilaya.items()}

    all_idx = np.arange(len(merchant_ids), dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    for _, row in payers.iterrows():
        home = row["payer_home_wilaya"]
        n_fav = int(rng.integers(3, 6))
        local_pool = local_idx_by_wilaya.get(home, np.empty(0, dtype=np.int64))

        n_local_target = max(1, int(round(config.FAVOURITE_TARGET_LOCAL_SHARE * n_fav)))
        n_local = min(n_local_target, len(local_pool))
        n_other = n_fav - n_local

        chosen: list[int] = []
        if n_local > 0:
            local_w = cat_weights[local_pool]
            local_w = local_w / local_w.sum()
            local_pick = rng.choice(local_pool, size=n_local, replace=False, p=local_w)
            chosen.extend(int(i) for i in local_pick)
        if n_other > 0:
            remaining_mask = np.ones(len(all_idx), dtype=bool)
            remaining_mask[np.array(chosen, dtype=np.int64)] = False
            rem_idx = all_idx[remaining_mask]
            rem_w = cat_weights[rem_idx]
            rem_w = rem_w / rem_w.sum()
            other_pick = rng.choice(rem_idx, size=n_other, replace=False, p=rem_w)
            chosen.extend(int(i) for i in other_pick)

        out[row["payer_id"]] = merchant_ids[np.array(chosen, dtype=np.int64)]
    return out


# ---------------------------------------------------------------------------
# Legitimate transaction generation
# ---------------------------------------------------------------------------
def _sample_amount(
    rng: np.random.Generator,
    category: str,
    personal_log_bias: float,
) -> float:
    spec = CATEGORIES[category]
    mu = spec.amount_mu + personal_log_bias
    amt = float(rng.lognormal(mean=mu, sigma=spec.amount_sigma))
    # Clip to a reasonable payment range and round to nearest DZD.
    amt = min(amt, 500_000.0)
    amt = max(amt, 20.0)
    return round(amt, 2)


def _generate_legit_transactions(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    payer_devices: dict[str, list[tuple[str, str]]],
    favourites: dict[str, np.ndarray],
    travellers: dict[str, tuple[int, int, str]],
    phone_changers: dict[str, tuple[int, str, str]],
    start_dt: datetime,
) -> pd.DataFrame:
    """Build the legitimate transaction set, day by day."""
    payer_ids = payers["payer_id"].to_numpy()
    base_lambda = payers["_base_lambda"].to_numpy()
    personal_bias = payers["_personal_log_bias"].to_numpy()
    home_wilayas = payers["payer_home_wilaya"].to_numpy()
    account_ages = payers["payer_account_age_days"].to_numpy()

    merchants_by_id = {
        row["merchant_id"]: (
            row["merchant_category"],
            row["merchant_wilaya"],
            row["merchant_registration_date"],
            row["_reg_dt"],
        )
        for _, row in merchants.iterrows()
    }
    merchant_ids = merchants["merchant_id"].to_numpy()
    merchant_cats = merchants["merchant_category"].to_numpy()
    merchant_wilayas_arr = merchants["merchant_wilaya"].to_numpy()
    merchant_weights = np.array(
        [CATEGORIES[c].typical_tx_weight for c in merchant_cats], dtype=float
    )
    merchant_probs = merchant_weights / merchant_weights.sum()

    # Only merchants that have existed by day d can receive legitimate traffic.
    merchant_reg_dts = np.array([merchants_by_id[m][3] for m in merchant_ids])

    rows: list[dict] = []
    payer_sum_lambda = base_lambda.sum()
    for day in range(1, config.N_DAYS + 1):
        day_mult = _day_activity_multiplier(day, start_dt)
        # Expected daily tx count across the whole population.
        n_today = int(rng.poisson(payer_sum_lambda * day_mult))
        if n_today == 0:
            continue
        # Pick payers weighted by base_lambda.
        payer_pick = rng.choice(
            len(payer_ids),
            size=n_today,
            replace=True,
            p=base_lambda / payer_sum_lambda,
        )
        hours = _sample_hour(rng, n_today)
        minutes = rng.integers(0, 60, size=n_today)
        seconds = rng.integers(0, 60, size=n_today)
        base_dt = start_dt + timedelta(days=day - 1)

        # Restrict to merchants that are already registered by this day.
        day_dt = base_dt
        eligible_mask = merchant_reg_dts <= day_dt
        eligible_idx = np.where(eligible_mask)[0]
        eligible_probs = merchant_probs[eligible_idx]
        eligible_probs = eligible_probs / eligible_probs.sum()

        # Pre-slice merchant wilayas for the eligible subset (same for the whole day).
        eligible_wilayas = merchant_wilayas_arr[eligible_idx]

        for i in range(n_today):
            pidx = int(payer_pick[i])
            pid = payer_ids[pidx]
            payer_home = home_wilayas[pidx]
            favs = favourites[pid]
            # 90% favourites / 10% explore (explore also prefers same-wilaya).
            if rng.random() < config.TX_FAVOURITE_SHARE:
                mid = str(rng.choice(favs))
            else:
                local_boost = np.where(
                    eligible_wilayas == payer_home, config.EXPLORE_LOCAL_BOOST, 1.0
                )
                payer_explore_probs = eligible_probs * local_boost
                payer_explore_probs = payer_explore_probs / payer_explore_probs.sum()
                mid = str(merchant_ids[rng.choice(eligible_idx, p=payer_explore_probs)])
            # Guard: a brand-new merchant may not yet be registered for this payer.
            if merchants_by_id[mid][3] > day_dt:
                mid = str(merchant_ids[rng.choice(eligible_idx, p=eligible_probs)])
            cat, m_wil, m_reg, _ = merchants_by_id[mid]
            amt = _sample_amount(rng, cat, float(personal_bias[pidx]))

            # Device: usual device. Phone-change logic kicks in after a certain day.
            devs = payer_devices[pid]
            if pid in phone_changers:
                change_day, new_did, new_dos = phone_changers[pid]
                if day >= change_day:
                    did, dos = new_did, new_dos
                else:
                    did, dos = devs[int(rng.integers(0, len(devs)))]
            else:
                did, dos = devs[int(rng.integers(0, len(devs)))]

            # Location: normally home wilaya, but travellers are elsewhere during the trip.
            tx_wilaya = home_wilayas[pidx]
            if pid in travellers:
                trip_start, trip_end, trip_wilaya = travellers[pid]
                if trip_start <= day <= trip_end:
                    tx_wilaya = trip_wilaya
            lat, lng = _jittered_coords(rng, tx_wilaya)

            ts = base_dt + timedelta(
                hours=int(hours[i]),
                minutes=int(minutes[i]),
                seconds=int(seconds[i]),
            )

            rows.append(
                {
                    "timestamp": ts,
                    "amount_dzd": amt,
                    "payer_id": pid,
                    "payer_home_wilaya": home_wilayas[pidx],
                    "payer_account_age_days": int(account_ages[pidx]) + (day - 1),
                    "merchant_id": mid,
                    "merchant_category": cat,
                    "merchant_wilaya": m_wil,
                    "merchant_registration_date": m_reg,
                    "device_id": did,
                    "device_os": dos,
                    "tx_latitude": lat,
                    "tx_longitude": lng,
                    "is_fraud": 0,
                    "fraud_scenario": "",
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fraud scenarios
# ---------------------------------------------------------------------------
def _new_device_id(rng: np.random.Generator) -> str:
    return f"D{rng.integers(10**11, 10**12):012d}"


def _random_time_in_period(
    rng: np.random.Generator,
    start_dt: datetime,
    min_day: int = 1,
    max_day: int = None,
    hour_min: int = 0,
    hour_max: int = 24,
) -> datetime:
    if max_day is None:
        max_day = config.N_DAYS
    day = int(rng.integers(min_day, max_day + 1))
    hour = int(rng.integers(hour_min, hour_max))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    return start_dt + timedelta(days=day - 1, hours=hour, minutes=minute, seconds=second)


def _day_window_for_index(i: int, per_eval: int) -> tuple[int, int]:
    """Put the first `per_eval` events in validation, the next `per_eval` in
    test, and the rest in train. Removes the chance that a 15-day window is
    left thin when events are sprinkled uniformly over 90 days.
    """
    if i < per_eval:
        return config.VAL_DAYS
    if i < 2 * per_eval:
        return config.TEST_DAYS
    return config.TRAIN_DAYS


MIN_SAME_PAYER_GAP_SECONDS = 5


def _registration_ordinals(merchants: pd.DataFrame) -> np.ndarray:
    return np.array([int(dt.toordinal()) for dt in merchants["_reg_dt"]], dtype=np.int64)


def _registration_lookup(merchants: pd.DataFrame) -> dict[str, int]:
    return {
        str(mid): int(dt.toordinal())
        for mid, dt in zip(merchants["merchant_id"], merchants["_reg_dt"])
    }


def _registered_ids(
    merchant_ids: np.ndarray,
    reg_ordinals: np.ndarray,
    ts: datetime,
) -> np.ndarray:
    """Merchant ids whose registration date is on or before `ts`."""
    eligible = merchant_ids[reg_ordinals <= ts.toordinal()]
    if len(eligible) == 0:
        raise RuntimeError(
            f"No merchant is registered on or before {ts.date().isoformat()}."
        )
    return eligible


def _enforce_min_payer_gap(
    df: pd.DataFrame,
    min_seconds: int = MIN_SAME_PAYER_GAP_SECONDS,
) -> pd.DataFrame:
    """Push a later payment forward so one payer is never closer than `min_seconds`.

    Moving forward cannot create a payment dated before the merchant registered.
    """
    if df.empty:
        return df
    ordered = df.sort_values(["payer_id", "timestamp"], kind="mergesort")
    payer = ordered["payer_id"].to_numpy()
    ts = ordered["timestamp"].to_numpy(dtype="datetime64[ns]").copy()
    gap = np.timedelta64(min_seconds, "s")
    for i in range(1, len(ts)):
        if payer[i] == payer[i - 1] and ts[i] < ts[i - 1] + gap:
            ts[i] = ts[i - 1] + gap
    out = ordered.copy()
    out["timestamp"] = ts
    return out


def _assert_registered_before_payment(df: pd.DataFrame) -> None:
    reg = pd.to_datetime(df["merchant_registration_date"])
    pay = pd.to_datetime(df["timestamp"])
    bad = int((pay.dt.normalize() < reg.dt.normalize()).sum())
    if bad:
        raise RuntimeError(
            f"{bad} payments are dated before their merchant's registration."
        )


def _assert_payer_gap(df: pd.DataFrame, min_seconds: int = MIN_SAME_PAYER_GAP_SECONDS) -> None:
    ordered = df.sort_values(["payer_id", "timestamp"], kind="mergesort")
    payer = ordered["payer_id"].to_numpy()
    ts = pd.to_datetime(ordered["timestamp"]).to_numpy(dtype="datetime64[ns]")
    same = payer[1:] == payer[:-1]
    too_close = same & (ts[1:] - ts[:-1] < np.timedelta64(min_seconds, "s"))
    if too_close.any():
        raise RuntimeError(
            f"{int(too_close.sum())} same-payer pairs are under {min_seconds} seconds apart."
        )


def _generate_fraud_bursts(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    payer_medians: dict[str, float],
    start_dt: datetime,
) -> pd.DataFrame:
    """Scenario 1: card testing / burst."""
    rows: list[dict] = []
    merchant_ids = merchants["merchant_id"].to_numpy()
    reg_ordinals = _registration_ordinals(merchants)
    merchants_by_id = {
        row["merchant_id"]: row for _, row in merchants.iterrows()
    }
    n_bursts = 132  # 2.4× the v1 count of 55; ~6 txs each ≈ 800 fraud txs
    for b_i in range(n_bursts):
        prow = payers.sample(1, random_state=int(rng.integers(0, 2**31))).iloc[0]
        pid = prow["payer_id"]
        # Hour stops at 22 so a burst (≤16 min) cannot spill into the next day
        # and cross a split boundary.
        day_lo, day_hi = _day_window_for_index(b_i, config.FRAUD_BURSTS_PER_EVAL_PERIOD)
        burst_start = _random_time_in_period(rng, start_dt, day_lo, day_hi, hour_max=23)
        burst_device = _new_device_id(rng)
        burst_os = rng.choice(["Android", "iOS"], p=[0.7, 0.3])
        n_txs = int(rng.integers(5, 9))
        # Pick low-value categories.
        for i in range(n_txs):
            ts = burst_start + timedelta(seconds=int(rng.integers(5, 120)) * (i + 1))
            mid = str(rng.choice(_registered_ids(merchant_ids, reg_ordinals, ts)))
            mrow = merchants_by_id[mid]
            cat = mrow["merchant_category"]
            amt = round(float(rng.uniform(200, 2_000)), 2)
            lat, lng = _jittered_coords(rng, prow["payer_home_wilaya"])
            rows.append(
                {
                    "timestamp": ts,
                    "amount_dzd": amt,
                    "payer_id": pid,
                    "payer_home_wilaya": prow["payer_home_wilaya"],
                    "payer_account_age_days": int(prow["payer_account_age_days"]),
                    "merchant_id": mid,
                    "merchant_category": cat,
                    "merchant_wilaya": mrow["merchant_wilaya"],
                    "merchant_registration_date": mrow["merchant_registration_date"],
                    "device_id": burst_device,
                    "device_os": burst_os,
                    "tx_latitude": lat,
                    "tx_longitude": lng,
                    "is_fraud": 1,
                    "fraud_scenario": "burst",
                }
            )
    return pd.DataFrame(rows)


def _generate_fraud_ato(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    payer_medians: dict[str, float],
    wilaya_names: np.ndarray,
    favourites: dict[str, np.ndarray],
    start_dt: datetime,
) -> pd.DataFrame:
    """Scenario 2: account takeover (new device + different wilaya + big amount).

    Realism: ``config.ATO_FRAC_KNOWN_MERCHANT`` (~30%) use a merchant from the
    payer's favourites — a thief sometimes targets places the real owner uses.
    """
    rows: list[dict] = []
    merchants_by_id = {row["merchant_id"]: row for _, row in merchants.iterrows()}
    merchant_ids = merchants["merchant_id"].to_numpy()
    reg_ordinals = _registration_ordinals(merchants)
    reg_by_id = _registration_lookup(merchants)
    n = 576  # 2.4× the v1 count of 240
    for i in range(n):
        prow = payers.sample(1, random_state=int(rng.integers(0, 2**31))).iloc[0]
        pid = prow["payer_id"]
        home = prow["payer_home_wilaya"]
        # Pick a different wilaya for the transaction.
        other_wilaya = home
        while other_wilaya == home:
            other_wilaya = str(rng.choice(wilaya_names))
        day_lo, day_hi = _day_window_for_index(i, config.MIN_FRAUD_ROWS_PER_EVAL_PERIOD)
        ts = _random_time_in_period(rng, start_dt, day_lo, day_hi)
        pay_ord = ts.toordinal()
        # 30% at a known favourite, but only if that merchant already exists.
        favs_ok = [str(f) for f in favourites[pid] if reg_by_id[str(f)] <= pay_ord]
        if rng.random() < config.ATO_FRAC_KNOWN_MERCHANT and favs_ok:
            mid = str(rng.choice(favs_ok))
        else:
            mid = str(rng.choice(_registered_ids(merchant_ids, reg_ordinals, ts)))
        mrow = merchants_by_id[mid]
        median = payer_medians.get(pid, 800.0)
        amt = round(float(median * rng.uniform(10.0, 40.0)), 2)
        amt = min(amt, 500_000.0)
        lat, lng = _jittered_coords(rng, other_wilaya)
        rows.append(
            {
                "timestamp": ts,
                "amount_dzd": amt,
                "payer_id": pid,
                "payer_home_wilaya": home,
                "payer_account_age_days": int(prow["payer_account_age_days"]),
                "merchant_id": mid,
                "merchant_category": mrow["merchant_category"],
                "merchant_wilaya": mrow["merchant_wilaya"],
                "merchant_registration_date": mrow["merchant_registration_date"],
                "device_id": _new_device_id(rng),
                "device_os": rng.choice(["Android", "iOS"], p=[0.7, 0.3]),
                "tx_latitude": lat,
                "tx_longitude": lng,
                "is_fraud": 1,
                "fraud_scenario": "account_takeover",
            }
        )
    return pd.DataFrame(rows)


def _generate_fraud_mule_merchants(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    start_dt: datetime,
) -> pd.DataFrame:
    """Scenario 3: a recently registered merchant suddenly receives many first-time payers."""
    rows: list[dict] = []
    # Candidate mules: any "recent" merchant registered up to 14 days before
    # the period or at any time inside it (we leave ~2 days after registration
    # for the spike to occur before the period ends).
    period_end = start_dt + timedelta(days=config.N_DAYS - 1)
    cand = merchants[
        (merchants["_reg_dt"] >= start_dt - timedelta(days=14))
        & (merchants["_reg_dt"] <= period_end - timedelta(days=2))
    ]
    if len(cand) == 0:
        return pd.DataFrame(rows)

    def _window_pool(day_lo: int, day_hi: int) -> pd.DataFrame:
        # Registration must be recent relative to the window (merchant still
        # young) and early enough that a 2-4 day spike fits inside it.
        w_start = start_dt + timedelta(days=day_lo - 1)
        w_end = start_dt + timedelta(days=day_hi)  # exclusive
        lo = w_start - timedelta(days=12)
        hi = w_end - timedelta(days=4)
        return cand[(cand["_reg_dt"] >= lo) & (cand["_reg_dt"] <= hi)]

    def _draw(pool: pd.DataFrame, n_pick: int) -> pd.DataFrame:
        if len(pool) < n_pick:
            raise RuntimeError(
                f"Need {n_pick} mule merchants for a split window, found {len(pool)}."
            )
        pick = rng.choice(len(pool), size=n_pick, replace=False)
        return pool.iloc[pick]

    per = config.MULE_SPIKES_PER_EVAL_PERIOD
    val_mules = _draw(_window_pool(*config.VAL_DAYS), per)
    used = set(val_mules["merchant_id"])
    test_pool = _window_pool(*config.TEST_DAYS)
    test_pool = test_pool[~test_pool["merchant_id"].isin(used)]
    test_mules = _draw(test_pool, per)
    used |= set(test_mules["merchant_id"])
    rest = cand[~cand["merchant_id"].isin(used)]
    n_rest = min(29 - 2 * per, len(rest))  # 29 = 2.4× the v1 mule budget of 12
    rest_mules = _draw(rest, n_rest) if n_rest else rest.iloc[0:0]

    slots: list[tuple] = (
        [(row, config.VAL_DAYS) for _, row in val_mules.iterrows()]
        + [(row, config.TEST_DAYS) for _, row in test_mules.iterrows()]
        + [(row, None) for _, row in rest_mules.iterrows()]
    )
    payer_ids = payers["payer_id"].to_numpy()
    home_wilayas = payers["payer_home_wilaya"].to_numpy()
    for mrow, window in slots:
        reg_dt = mrow["_reg_dt"]
        if window is None:
            spike_start = max(reg_dt, start_dt) + timedelta(days=int(rng.integers(0, 3)))
            spike_days = int(rng.integers(2, 5))
        else:
            day_lo, day_hi = window
            w_start = start_dt + timedelta(days=day_lo - 1)
            w_end = start_dt + timedelta(days=day_hi)  # exclusive
            spike_days = int(rng.integers(2, 5))
            earliest = max(reg_dt, w_start)
            latest = w_end - timedelta(days=spike_days)
            if latest < earliest:
                latest = earliest
            span = int((latest - earliest).total_seconds())
            offset = int(rng.integers(0, span + 1)) if span > 0 else 0
            spike_start = earliest + timedelta(seconds=offset)
        n_payers_hit = int(rng.integers(40, 61))
        picked = rng.choice(len(payer_ids), size=n_payers_hit, replace=False)
        for pidx in picked:
            pid = payer_ids[pidx]
            home = home_wilayas[pidx]
            # Random time within the spike window.
            offset_s = int(rng.integers(0, spike_days * 86_400))
            ts = spike_start + timedelta(seconds=offset_s)
            if ts > start_dt + timedelta(days=config.N_DAYS - 1, hours=23, minutes=59):
                continue
            cat = mrow["merchant_category"]
            amt = _sample_amount(rng, cat, 0.0)
            lat, lng = _jittered_coords(rng, home)
            rows.append(
                {
                    "timestamp": ts,
                    "amount_dzd": amt,
                    "payer_id": pid,
                    "payer_home_wilaya": home,
                    "payer_account_age_days": int(payers.iloc[pidx]["payer_account_age_days"]),
                    "merchant_id": mrow["merchant_id"],
                    "merchant_category": cat,
                    "merchant_wilaya": mrow["merchant_wilaya"],
                    "merchant_registration_date": mrow["merchant_registration_date"],
                    "device_id": _new_device_id(rng),
                    "device_os": rng.choice(["Android", "iOS"], p=[0.8, 0.2]),
                    "tx_latitude": lat,
                    "tx_longitude": lng,
                    "is_fraud": 1,
                    "fraud_scenario": "mule_merchant",
                }
            )
    return pd.DataFrame(rows)


def _generate_fraud_tampered_qr(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    wilaya_names: np.ndarray,
    start_dt: datetime,
) -> pd.DataFrame:
    """Scenario 4: payment to an unknown, recently registered merchant, with location mismatch.

    The merchant is chosen after the payment time, and only from merchants
    already registered on or before that date. "Recent" means registered
    within the 60 days before the payment, not after it.
    """
    rows: list[dict] = []
    merchants_by_id = {row["merchant_id"]: row for _, row in merchants.iterrows()}
    merchant_ids = merchants["merchant_id"].to_numpy()
    reg_ordinals = _registration_ordinals(merchants)
    # Young pool is "registered in the 60 days before the period starts, or during it".
    # Each payment then keeps only those already registered on or before that payment.
    young_mask = reg_ordinals >= (start_dt - timedelta(days=60)).toordinal()
    if not young_mask.any():
        young_mask = np.ones(len(merchants), dtype=bool)
    n = 576  # 2.4× the v1 count of 240
    for i in range(n):
        prow = payers.sample(1, random_state=int(rng.integers(0, 2**31))).iloc[0]
        pid = prow["payer_id"]
        home = prow["payer_home_wilaya"]
        day_lo, day_hi = _day_window_for_index(i, config.MIN_FRAUD_ROWS_PER_EVAL_PERIOD)
        ts = _random_time_in_period(rng, start_dt, day_lo, day_hi)
        pay_ord = ts.toordinal()
        eligible_mask = young_mask & (reg_ordinals <= pay_ord)
        if not eligible_mask.any():
            eligible_mask = reg_ordinals <= pay_ord
        mid = str(rng.choice(merchant_ids[eligible_mask]))
        mrow = merchants_by_id[mid]
        # Location mismatch: tx coords placed in a wilaya different from both home and merchant.
        other = home
        while other == home or other == mrow["merchant_wilaya"]:
            other = str(rng.choice(wilaya_names))
        amt = round(float(rng.uniform(1_500, 15_000)), 2)
        lat, lng = _jittered_coords(rng, other)
        rows.append(
            {
                "timestamp": ts,
                "amount_dzd": amt,
                "payer_id": pid,
                "payer_home_wilaya": home,
                "payer_account_age_days": int(prow["payer_account_age_days"]),
                "merchant_id": mid,
                "merchant_category": mrow["merchant_category"],
                "merchant_wilaya": mrow["merchant_wilaya"],
                "merchant_registration_date": mrow["merchant_registration_date"],
                "device_id": _new_device_id(rng) if rng.random() < 0.6 else f"D{rng.integers(10**11, 10**12):012d}",
                "device_os": rng.choice(["Android", "iOS"], p=[0.7, 0.3]),
                "tx_latitude": lat,
                "tx_longitude": lng,
                "is_fraud": 1,
                "fraud_scenario": "tampered_qr",
            }
        )
    return pd.DataFrame(rows)


def _payer_merchant_history(legit: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """payer_id -> (timestamps sorted, merchant_ids). Used so night fraud can
    pay a merchant the payer has already used before this timestamp."""
    ordered = legit.sort_values(["payer_id", "timestamp"], kind="mergesort")
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pid, g in ordered.groupby("payer_id", sort=False):
        out[str(pid)] = (
            g["timestamp"].to_numpy(dtype="datetime64[ns]"),
            g["merchant_id"].astype(str).to_numpy(),
        )
    return out


def _prior_merchants(
    history: dict[str, tuple[np.ndarray, np.ndarray]],
    pid: str,
    ts: datetime,
) -> np.ndarray:
    rec = history.get(pid)
    if rec is None:
        return np.array([], dtype=str)
    times, mids = rec
    cut = int(np.searchsorted(times, np.datetime64(ts), side="left"))
    if cut <= 0:
        return np.array([], dtype=str)
    return np.unique(mids[:cut])


def _pick_night_merchant(
    rng: np.random.Generator,
    prior: np.ndarray,
    merchant_ids: np.ndarray,
    merchant_wilayas: np.ndarray,
    home: str,
    want_known: bool,
) -> str:
    """~30% known (a merchant this payer already paid), and ~40% home-wilaya.

    Known rows take the wilaya of that past merchant. Unknown rows are local
    at ``NIGHT_UNKNOWN_LOCAL_RATE`` so the two marginals can hold together
    even though past merchants are mostly local.
    """
    prior_set = set(prior.tolist())
    if want_known and len(prior):
        return str(rng.choice(prior))
    want_local = rng.random() < config.NIGHT_UNKNOWN_LOCAL_RATE
    if want_local:
        mask = (merchant_wilayas == home) & np.fromiter(
            (str(m) not in prior_set for m in merchant_ids), dtype=bool, count=len(merchant_ids)
        )
    else:
        mask = (merchant_wilayas != home) & np.fromiter(
            (str(m) not in prior_set for m in merchant_ids), dtype=bool, count=len(merchant_ids)
        )
    candidates = merchant_ids[mask]
    if len(candidates) == 0:
        candidates = merchant_ids[merchant_wilayas == home] if want_local else merchant_ids[merchant_wilayas != home]
    if len(candidates) == 0:
        candidates = merchant_ids
    return str(rng.choice(candidates))


def _generate_fraud_night(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    payer_medians: dict[str, float],
    legit: pd.DataFrame,
    start_dt: datetime,
) -> pd.DataFrame:
    """Scenario 5: large night-time payments (01:00-05:00).

    Realism: ``config.NIGHT_FRAC_KNOWN_MERCHANT`` (~30%) pay a merchant the
    payer has already used, and ``config.NIGHT_FRAC_LOCAL`` (~40%) pay a
    merchant in the payer's home wilaya. The rest stay unusual.
    """
    rows: list[dict] = []
    merchants_by_id = {row["merchant_id"]: row for _, row in merchants.iterrows()}
    merchant_ids = merchants["merchant_id"].to_numpy()
    merchant_wilayas = merchants["merchant_wilaya"].to_numpy()
    reg_ordinals = _registration_ordinals(merchants)
    history = _payer_merchant_history(legit)
    n = 576  # 2.4× the v1 count of 240
    for i in range(n):
        prow = payers.sample(1, random_state=int(rng.integers(0, 2**31))).iloc[0]
        pid = prow["payer_id"]
        home = prow["payer_home_wilaya"]
        day_lo, day_hi = _day_window_for_index(i, config.MIN_FRAUD_ROWS_PER_EVAL_PERIOD)
        day = int(rng.integers(day_lo, day_hi + 1))
        hour = int(rng.integers(config.NIGHT_START_HOUR, config.NIGHT_END_HOUR))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        ts = start_dt + timedelta(days=day - 1, hours=hour, minutes=minute, seconds=second)
        want_known = rng.random() < config.NIGHT_FRAC_KNOWN_MERCHANT
        prior = _prior_merchants(history, pid, ts)
        ok = reg_ordinals <= ts.toordinal()
        ids_ok = merchant_ids[ok]
        wil_ok = merchant_wilayas[ok]
        if len(prior):
            prior = prior[np.isin(prior.astype(str), ids_ok.astype(str))]
        mid = _pick_night_merchant(rng, prior, ids_ok, wil_ok, home, want_known)
        mrow = merchants_by_id[mid]
        median = payer_medians.get(pid, 800.0)
        amt = round(float(median * rng.uniform(6.0, 20.0)), 2)
        amt = min(amt, 300_000.0)
        lat, lng = _jittered_coords(rng, home)
        rows.append(
            {
                "timestamp": ts,
                "amount_dzd": amt,
                "payer_id": pid,
                "payer_home_wilaya": home,
                "payer_account_age_days": int(prow["payer_account_age_days"]),
                "merchant_id": mid,
                "merchant_category": mrow["merchant_category"],
                "merchant_wilaya": mrow["merchant_wilaya"],
                "merchant_registration_date": mrow["merchant_registration_date"],
                "device_id": _new_device_id(rng) if rng.random() < 0.5 else f"D{rng.integers(10**11, 10**12):012d}",
                "device_os": rng.choice(["Android", "iOS"], p=[0.7, 0.3]),
                "tx_latitude": lat,
                "tx_longitude": lng,
                "is_fraud": 1,
                "fraud_scenario": "night_high_amount",
            }
        )
    return pd.DataFrame(rows)


def _pick_scenario_merchant(
    rng: np.random.Generator,
    favs: np.ndarray,
    merchant_ids: np.ndarray,
    merchant_wilayas_arr: np.ndarray,
    home: str,
    want_known: bool,
    want_local: bool,
) -> str:
    """Pick a merchant satisfying (known, local) preferences, with sensible fallbacks."""
    favs_set = set(map(str, favs))
    # Build a quick lookup: merchant_id -> wilaya.
    id_to_wilaya = dict(zip(merchant_ids, merchant_wilayas_arr))

    if want_known and want_local:
        candidates = [f for f in favs if id_to_wilaya.get(f) == home]
        if not candidates:
            candidates = list(favs)
    elif want_known and not want_local:
        candidates = [f for f in favs if id_to_wilaya.get(f) != home]
        if not candidates:
            candidates = list(favs)
    elif not want_known and want_local:
        mask = (merchant_wilayas_arr == home) & np.array(
            [mid not in favs_set for mid in merchant_ids]
        )
        candidates = merchant_ids[mask]
        if len(candidates) == 0:
            candidates = merchant_ids[merchant_wilayas_arr == home]
    else:  # not known and not local
        mask = (merchant_wilayas_arr != home) & np.array(
            [mid not in favs_set for mid in merchant_ids]
        )
        candidates = merchant_ids[mask]
        if len(candidates) == 0:
            candidates = merchant_ids[merchant_wilayas_arr != home]

    return str(rng.choice(np.asarray(candidates)))


def _generate_fraud_social(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    payer_medians: dict[str, float],
    favourites: dict[str, np.ndarray],
    payer_devices: dict[str, list[tuple[str, str]]],
    start_dt: datetime,
) -> pd.DataFrame:
    """Scenario 6: usual device + home location, large amount (hard case).

    Realism: ``config.SOCIAL_FRAC_KNOWN_MERCHANT`` (~40%) use a favourite
    merchant and ``config.SOCIAL_FRAC_LOCAL`` (~70%) stay in the payer's home
    wilaya. These scams often target businesses the victim already uses.
    """
    rows: list[dict] = []
    merchants_by_id = {row["merchant_id"]: row for _, row in merchants.iterrows()}
    merchant_ids = merchants["merchant_id"].to_numpy()
    merchant_wilayas_arr = merchants["merchant_wilaya"].to_numpy()
    reg_ordinals = _registration_ordinals(merchants)
    reg_by_id = _registration_lookup(merchants)
    n = 528  # 2.4× the v1 count of 220
    for i in range(n):
        prow = payers.sample(1, random_state=int(rng.integers(0, 2**31))).iloc[0]
        pid = prow["payer_id"]
        home = prow["payer_home_wilaya"]
        favs = favourites[pid]
        want_known = rng.random() < config.SOCIAL_FRAC_KNOWN_MERCHANT
        want_local = rng.random() < config.SOCIAL_FRAC_LOCAL
        day_lo, day_hi = _day_window_for_index(i, config.MIN_FRAUD_ROWS_PER_EVAL_PERIOD)
        ts = _random_time_in_period(rng, start_dt, day_lo, day_hi)
        pay_ord = ts.toordinal()
        ok = reg_ordinals <= pay_ord
        favs_ok = np.array([f for f in favs if reg_by_id[str(f)] <= pay_ord])
        if want_known and len(favs_ok) == 0:
            want_known = False
        mid = _pick_scenario_merchant(
            rng, favs_ok, merchant_ids[ok], merchant_wilayas_arr[ok], home, want_known, want_local
        )
        mrow = merchants_by_id[mid]
        median = payer_medians.get(pid, 800.0)
        amt = round(float(median * rng.uniform(15.0, 60.0)), 2)
        amt = min(amt, 400_000.0)
        # Keep the hour sane (not forced to night).
        did, dos = payer_devices[pid][0]  # usual device
        lat, lng = _jittered_coords(rng, home)
        rows.append(
            {
                "timestamp": ts,
                "amount_dzd": amt,
                "payer_id": pid,
                "payer_home_wilaya": home,
                "payer_account_age_days": int(prow["payer_account_age_days"]),
                "merchant_id": mid,
                "merchant_category": mrow["merchant_category"],
                "merchant_wilaya": mrow["merchant_wilaya"],
                "merchant_registration_date": mrow["merchant_registration_date"],
                "device_id": did,
                "device_os": dos,
                "tx_latitude": lat,
                "tx_longitude": lng,
                "is_fraud": 1,
                "fraud_scenario": "social_engineering",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Legitimate burst look-alikes
# ---------------------------------------------------------------------------
def _generate_legit_bursts(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    merchants: pd.DataFrame,
    payer_devices: dict[str, list[tuple[str, str]]],
    favourites: dict[str, np.ndarray],
    start_dt: datetime,
) -> pd.DataFrame:
    """~1% of payers occasionally make 3-6 small top-ups within 10 min from
    their usual device. These are LEGITIMATE (is_fraud=0) and exist precisely
    to ensure the burst-velocity feature cannot single-handedly separate fraud
    from legit traffic.
    """
    rows: list[dict] = []
    merchants_by_id = {row["merchant_id"]: row for _, row in merchants.iterrows()}
    merchant_ids = merchants["merchant_id"].to_numpy()
    reg_ordinals = _registration_ordinals(merchants)

    n_burst_payers = max(1, int(round(config.LEGIT_BURST_PAYER_RATE * len(payers))))
    chosen = payers.sample(
        n=n_burst_payers, random_state=int(rng.integers(0, 2**31))
    )

    for _, prow in chosen.iterrows():
        pid = prow["payer_id"]
        home = prow["payer_home_wilaya"]
        # Prefer mobile_top_up favourites; fall back to any favourite / any merchant.
        favs = favourites[pid]
        fav_rows = [merchants_by_id[m] for m in favs if m in merchants_by_id]
        candidate_rows = [r for r in fav_rows if r["merchant_category"] == "mobile_top_up"]
        if not candidate_rows:
            candidate_rows = fav_rows or [
                merchants_by_id[str(rng.choice(merchant_ids))]
            ]

        n_bursts = int(rng.integers(
            config.LEGIT_BURST_PER_PAYER_MIN,
            config.LEGIT_BURST_PER_PAYER_MAX + 1,
        ))
        did, dos = payer_devices[pid][0]  # usual (primary) device

        for _ in range(n_bursts):
            burst_start = _random_time_in_period(rng, start_dt)
            n_txs = int(rng.integers(
                config.LEGIT_BURST_TXS_MIN,
                config.LEGIT_BURST_TXS_MAX + 1,
            ))
            for i in range(n_txs):
                # Space 10-120s apart so the whole burst sits inside ~10 min.
                ts = burst_start + timedelta(seconds=int(rng.integers(10, 120)) * (i + 1))
                pay_ord = ts.toordinal()
                eligible = [r for r in candidate_rows if int(r["_reg_dt"].toordinal()) <= pay_ord]
                if eligible:
                    mrow = eligible[int(rng.integers(0, len(eligible)))]
                else:
                    mid = str(rng.choice(_registered_ids(merchant_ids, reg_ordinals, ts)))
                    mrow = merchants_by_id[mid]
                amt = round(float(rng.uniform(
                    config.LEGIT_BURST_AMOUNT_MIN_DZD,
                    config.LEGIT_BURST_AMOUNT_MAX_DZD,
                )), 2)
                lat, lng = _jittered_coords(rng, home)
                rows.append(
                    {
                        "timestamp": ts,
                        "amount_dzd": amt,
                        "payer_id": pid,
                        "payer_home_wilaya": home,
                        "payer_account_age_days": int(prow["payer_account_age_days"]),
                        "merchant_id": mrow["merchant_id"],
                        "merchant_category": mrow["merchant_category"],
                        "merchant_wilaya": mrow["merchant_wilaya"],
                        "merchant_registration_date": mrow["merchant_registration_date"],
                        "device_id": did,
                        "device_os": dos,
                        "tx_latitude": lat,
                        "tx_longitude": lng,
                        "is_fraud": 0,
                        "fraud_scenario": "",
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Legitimate look-alikes: travellers and phone changers
# ---------------------------------------------------------------------------
def _pick_travellers(
    rng: np.random.Generator,
    payers: pd.DataFrame,
    wilaya_names: np.ndarray,
) -> dict[str, tuple[int, int, str]]:
    n_trav = int(0.05 * len(payers))
    chosen = payers.sample(n=n_trav, random_state=int(rng.integers(0, 2**31)))
    out: dict[str, tuple[int, int, str]] = {}
    for _, row in chosen.iterrows():
        home = row["payer_home_wilaya"]
        start = int(rng.integers(5, config.N_DAYS - 10))
        length = int(rng.integers(3, 8))
        other = home
        while other == home:
            other = str(rng.choice(wilaya_names))
        out[row["payer_id"]] = (start, start + length, other)
    return out


def _pick_phone_changers(
    rng: np.random.Generator,
    payers: pd.DataFrame,
) -> dict[str, tuple[int, str, str]]:
    n_pc = int(0.03 * len(payers))
    chosen = payers.sample(n=n_pc, random_state=int(rng.integers(0, 2**31)))
    out: dict[str, tuple[int, str, str]] = {}
    for _, row in chosen.iterrows():
        change_day = int(rng.integers(20, config.N_DAYS - 10))
        new_did = _new_device_id(rng)
        new_dos = row["_primary_os"]
        out[row["payer_id"]] = (change_day, new_did, new_dos)
    return out


# ---------------------------------------------------------------------------
# Missingness, label noise, finalisation
# ---------------------------------------------------------------------------
def _apply_missingness(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    is_fraud = df["is_fraud"].to_numpy() == 1
    r = rng.random(len(df))
    device_missing = np.where(
        is_fraud,
        r < config.P_DEVICE_MISSING_FRAUD,
        r < config.P_DEVICE_MISSING_LEGIT,
    )
    r2 = rng.random(len(df))
    loc_missing = np.where(
        is_fraud,
        r2 < config.P_LOCATION_MISSING_FRAUD,
        r2 < config.P_LOCATION_MISSING_LEGIT,
    )
    df.loc[device_missing, "device_id"] = np.nan
    df.loc[device_missing, "device_os"] = np.nan
    df.loc[loc_missing, "tx_latitude"] = np.nan
    df.loc[loc_missing, "tx_longitude"] = np.nan
    return df


def _apply_label_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    fraud_idx = df.index[df["is_fraud"] == 1].to_numpy()
    if len(fraud_idx) == 0:
        return df
    n_flip = int(round(config.LABEL_NOISE_RATE * len(fraud_idx)))
    if n_flip == 0:
        return df
    flip = rng.choice(fraud_idx, size=n_flip, replace=False)
    df.loc[flip, "is_fraud"] = 0
    # fraud_scenario kept as-is for auditing; marked with a suffix to flag the noise.
    df.loc[flip, "fraud_scenario"] = df.loc[flip, "fraud_scenario"].astype(str) + "__label_noise"
    return df


def _compute_payer_medians(txs: pd.DataFrame) -> dict[str, float]:
    return txs.groupby("payer_id")["amount_dzd"].median().to_dict()


# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame, start_dt: datetime, wilaya_names: np.ndarray) -> None:
    print("=" * 72)
    print("SYNTHETIC QR TRANSACTIONS — Phase 1 summary")
    print("=" * 72)
    print(f"Seed: {config.SEED}")
    print(f"Window: {start_dt.date().isoformat()} .. "
          f"{(start_dt + timedelta(days=config.N_DAYS - 1)).date().isoformat()}  "
          f"({config.N_DAYS} days)")
    print(f"Payers: {df['payer_id'].nunique():,}")
    print(f"Merchants: {df['merchant_id'].nunique():,}")
    print(f"Total transactions: {len(df):,}")

    fraud = df["is_fraud"] == 1
    print(f"Fraud rows (is_fraud=1): {fraud.sum():,}")
    print(f"Fraud rate: {fraud.mean():.4%}")

    print("\nPer-scenario fraud counts (includes label_noise-flipped rows for audit):")
    scn = df[df["fraud_scenario"] != ""].copy()
    scn["scenario_root"] = scn["fraud_scenario"].str.replace("__label_noise", "", regex=False)
    counts = scn.groupby("scenario_root").size().sort_values(ascending=False)
    for name, n in counts.items():
        noisy = (scn["fraud_scenario"] == name + "__label_noise").sum()
        print(f"  {name:>22s} : {n:>5d}  (of which flipped to label 0: {noisy})")

    print("\nMissingness per column:")
    for col in ["device_id", "device_os", "tx_latitude", "tx_longitude"]:
        pct = df[col].isna().mean() * 100
        print(f"  {col:>18s} : {pct:5.2f}% missing")

    print("\nAmount quantiles (DZD):")
    q = df["amount_dzd"].quantile([0.5, 0.9, 0.99]).to_dict()
    mean_amt = df["amount_dzd"].mean()
    print(f"  median: {q[0.5]:>10,.1f}   p90: {q[0.9]:>10,.1f}   "
          f"p99: {q[0.99]:>10,.1f}   mean: {mean_amt:>10,.1f}")

    print("\nRealism checks:")
    legit_df = df[df["is_fraud"] == 0]
    fraud_df = df[df["is_fraud"] == 1]
    legit_local_rate = (legit_df["payer_home_wilaya"] == legit_df["merchant_wilaya"]).mean()
    fraud_local_rate = (fraud_df["payer_home_wilaya"] == fraud_df["merchant_wilaya"]).mean()
    print(f"  legit same-wilaya rate: {legit_local_rate:.2%}  (target 80-85%)")
    print(f"  fraud same-wilaya rate: {fraud_local_rate:.2%}  (should be lower)")
    print(f"  merchants per wilaya (min / median / max): "
          f"{df['merchant_wilaya'].value_counts().min()} / "
          f"{int(df['merchant_wilaya'].value_counts().median())} / "
          f"{df['merchant_wilaya'].value_counts().max()}")

    print("\nTop 10 merchant wilayas (share of transactions vs ONS target):")
    wdf = pd.read_csv(config.WILAYA_WEIGHTS_CSV)
    target = dict(zip(wdf["wilaya"], wdf["share_of_registered_businesses_pct"]))
    shares = df["merchant_wilaya"].value_counts(normalize=True).head(10) * 100
    for wil, share in shares.items():
        tgt = target.get(wil, float("nan"))
        print(f"  {wil:>22s} : {share:5.2f}%  (ONS target {tgt:5.2f}%)")

    print("\nOutput:")
    print(f"  CSV: {config.RAW_TRANSACTIONS_CSV}")
    print(f"  Datasheet: {config.DATASHEET_MD}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Datasheet writer
# ---------------------------------------------------------------------------
def write_datasheet(df: pd.DataFrame, start_dt: datetime) -> None:
    fraud = df["is_fraud"] == 1
    scn_counts = (
        df[df["fraud_scenario"] != ""]["fraud_scenario"]
        .str.replace("__label_noise", "", regex=False)
        .value_counts()
        .to_dict()
    )
    miss = {
        col: df[col].isna().mean() * 100
        for col in ["device_id", "device_os", "tx_latitude", "tx_longitude"]
    }
    amt_q = df["amount_dzd"].quantile([0.5, 0.9, 0.99]).to_dict()

    md = f"""# DATASHEET — Synthetic QR payment transactions

> **This dataset is SYNTHETIC.** It is generated by
> [`src/generate_data.py`](../src/generate_data.py) with seed
> `{config.SEED}` and is NOT real customer data. It is NOT statistically
> representative of Algeria. Do not present it as such. It exists only so the
> team can prototype the C1 fraud-detection system for the BankTech AI Hackathon
> (University of Constantine 2, 13-15 Dec 2026).

## 1. Scope

- Rows: {len(df):,} transactions
- v1 of this dataset was 208,035 rows (git tag `v1-baseline-dataset`). This file is v2.
- Payers: {df['payer_id'].nunique():,} synthetic accounts
- Merchants: {df['merchant_id'].nunique():,} synthetic merchants (every wilaya
  with at least one payer is guaranteed ≥{config.MIN_MERCHANTS_PER_PAYER_WILAYA}
  merchants)
- Window: {start_dt.date().isoformat()} to {(start_dt + timedelta(days=config.N_DAYS - 1)).date().isoformat()} ({config.N_DAYS} days)
- Fraud rate: {fraud.mean():.4%} (target ~0.8%)
- Legit same-wilaya rate: {(df.loc[df['is_fraud']==0, 'payer_home_wilaya'] == df.loc[df['is_fraud']==0, 'merchant_wilaya']).mean():.2%} (realism target 80-85%)

Dates are abstract markers for day 1..90 of the period. They are not tied to
any real-world Algerian QR payment traffic.

## 2. Columns

| Column | Type | Notes |
|---|---|---|
| `transaction_id` | string | Opaque UUID. No personal information. |
| `timestamp` | ISO-8601 datetime | Local naive timestamp. |
| `amount_dzd` | float | Algerian dinars. Log-normal per category. |
| `payer_id` | string | Opaque synthetic id (`P######`). |
| `payer_home_wilaya` | string | One of 58 Algerian wilayas. |
| `payer_account_age_days` | int | At transaction time. |
| `merchant_id` | string | Opaque synthetic id (`M#####`). |
| `merchant_category` | string | grocery / pharmacy / cafe_restaurant / fuel_station / mobile_top_up / clothing / electronics / e_commerce. |
| `merchant_wilaya` | string | Sampled from ONS business shares. |
| `merchant_registration_date` | ISO date | Some merchants are deliberately very new (scenario 3). Always on or before the payment date. |
| `device_id` | string or null | ~{miss['device_id']:.1f}% missing (informative). |
| `device_os` | string or null | Android dominant. |
| `tx_latitude` / `tx_longitude` | float or null | Approximate wilaya centroid + jitter. ~{miss['tx_latitude']:.1f}% missing. |
| `is_fraud` | int (0/1) | 2% label noise: some fraud flipped to 0. |
| `fraud_scenario` | string | Empty for legit. One of 6 scenarios otherwise. Rows with `__label_noise` suffix have `is_fraud=0` on purpose — kept for audit. |

## 3. Calibration sources (cited per the data-cleaning rule)

- [`data/reference/calibration.md`](reference/calibration.md) — GIE Monétique
  settings for amounts, seasonality, DZ Mob Pay context, and overall market
  figures.
- [`data/reference/wilaya_weights.csv`](reference/wilaya_weights.csv) — ONS
  "Répertoire des agents économiques et sociaux, personnes physiques",
  situation 31/12/2023. Used as sampling weights for `merchant_wilaya` and
  `payer_home_wilaya`.
- Supporting PDFs live under [`data/reference/pdfs/`](reference/pdfs/).

**Our dataset scale is deliberately larger than real DZ Mob Pay QR volumes
(~5k transactions per month in Oct 2026)** so that a model has enough examples
to learn from. This is stated in the calibration doc and repeated here.

## 4. Amount distribution

Log-normal per category, chosen so that the overall median ≈ 600-900 DZD and
the mean ≈ 900 DZD. Electronics and clothing carry a long tail toward
~8,000-13,000 DZD.

Actual observed:
- Median: {amt_q[0.5]:,.1f} DZD
- p90: {amt_q[0.9]:,.1f} DZD
- p99: {amt_q[0.99]:,.1f} DZD
- Mean: {df['amount_dzd'].mean():,.1f} DZD

## 5. Seasonality and weekly pattern

- Ramadan/Eid-style uplift: +{int((config.UPLIFT_MULTIPLIER - 1) * 100)}% volume in days {config.UPLIFT_DAYS[0]}-{config.UPLIFT_DAYS[1]} of the period.
- Friday dip: x{config.FRIDAY_MULTIPLIER} on weekday Friday.
- Month-start spike: x{config.MONTH_START_MULTIPLIER} on the first 3 calendar days of each month.
- Linear upward trend to x{config.TREND_END_MULTIPLIER} over the 90-day window.

## 6. Fraud scenarios (observed counts, before label noise flipping)

{chr(10).join(f'- **{name}**: {scn_counts.get(name, 0)}' for name in ['burst', 'account_takeover', 'mule_merchant', 'tampered_qr', 'night_high_amount', 'social_engineering'])}

Realism knobs that avoid trivially-separable scenarios:
- `account_takeover`: ~{int(config.ATO_FRAC_KNOWN_MERCHANT * 100)}% of ATO
  transactions use a merchant from the victim's favourites (a thief who
  already knows what the owner usually buys).
- `social_engineering`: ~{int(config.SOCIAL_FRAC_KNOWN_MERCHANT * 100)}% use
  a favourite merchant and ~{int(config.SOCIAL_FRAC_LOCAL * 100)}% stay in
  the victim's home wilaya — these scams often target businesses the victim
  uses locally.
- `night_high_amount`: ~{int(config.NIGHT_FRAC_KNOWN_MERCHANT * 100)}% pay a
  merchant the payer has already used, and ~{int(config.NIGHT_FRAC_LOCAL * 100)}%
  pay a merchant in the payer's home wilaya. The rest stay unusual.
- Eval coverage: each single-payment scenario reserves
  {config.MIN_FRAUD_ROWS_PER_EVAL_PERIOD} rows for days {config.VAL_DAYS[0]}-{config.VAL_DAYS[1]}
  and the same number for days {config.TEST_DAYS[0]}-{config.TEST_DAYS[1]}
  (before the 2% label flip). Bursts reserve {config.FRAUD_BURSTS_PER_EVAL_PERIOD}
  bursts per window; mule merchants reserve {config.MULE_SPIKES_PER_EVAL_PERIOD}
  spikes per window. This keeps every scenario populated in validation and test.
These choices mean `is_new_merchant_for_payer` and `wilaya_mismatch` are NOT
perfect proxies for fraud, so the rules + model have to combine signals.

Plus 2% label noise: a few fraud rows are deliberately labelled `is_fraud=0`
to simulate real-world labelling imperfection. The original `fraud_scenario`
is kept with a `__label_noise` suffix so the audit can find them. This noise
is intentional and is not removed by the validity checks below.

## Data validity

`tests/test_data_validity.py` checks the raw file, and `merchant_age_days` on
the feature table:

- no payment is dated before its merchant's registration date;
- `merchant_age_days` is never negative;
- `transaction_id` is unique and `amount_dzd` is positive;
- coordinates, when present, lie inside the bounding box of the 58 wilaya
  centroids plus 1° (the generator jitters coordinates by a normal draw with
  standard deviation 0.05°);
- payer and merchant wilayas are names from `wilaya_weights.csv`;
- `merchant_category` is one of the eight generator categories;
- two payments by the same payer are at least 5 seconds apart.

Rows whose `fraud_scenario` ends in `__label_noise` still have to pass these
checks. The label flip (about 2% of fraud rows, `is_fraud=0`) is kept.

## 7. Legitimate look-alikes (to prevent the task from being too easy)

- **Local bias.** Each payer has 3-5 favourite merchants, roughly 90% of them
  in the payer's home wilaya (capped by the local pool). 90% of transactions
  go to favourites; the 10% explore branch also boosts same-wilaya merchants
  x{int(config.EXPLORE_LOCAL_BOOST)}. Observed legit same-wilaya rate is
  reported in `src/generate_data.py`'s printed summary.
- **Travellers.** ~5% of payers travel to another wilaya for 3-7 days —
  produces legitimate wilaya mismatches.
- **Phone changers.** ~3% of payers change phone mid-period — new `device_id`
  with otherwise normal behaviour.
- **Burst look-alikes.** ~{int(config.LEGIT_BURST_PAYER_RATE * 100)}% of
  payers occasionally make
  {config.LEGIT_BURST_TXS_MIN}-{config.LEGIT_BURST_TXS_MAX} small top-ups
  ({int(config.LEGIT_BURST_AMOUNT_MIN_DZD)}-{int(config.LEGIT_BURST_AMOUNT_MAX_DZD)} DZD)
  within 10 minutes from their usual device. This prevents the velocity-based
  rule from trivially separating fraud from legit.
- **Large legitimate purchases** emerge naturally from the log-normal tail of
  electronics and clothing.

## 8. Missingness

| Column | % missing (observed) | Design intent |
|---|---|---|
| `device_id` | {miss['device_id']:.2f}% | ~3% legit / ~5% fraud (informative). |
| `device_os` | {miss['device_os']:.2f}% | Follows `device_id`. |
| `tx_latitude` | {miss['tx_latitude']:.2f}% | ~8% legit / ~12% fraud (informative). |
| `tx_longitude` | {miss['tx_longitude']:.2f}% | Follows `tx_latitude`. |

No other column is missing by design. The audit step
([`src/audit.py`](../src/audit.py)) will verify this on the CSV.

## 9. Preprocessing

- No cleaning is applied by the generator. Imputation, scaling and encoding
  are fit on the training split only, inside a scikit-learn pipeline
  (Phase 5), per `.cursor/rules/data-cleaning.mdc`.
- The time split is enforced in training: days 1-{config.TRAIN_DAYS[1]} train,
  {config.VAL_DAYS[0]}-{config.VAL_DAYS[1]} validation, {config.TEST_DAYS[0]}-{config.TEST_DAYS[1]} test.

## 10. Ethics, privacy and licensing

- No real personal data is used or embedded. `payer_id` and `merchant_id` are
  opaque synthetic strings.
- No API keys, credentials, or secrets are stored in the dataset or the
  generator.
- Treat this dataset and all derived metrics as illustrative. Any mention in
  the pitch or app must carry the SIMULATED label.

## 11. Reproducibility

Regenerate exactly with:

```
python -m src.generate_data
```

Seed `{config.SEED}` is fixed in [`src/config.py`](../src/config.py).
"""
    config.DATASHEET_MD.write_text(md, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    config.ensure_dirs()
    rng = np.random.default_rng(config.SEED)
    start_dt = datetime.fromisoformat(config.START_DATE)

    print("[1/7] Loading wilaya weights ...")
    wilaya_names, wilaya_weights = _load_wilaya_weights()

    print("[2/7] Generating payers and merchants ...")
    payers = _generate_payers(rng, wilaya_names, wilaya_weights)
    merchants = _generate_merchants(
        rng, wilaya_names, wilaya_weights, start_dt,
        payer_wilayas=payers["payer_home_wilaya"].to_numpy(),
    )
    # Realism check: every wilaya with payers must have >=1 merchant.
    missing = sorted(
        set(payers["payer_home_wilaya"]) - set(merchants["merchant_wilaya"])
    )
    if missing:
        raise RuntimeError(f"Wilayas with payers but no merchants: {missing}")
    payer_devices = _assign_devices(rng, payers)
    favourites = _pick_favourite_merchants(rng, payers, merchants)
    travellers = _pick_travellers(rng, payers, wilaya_names)
    phone_changers = _pick_phone_changers(rng, payers)

    print("[3/7] Generating legitimate transactions ...")
    legit = _generate_legit_transactions(
        rng, payers, merchants, payer_devices, favourites,
        travellers, phone_changers, start_dt,
    )
    print(f"      legit rows (normal): {len(legit):,}")
    legit_bursts = _generate_legit_bursts(
        rng, payers, merchants, payer_devices, favourites, start_dt,
    )
    print(f"      legit rows (burst look-alikes): {len(legit_bursts):,}")
    legit = pd.concat([legit, legit_bursts], ignore_index=True)

    print("[4/7] Computing payer medians for fraud scenarios ...")
    payer_medians = _compute_payer_medians(legit)

    print("[5/7] Generating fraud scenarios ...")
    frauds = pd.concat(
        [
            _generate_fraud_bursts(rng, payers, merchants, payer_medians, start_dt),
            _generate_fraud_ato(rng, payers, merchants, payer_medians, wilaya_names, favourites, start_dt),
            _generate_fraud_mule_merchants(rng, payers, merchants, start_dt),
            _generate_fraud_tampered_qr(rng, payers, merchants, wilaya_names, start_dt),
            _generate_fraud_night(rng, payers, merchants, payer_medians, legit, start_dt),
            _generate_fraud_social(
                rng, payers, merchants, payer_medians, favourites, payer_devices, start_dt
            ),
        ],
        ignore_index=True,
    )
    print(f"      fraud rows: {len(frauds):,}")

    print("[6/7] Combining, adding ids, noise, and missingness ...")
    df = pd.concat([legit, frauds], ignore_index=True)
    df = _enforce_min_payer_gap(df)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(
        0,
        "transaction_id",
        [f"T{idx:08d}" for idx in range(len(df))],
    )
    df = _apply_label_noise(df, rng)
    df = _apply_missingness(df, rng)
    # Canonical column order.
    df = df[
        [
            "transaction_id", "timestamp", "amount_dzd",
            "payer_id", "payer_home_wilaya", "payer_account_age_days",
            "merchant_id", "merchant_category", "merchant_wilaya",
            "merchant_registration_date",
            "device_id", "device_os",
            "tx_latitude", "tx_longitude",
            "is_fraud", "fraud_scenario",
        ]
    ]
    _assert_registered_before_payment(df)
    _assert_payer_gap(df)

    print("[7/7] Writing CSV and datasheet ...")
    df.to_csv(config.RAW_TRANSACTIONS_CSV, index=False)
    write_datasheet(df, start_dt)

    print()
    print_summary(df, start_dt, wilaya_names)


if __name__ == "__main__":
    main()
