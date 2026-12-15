"""Central configuration: paths, seed, split days, generator + rule parameters.

Keep this file pure (no heavy imports). Every other module imports from here so
that paths, seeds and thresholds are defined in exactly one place.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
REFERENCE_DIR: Path = DATA_DIR / "reference"

MODELS_DIR: Path = PROJECT_ROOT / "models"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

RAW_TRANSACTIONS_CSV: Path = RAW_DIR / "transactions.csv"
DATASHEET_MD: Path = DATA_DIR / "DATASHEET.md"

WILAYA_WEIGHTS_CSV: Path = REFERENCE_DIR / "wilaya_weights.csv"
CALIBRATION_MD: Path = REFERENCE_DIR / "calibration.md"

APP_DB: Path = DATA_DIR / "app.db"

MODEL_PKL: Path = MODELS_DIR / "model.pkl"
MODEL_JSON: Path = MODELS_DIR / "model.json"
FEATURE_LIST_JSON: Path = MODELS_DIR / "feature_list.json"
XGB_METRICS_JSON: Path = MODELS_DIR / "xgb_metrics.json"
PREPROCESS_JSON: Path = MODELS_DIR / "preprocess.json"
THRESHOLDS_JSON: Path = MODELS_DIR / "thresholds.json"
COMBINED_VAL_METRICS_JSON: Path = MODELS_DIR / "combined_val_metrics.json"
MODEL_VERSION_TXT: Path = MODELS_DIR / "model_version.txt"
CATEGORY_STATS_PKL: Path = PROCESSED_DIR / "category_stats.pkl"
METRICS_JSON: Path = MODELS_DIR / "metrics.json"
BASELINE_METRICS_JSON: Path = MODELS_DIR / "baseline_metrics.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42

# ---------------------------------------------------------------------------
# Time split (days are 1-indexed, inclusive on both ends)
# ---------------------------------------------------------------------------
N_DAYS: int = 90
TRAIN_DAYS: tuple[int, int] = (1, 60)
VAL_DAYS: tuple[int, int] = (61, 75)
TEST_DAYS: tuple[int, int] = (76, 90)

# ---------------------------------------------------------------------------
# Synthetic generator parameters (brief Phase 1)
# ---------------------------------------------------------------------------
N_PAYERS: int = 12_000                 # v2: 2.4× the v1 population of 5_000
N_MERCHANTS: int = 3_600               # v2: 2.4× the v1 pool of 1_500
MIN_MERCHANTS_PER_PAYER_WILAYA: int = 2
TARGET_N_TRANSACTIONS: int = 430_000   # v2: ~0.4 tx/payer/day × 12_000 × 90 days
FRAUD_RATE: float = 0.008              # ~0.8%
LABEL_NOISE_RATE: float = 0.02         # 2% of fraud labels flipped to 0

# Favourites + local bias (realism pass): target ~80-85% of legit payments in
# the payer's home wilaya.
FAVOURITE_TARGET_LOCAL_SHARE: float = 0.90   # aim 90% of favourites local when pool allows
TX_FAVOURITE_SHARE: float = 0.90             # 90% of txs pick from favourites
EXPLORE_LOCAL_BOOST: float = 5.0             # non-favourite picks: 5x weight for same-wilaya

# Fraud-scenario realism knobs (so scenarios do not look trivially different
# from legit traffic on their own single features).
SOCIAL_FRAC_KNOWN_MERCHANT: float = 0.40   # social_engineering: 40% at a favourite
SOCIAL_FRAC_LOCAL: float = 0.70            # social_engineering: 70% at a same-wilaya merchant
ATO_FRAC_KNOWN_MERCHANT: float = 0.30      # account_takeover: 30% at a favourite
NIGHT_FRAC_KNOWN_MERCHANT: float = 0.30    # night_high_amount: 30% at a merchant already paid
NIGHT_FRAC_LOCAL: float = 0.40             # night_high_amount: 40% at a home-wilaya merchant
# Distinct merchants a payer has already paid are only ~72% local: favourites
# are ~90% local, but one-off visits elsewhere dilute that set. Unknown night
# rows are therefore local at this rate so the marginal stays near 40%:
#   0.30 * 0.72 + 0.70 * 0.26 ≈ 0.40
NIGHT_UNKNOWN_LOCAL_RATE: float = 0.26

# Before the 2% label flip, every scenario places at least this many fraud rows
# in validation and the same number in test (15-day windows). v2 scales the v1
# reservations by 2.4 so the fraud rate stays ~0.8–0.9% on the larger population.
# Bursts are 5-8 payments. Mule spikes hit 40-61 payers each.
MIN_FRAUD_ROWS_PER_EVAL_PERIOD: int = 120
FRAUD_BURSTS_PER_EVAL_PERIOD: int = 29
MULE_SPIKES_PER_EVAL_PERIOD: int = 5

# Legit burst look-alikes: ~1% of payers occasionally make 3-6 small top-ups
# within 10 min from their usual device.
LEGIT_BURST_PAYER_RATE: float = 0.01
LEGIT_BURST_PER_PAYER_MIN: int = 1
LEGIT_BURST_PER_PAYER_MAX: int = 3
LEGIT_BURST_TXS_MIN: int = 3
LEGIT_BURST_TXS_MAX: int = 6
LEGIT_BURST_AMOUNT_MIN_DZD: float = 100.0
LEGIT_BURST_AMOUNT_MAX_DZD: float = 800.0

# Missingness rates (slightly higher on fraud so missingness is informative).
P_DEVICE_MISSING_LEGIT: float = 0.03
P_DEVICE_MISSING_FRAUD: float = 0.05
P_LOCATION_MISSING_LEGIT: float = 0.08
P_LOCATION_MISSING_FRAUD: float = 0.12

# Calendar window for the 90-day synthetic period.
# Dates are abstract ("day 1..90"); we anchor them to real dates only so the
# CSV has readable timestamps. The plan's uplift window sits in days 30-50.
START_DATE: str = "2026-09-15"
UPLIFT_DAYS: tuple[int, int] = (30, 50)   # Ramadan/Eid-style spending bump
UPLIFT_MULTIPLIER: float = 1.25           # +25% transaction volume during uplift
FRIDAY_MULTIPLIER: float = 0.80           # quieter Fridays
MONTH_START_MULTIPLIER: float = 1.20      # days 1-3 of each 30-day block
TREND_END_MULTIPLIER: float = 1.15        # linear growth from day 1 to day 90

# ---------------------------------------------------------------------------
# Rule parameters (used in Phase 4)
# ---------------------------------------------------------------------------
BURST_WINDOW_MIN: int = 10
BURST_MIN_TXS: int = 5          # TOTAL payments in the window including the current tx
ATO_AMOUNT_MULT: float = 5.0
# Validation grid on days 61–75: age in {7, 14} × new payers in {20, 30, 40}.
# Every tighter cell dropped fraud this rule catches on payments the model approved.
YOUNG_MERCHANT_MAX_AGE_DAYS: int = 14
YOUNG_MERCHANT_MIN_NEW_PAYERS_24H: int = 20
HARD_BLOCK_AMOUNT_DZD: float = 20_000.0   # dropped from 50k to be sensitive enough to measure
NIGHT_START_HOUR: int = 1
NIGHT_END_HOUR: int = 5

# ---------------------------------------------------------------------------
# Threshold placeholders (set by Phase 5 and persisted to THRESHOLDS_JSON)
# ---------------------------------------------------------------------------
DEFAULT_REVIEW_THRESHOLD: float = 0.30
DEFAULT_BLOCK_THRESHOLD: float = 0.80
MAX_REVIEW_RATE_ON_VAL: float = 0.02
BLOCK_PRECISION_FLOOR_ON_VAL: float = 0.90   # coach constraint: block-severity rules must hit >=90% precision on val

# ---------------------------------------------------------------------------
# Model inputs. is_fraud and fraud_scenario are never features.
# merchant_category is one-hot encoded beside this list, not inside it.
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = [
    "payer_cnt_10min",
    "payer_cnt_1h",
    "payer_cnt_24h",
    "payer_amt_sum_1h",
    "secs_since_prev_payer_tx",
    "payer_distinct_devices_24h",
    "is_new_device_for_payer",
    "device_id_is_missing",
    "amount_over_payer_median",
    "amount_zscore_within_category",
    "distance_from_home_km",
    "wilaya_mismatch",
    "location_is_missing",
    "merchant_age_days",
    "merchant_new_payers_24h",
    "is_new_merchant_for_payer",
    "hour",
    "is_night",
    "day_of_week",
    "hour_deviation_from_payer_usual",
]


# Local assistant chat model. The client is pinned to 127.0.0.1 in src/rag/settings.py.
RAG_CHAT_MODEL: str = "qwen2.5:3b"


def ensure_dirs() -> None:
    """Create any missing output directories. Safe to call repeatedly."""
    for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, REFERENCE_DIR, MODELS_DIR, TESTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
