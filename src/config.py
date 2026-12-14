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
FEATURE_LIST_JSON: Path = MODELS_DIR / "feature_list.json"
THRESHOLDS_JSON: Path = MODELS_DIR / "thresholds.json"
MODEL_VERSION_TXT: Path = MODELS_DIR / "model_version.txt"
METRICS_JSON: Path = MODELS_DIR / "metrics.json"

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
N_PAYERS: int = 5_000
N_MERCHANTS: int = 400
TARGET_N_TRANSACTIONS: int = 180_000  # inside the 150k-200k band
FRAUD_RATE: float = 0.008             # ~0.8%
LABEL_NOISE_RATE: float = 0.02        # 2% of fraud labels flipped to 0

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
BURST_MIN_TXS: int = 5
ATO_AMOUNT_MULT: float = 5.0
YOUNG_MERCHANT_MAX_AGE_DAYS: int = 14
YOUNG_MERCHANT_MIN_NEW_PAYERS_24H: int = 20
HARD_BLOCK_AMOUNT_DZD: float = 50_000.0
NIGHT_START_HOUR: int = 1
NIGHT_END_HOUR: int = 5

# ---------------------------------------------------------------------------
# Threshold placeholders (set by Phase 5 and persisted to THRESHOLDS_JSON)
# ---------------------------------------------------------------------------
DEFAULT_REVIEW_THRESHOLD: float = 0.30
DEFAULT_BLOCK_THRESHOLD: float = 0.80
MAX_REVIEW_RATE_ON_VAL: float = 0.02
BLOCK_PRECISION_FLOOR_ON_VAL: float = 0.80


def ensure_dirs() -> None:
    """Create any missing output directories. Safe to call repeatedly."""
    for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, REFERENCE_DIR, MODELS_DIR, TESTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
