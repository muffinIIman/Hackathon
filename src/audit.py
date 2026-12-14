"""Data audit for the synthetic QR transactions (Phase 2, short version).

Follows `.cursor/rules/data-cleaning.mdc`:
  1. Report per column: dtype, missing count/%, skewness, unique count, and
     whether missingness relates to the target.
  2. Choose a cleaning strategy per column (mean/median/mode/Unknown/[MISSING]).
  3. Add `<col>_is_missing` flags where missingness may carry signal.
  4. Output the summary table BEFORE writing the Phase 5 pipeline.

The rule's note "LightGBM handles NaN natively — test whether imputation actually
improves validation score" applies equally to XGBoost's sparsity-aware split, so
the recommendation is still "defer imputation; let the model handle NaN; revisit
after the first validation score".

Run:
    python -m src.audit
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

import json
import numpy as np
import pandas as pd

from src import config


ColKind = Literal[
    "target", "id", "timestamp",
    "numeric_symmetric", "numeric_skewed",
    "categorical_low", "categorical_high",
    "date", "text",
]


# ---------------------------------------------------------------------------
# Column kind classification (hand-labelled; audit is short by design)
# ---------------------------------------------------------------------------
COLUMN_KINDS: dict[str, ColKind] = {
    "transaction_id":              "id",
    "timestamp":                   "timestamp",
    "amount_dzd":                  "numeric_skewed",
    "payer_id":                    "id",
    "payer_home_wilaya":           "categorical_high",
    "payer_account_age_days":      "numeric_skewed",
    "merchant_id":                 "id",
    "merchant_category":           "categorical_low",
    "merchant_wilaya":             "categorical_high",
    "merchant_registration_date":  "date",
    "device_id":                   "id",
    "device_os":                   "categorical_low",
    "tx_latitude":                 "numeric_symmetric",
    "tx_longitude":                "numeric_symmetric",
    "is_fraud":                    "target",
    "fraud_scenario":              "text",
}


@dataclass
class ColumnReport:
    column: str
    kind: str
    dtype: str
    n_missing: int
    pct_missing: float
    n_unique: int
    skewness: float | None
    missingness_lift_vs_fraud: float | None  # P(missing|fraud) / P(missing|legit)
    informative_missing: bool
    strategy: str
    add_missing_flag: bool
    reason: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_skew(s: pd.Series) -> float | None:
    if not pd.api.types.is_numeric_dtype(s):
        return None
    nn = s.dropna()
    if len(nn) < 3:
        return None
    try:
        return float(nn.skew())
    except Exception:
        return None


def _missingness_lift(col: pd.Series, is_fraud: pd.Series) -> float | None:
    """Return P(missing | fraud) / P(missing | legit). None if denominator is 0."""
    miss = col.isna()
    p_miss_fraud = miss[is_fraud == 1].mean() if (is_fraud == 1).any() else 0.0
    p_miss_legit = miss[is_fraud == 0].mean() if (is_fraud == 0).any() else 0.0
    if p_miss_legit == 0:
        return None if p_miss_fraud == 0 else float("inf")
    return float(p_miss_fraud / p_miss_legit)


def _decide_strategy(col: str, kind: ColKind, pct_missing: float, lift: float | None) -> tuple[str, bool, str]:
    """Return (imputation_strategy, add_missing_flag, reason)."""
    if kind == "target":
        if pct_missing > 0:
            return "drop row", False, "missing target: drop row per rule 2"
        return "n/a", False, "no missing values"
    if pct_missing == 0:
        return "n/a (no missing)", False, "no missing values"

    informative = lift is not None and (lift >= 1.2 or lift == float("inf"))

    if kind in ("numeric_symmetric",):
        base = "mean (or KNN later)"
    elif kind in ("numeric_skewed",):
        base = "median"
    elif kind in ("categorical_low", "categorical_high"):
        base = '"Unknown" category' if informative else "mode"
    elif kind == "id":
        base = '"Unknown" category'
    elif kind == "date":
        base = "median date"
    elif kind == "text":
        base = '"[MISSING]"'
    else:
        base = "n/a"

    reason_bits = [f"kind={kind}", f"missing={pct_missing:.2f}%"]
    if lift is not None and np.isfinite(lift):
        reason_bits.append(f"missing-lift(fraud/legit)={lift:.2f}")
    elif lift == float("inf"):
        reason_bits.append("missing-lift=inf (never missing on legit)")
    if informative:
        reason_bits.append("informative")

    return base, informative, "; ".join(reason_bits)


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------
def audit(df: pd.DataFrame) -> list[ColumnReport]:
    is_fraud = df["is_fraud"]
    reports: list[ColumnReport] = []
    for col in df.columns:
        kind = COLUMN_KINDS.get(col, "text")
        series = df[col]
        n_missing = int(series.isna().sum())
        pct_missing = float(series.isna().mean() * 100)
        n_unique = int(series.nunique(dropna=True))
        skew = _safe_skew(series)
        lift = _missingness_lift(series, is_fraud) if n_missing > 0 else None
        strategy, add_flag, reason = _decide_strategy(col, kind, pct_missing, lift)
        reports.append(
            ColumnReport(
                column=col,
                kind=kind,
                dtype=str(series.dtype),
                n_missing=n_missing,
                pct_missing=pct_missing,
                n_unique=n_unique,
                skewness=skew,
                missingness_lift_vs_fraud=lift,
                informative_missing=add_flag,
                strategy=strategy,
                add_missing_flag=add_flag,
                reason=reason,
            )
        )
    return reports


def print_generator_summary(df: pd.DataFrame) -> None:
    print("=" * 72)
    print("GENERATOR SUMMARY (re-printed from CSV)")
    print("=" * 72)
    fraud = df["is_fraud"] == 1
    print(f"Rows: {len(df):,}   Payers: {df['payer_id'].nunique():,}   Merchants: {df['merchant_id'].nunique():,}")
    print(f"Fraud rate (is_fraud=1): {fraud.mean():.4%}  ({fraud.sum():,} rows)")
    print("\nPer-scenario fraud counts (empty string = legitimate; __label_noise = flipped to is_fraud=0):")
    scn = df[df["fraud_scenario"].fillna("") != ""]["fraud_scenario"].fillna("").copy()
    # Normalise label-noise suffix to show both the live count and the flipped count.
    scn_root = scn.str.replace("__label_noise", "", regex=False)
    counts = scn_root.value_counts().sort_values(ascending=False)
    for name, n in counts.items():
        flipped = (scn == f"{name}__label_noise").sum()
        print(f"  {name:>22s} : {int(n):>5d}  (flipped to label 0: {int(flipped)})")
    print("\nMissing % per column:")
    for c in df.columns:
        p = df[c].isna().mean() * 100
        if p > 0:
            print(f"  {c:>28s} : {p:5.2f}%")
    print("=" * 72)


def print_audit_table(reports: list[ColumnReport]) -> None:
    print()
    print("=" * 110)
    print("AUDIT TABLE  (column | kind | dtype | missing | unique | skew | miss-lift(f/l) | strategy | flag? | reason)")
    print("=" * 110)
    header = (
        f"{'column':<28s} {'kind':<18s} {'dtype':<16s} "
        f"{'missing':>10s} {'unique':>8s} {'skew':>7s} "
        f"{'lift':>8s} {'strategy':<24s} {'flag':<5s} reason"
    )
    print(header)
    print("-" * 110)
    for r in reports:
        miss_str = f"{r.pct_missing:5.2f}% ({r.n_missing:,})"
        skew_str = f"{r.skewness:>7.2f}" if r.skewness is not None else "    -  "
        if r.missingness_lift_vs_fraud is None:
            lift_str = "    -   "
        elif r.missingness_lift_vs_fraud == float("inf"):
            lift_str = "    inf "
        else:
            lift_str = f"{r.missingness_lift_vs_fraud:>7.2f} "
        flag_str = "yes" if r.add_missing_flag else "no"
        print(
            f"{r.column:<28s} {r.kind:<18s} {r.dtype:<16s} "
            f"{miss_str:>10s} {r.n_unique:>8d} {skew_str:>7s} "
            f"{lift_str:>8s} {r.strategy:<24s} {flag_str:<5s} {r.reason}"
        )
    print("=" * 110)


def write_audit_report(reports: list[ColumnReport], out_path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(r) for r in reports]
    # Replace inf with the JSON-safe string "inf" so the file stays portable.
    for row in payload:
        v = row["missingness_lift_vs_fraud"]
        if v is None:
            continue
        if not np.isfinite(v):
            row["missingness_lift_vs_fraud"] = "inf"
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def main() -> None:
    csv_path = config.RAW_TRANSACTIONS_CSV
    if not csv_path.exists():
        raise SystemExit(
            f"CSV not found at {csv_path}. Run `python -m src.generate_data` first."
        )
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    print_generator_summary(df)
    reports = audit(df)
    print_audit_table(reports)

    out = config.PROCESSED_DIR / "audit_report.json"
    write_audit_report(reports, out)

    print()
    print("Decision:")
    print("  No imputation will be applied before Phase 5. XGBoost's sparsity-aware")
    print("  split handles NaN natively; we will test whether imputation actually")
    print("  improves the validation PR-AUC in Phase 5 (per the data-cleaning rule).")
    print("  Features Phase 3 will add `<col>_is_missing` flags for columns marked")
    print("  'flag=yes' in the table above (device_id, device_os, tx_latitude,")
    print("  tx_longitude).")
    print(f"\n  Audit JSON written to: {out}")


if __name__ == "__main__":
    main()
