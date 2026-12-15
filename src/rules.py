"""Transparent business rules for QR payment fraud (Phase 4).

Four rules are implemented. Each rule returns a ``RuleOutcome`` containing
``(fired, text)``. Rule severities (``review`` vs ``block``) are **assigned in
two stages**:

1. Each rule declares its ``intended_severity`` in the ``RULES`` registry
   (what the analyst wants it to do).
2. ``evaluate_rules`` measures each rule's precision on the **validation
   period** (days 61-75). Any rule whose intended severity is ``block`` but
   whose validation precision is below ``config.BLOCK_PRECISION_FLOOR_ON_VAL``
   (default 90%) is downgraded to ``review`` and the result is saved to
   ``models/rule_severities.json`` for the live scoring path to load.

The final decision is the most severe of (model decision, max rule severity).

All rule thresholds are configurable through :mod:`src.config`.

Run:
    python -m src.rules
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from src import config


Severity = Literal["review", "block"]


@dataclass
class RuleOutcome:
    fired: bool
    text: str
    key: str = ""
    params: dict | None = None


@dataclass
class Rule:
    name: str
    intended_severity: Severity
    description: str
    check: Callable[[dict, dict], RuleOutcome]


# ---------------------------------------------------------------------------
# Individual rule checks (operate on one payment + its computed features)
# ---------------------------------------------------------------------------
def _get_feat(features: dict, key: str, default=0.0) -> float:
    v = features.get(key, default)
    try:
        return float(v) if not pd.isna(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _check_burst(payment: dict, features: dict) -> RuleOutcome:
    # `payer_cnt_10min` counts strictly-past payments. The guide's "5+ payments
    # in 10 min" includes the current one, so the count threshold is
    # BURST_MIN_TXS - 1. The current payment must also be from a new device.
    cnt = _get_feat(features, "payer_cnt_10min")
    is_new_device = _get_feat(features, "is_new_device_for_payer")
    if cnt >= (config.BURST_MIN_TXS - 1) and is_new_device == 1.0:
        count = int(cnt) + 1
        window = config.BURST_WINDOW_MIN
        return RuleOutcome(
            True,
            f"{count} payments in the last {window} minutes from a new device",
            "reason.rule.burst",
            {"count": count, "window": window},
        )
    return RuleOutcome(False, "")


def _check_ato(payment: dict, features: dict) -> RuleOutcome:
    is_new_device = _get_feat(features, "is_new_device_for_payer")
    mismatch = _get_feat(features, "wilaya_mismatch")
    amt_ratio = _get_feat(features, "amount_over_payer_median")
    if (
        is_new_device == 1.0
        and mismatch == 1.0
        and amt_ratio > config.ATO_AMOUNT_MULT
    ):
        ratio = f"{amt_ratio:.1f}"
        return RuleOutcome(
            True,
            f"New device, different wilaya, amount {ratio}x this "
            f"payer's usual spending",
            "reason.rule.ato",
            {"ratio": ratio},
        )
    return RuleOutcome(False, "")


def _check_young_merchant_spike(payment: dict, features: dict) -> RuleOutcome:
    age = _get_feat(features, "merchant_age_days", default=9_999.0)
    new_payers = _get_feat(features, "merchant_new_payers_24h")
    if (
        age < config.YOUNG_MERCHANT_MAX_AGE_DAYS
        and new_payers >= config.YOUNG_MERCHANT_MIN_NEW_PAYERS_24H
    ):
        days = int(age)
        payers = int(new_payers)
        return RuleOutcome(
            True,
            f"Merchant registered {days} days ago with {payers} "
            f"new first-time payers in the last 24 hours",
            "reason.rule.young",
            {"days": days, "payers": payers},
        )
    return RuleOutcome(False, "")


def _check_hard_block(payment: dict, features: dict) -> RuleOutcome:
    amount = float(payment.get("amount_dzd", 0.0) or 0.0)
    is_new_device = _get_feat(features, "is_new_device_for_payer")
    is_night = _get_feat(features, "is_night")
    if (
        amount > config.HARD_BLOCK_AMOUNT_DZD
        and is_new_device == 1.0
        and is_night == 1.0
    ):
        amount_text = f"{amount:,.0f}"
        start = f"{config.NIGHT_START_HOUR:02d}"
        end = f"{config.NIGHT_END_HOUR:02d}"
        return RuleOutcome(
            True,
            f"Large night-time payment ({amount_text} DZD) from a new device "
            f"between {start}:00 and {end}:00",
            "reason.rule.hard_block",
            {"amount": amount_text, "start": start, "end": end},
        )
    return RuleOutcome(False, "")


RULES: dict[str, Rule] = {
    "BURST": Rule(
        "BURST", "review",
        f">= {config.BURST_MIN_TXS} payments in {config.BURST_WINDOW_MIN} min from a new device",
        _check_burst,
    ),
    "ATO": Rule(
        "ATO", "review",
        f"New device + wilaya mismatch + amount > {config.ATO_AMOUNT_MULT}x payer median",
        _check_ato,
    ),
    "YOUNG_MERCHANT_SPIKE": Rule(
        "YOUNG_MERCHANT_SPIKE", "review",
        f"Merchant < {config.YOUNG_MERCHANT_MAX_AGE_DAYS} days old with "
        f">={config.YOUNG_MERCHANT_MIN_NEW_PAYERS_24H} new payers in 24h",
        _check_young_merchant_spike,
    ),
    "HARD_BLOCK": Rule(
        "HARD_BLOCK", "block",
        f"Amount > {config.HARD_BLOCK_AMOUNT_DZD:,.0f} DZD + new device + "
        f"night ({config.NIGHT_START_HOUR:02d}:00-{config.NIGHT_END_HOUR:02d}:00)",
        _check_hard_block,
    ),
}


# ---------------------------------------------------------------------------
# Runtime: called by score_payment
# ---------------------------------------------------------------------------
def load_rule_severities() -> dict[str, Severity]:
    """Return the per-rule allowed severity, falling back to each rule's intent."""
    path = config.MODELS_DIR / "rule_severities.json"
    if not path.exists():
        return {name: rule.intended_severity for name, rule in RULES.items()}
    with open(path) as f:
        raw = json.load(f)
    return {
        name: ("block" if raw.get(name, "").startswith("block") else "review")
        for name in RULES
    }


def apply_rules(payment: dict, features: dict) -> list[dict[str, Any]]:
    """Return a list of fired-rule dicts, each ``{name, severity, text}``."""
    severities = load_rule_severities()
    out: list[dict[str, Any]] = []
    for name, rule in RULES.items():
        outcome = rule.check(payment, features)
        if outcome.fired:
            row: dict[str, Any] = {
                "name": name,
                "severity": severities[name],
                "text": outcome.text,
            }
            if outcome.key:
                row["key"] = outcome.key
                row["params"] = dict(outcome.params or {})
            out.append(row)
    return out


def max_severity(fired: list[dict[str, Any]]) -> Severity | None:
    """Return the most severe severity among fired rules (block > review), else None."""
    if any(r["severity"] == "block" for r in fired):
        return "block"
    if any(r["severity"] == "review" for r in fired):
        return "review"
    return None


# ---------------------------------------------------------------------------
# Batch evaluation (vectorized)
# ---------------------------------------------------------------------------
def apply_rules_vectorized(
    payments: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    """Return a DataFrame with one boolean column per rule ("<RULE>_fired")."""
    out = pd.DataFrame(index=features.index)
    is_new = features["is_new_device_for_payer"]
    out["BURST_fired"] = (
        (features["payer_cnt_10min"] >= (config.BURST_MIN_TXS - 1))
        & (is_new == 1)
    )
    out["ATO_fired"] = (
        (is_new == 1)
        & (features["wilaya_mismatch"] == 1)
        & (features["amount_over_payer_median"] > config.ATO_AMOUNT_MULT)
    )
    out["YOUNG_MERCHANT_SPIKE_fired"] = (
        (features["merchant_age_days"] < config.YOUNG_MERCHANT_MAX_AGE_DAYS)
        & (features["merchant_new_payers_24h"] >= config.YOUNG_MERCHANT_MIN_NEW_PAYERS_24H)
    )
    out["HARD_BLOCK_fired"] = (
        (payments["amount_dzd"].to_numpy() > config.HARD_BLOCK_AMOUNT_DZD)
        & (is_new == 1).to_numpy()
        & (features["is_night"] == 1).to_numpy()
    )
    # Treat NaN comparisons as "did not fire".
    return out.fillna(False).astype(bool)


def evaluate_rules(
    payments: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Compute per-rule precision, recall, n_flagged on the given slice and
    decide the allowed severity for each rule.

    `labels` is the ``is_fraud`` series for the same rows (0/1).
    """
    fired = apply_rules_vectorized(payments, features)
    y = labels.to_numpy().astype(int)

    results: dict[str, dict[str, Any]] = {}
    for rule_name, rule in RULES.items():
        col = f"{rule_name}_fired"
        f = fired[col].to_numpy().astype(bool)
        n_flagged = int(f.sum())
        tp = int(((f) & (y == 1)).sum())
        fp = int(((f) & (y == 0)).sum())
        fn = int(((~f) & (y == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        intended = rule.intended_severity
        if intended == "block" and precision < config.BLOCK_PRECISION_FLOOR_ON_VAL:
            allowed: Severity = "review"
            allowed_label = (
                f"review (downgraded: precision {precision:.1%} < "
                f"{config.BLOCK_PRECISION_FLOOR_ON_VAL:.0%})"
            )
        else:
            allowed = intended
            allowed_label = intended

        results[rule_name] = {
            "intended_severity": intended,
            "allowed_severity": allowed,
            "allowed_label": allowed_label,
            "precision": precision,
            "recall": recall,
            "n_flagged": n_flagged,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "description": rule.description,
        }
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _day_of_period(ts: pd.Series, start_dt: pd.Timestamp) -> pd.Series:
    return ((ts - start_dt).dt.days + 1).astype(int)


def _print_rule_table(results: dict[str, dict[str, Any]], val_n: int, val_frauds: int) -> None:
    print()
    print("=" * 110)
    print(
        f"RULES on VALIDATION period (days {config.VAL_DAYS[0]}-{config.VAL_DAYS[1]}): "
        f"{val_n:,} rows, {val_frauds:,} fraud. Block precision floor = "
        f"{config.BLOCK_PRECISION_FLOOR_ON_VAL:.0%}."
    )
    print("=" * 110)
    header = (
        f"{'rule':<22s} {'intended':<8s} {'allowed':<40s} "
        f"{'n_flag':>8s} {'TP':>6s} {'FP':>6s} {'prec':>7s} {'recall':>7s}"
    )
    print(header)
    print("-" * 110)
    for name, r in results.items():
        allowed_short = r["allowed_label"][:40]
        print(
            f"{name:<22s} {r['intended_severity']:<8s} {allowed_short:<40s} "
            f"{r['n_flagged']:>8d} {r['tp']:>6d} {r['fp']:>6d} "
            f"{r['precision']:>7.2%} {r['recall']:>7.2%}"
        )
    print("=" * 110)
    print("\nRule definitions (all thresholds configurable in src/config.py):")
    for name, rule in RULES.items():
        print(f"  {name:<22s}: {rule.description}")


def main() -> None:
    import pickle
    config.ensure_dirs()

    feat_path = config.PROCESSED_DIR / "features.pkl"
    raw_path = config.RAW_TRANSACTIONS_CSV
    if not feat_path.exists():
        raise SystemExit(f"{feat_path} not found; run `python -m src.features` first.")
    if not raw_path.exists():
        raise SystemExit(f"{raw_path} not found; run `python -m src.generate_data` first.")

    print(f"Loading features: {feat_path}")
    feat = pd.read_pickle(feat_path)
    print(f"Loading raw:      {raw_path}")
    raw = pd.read_csv(raw_path, parse_dates=["timestamp"])
    # Align raw to features by transaction_id (both share the same ordering, but be safe).
    raw = raw.set_index("transaction_id").loc[feat["transaction_id"].to_numpy()].reset_index()
    assert len(raw) == len(feat)

    start_dt = pd.Timestamp(config.START_DATE)
    day = _day_of_period(feat["timestamp"], start_dt)
    val_mask = (day >= config.VAL_DAYS[0]) & (day <= config.VAL_DAYS[1])
    val_mask = val_mask.to_numpy()

    feat_val = feat.loc[val_mask].reset_index(drop=True)
    raw_val = raw.loc[val_mask].reset_index(drop=True)
    labels = feat_val["is_fraud"].astype(int)

    results = evaluate_rules(raw_val, feat_val, labels)
    _print_rule_table(results, len(feat_val), int(labels.sum()))

    # Persist severities for the live scoring path.
    out = config.MODELS_DIR / "rule_severities.json"
    serialisable = {name: r["allowed_label"] for name, r in results.items()}
    with open(out, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"\nSaved allowed severities to: {out}")


if __name__ == "__main__":
    main()
