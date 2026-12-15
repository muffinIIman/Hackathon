"""Fill the decision log from a slice of the synthetic test period.

Days 76–80 are scored, including every fraud payment in those days.
Odd-numbered review cases stay open for the analyst queue. Even-numbered
ones receive a simulated disposition.
History for each call is every earlier payment by that payer or at that
merchant. ``score_payment`` only reads those rows, and the score matches
passing the entire earlier log. Dispositions on review cases are simulated
from the known ``is_fraud`` label.

The model, thresholds, and rules are not modified.

Run (local CPU, project venv):
    python -m src.seed_db
"""
from __future__ import annotations

import json
from collections import defaultdict

import pandas as pd

from src import config
from src.db import get_metrics, init_db, log_decision, record_disposition
from src.scoring import _day_index, score_payment
from src.watch import ensure_watch_stage

_SAMPLE_DAYS = (76, 77, 78, 79, 80)


def _history_indexes(raw: pd.DataFrame) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    payer_index: dict[str, list[int]] = defaultdict(list)
    merchant_index: dict[str, list[int]] = defaultdict(list)
    for i, (payer_id, merchant_id) in enumerate(zip(raw["payer_id"], raw["merchant_id"])):
        payer_index[payer_id].append(i)
        merchant_index[merchant_id].append(i)
    return payer_index, merchant_index


def _history_before(
    raw: pd.DataFrame,
    payer_index: dict[str, list[int]],
    merchant_index: dict[str, list[int]],
    row: pd.Series,
) -> pd.DataFrame:
    indexes = payer_index[row["payer_id"]] + merchant_index[row["merchant_id"]]
    history = raw.iloc[indexes]
    history = history.loc[history["timestamp"] < row["timestamp"]]
    return history.drop_duplicates(subset=["transaction_id"])


def seed(path=None) -> dict:
    """Recreate the log, score the sample, and write simulated review dispositions."""
    db_path = config.APP_DB if path is None else path
    if db_path.exists():
        db_path.unlink()
    init_db(db_path)

    raw = pd.read_csv(
        config.RAW_TRANSACTIONS_CSV,
        parse_dates=["timestamp", "merchant_registration_date"],
    )
    raw["day"] = _day_index(raw["timestamp"])
    raw = raw.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    sample = raw.loc[raw["day"].isin(_SAMPLE_DAYS)].copy()
    if sample.empty:
        raise RuntimeError(f"No payments on test days {_SAMPLE_DAYS}.")
    fraud_n = int((sample["is_fraud"] == 1).sum())
    print(
        f"Scoring days {_SAMPLE_DAYS[0]}–{_SAMPLE_DAYS[-1]}: "
        f"{len(sample):,} payments, {fraud_n:,} labelled fraud. "
        "Review dispositions will be simulated."
    )
    payer_index, merchant_index = _history_indexes(raw)

    logged = 0
    reviews = 0
    for _, row in sample.iterrows():
        payment = row.drop(labels=["day"]).to_dict()
        history = _history_before(raw, payer_index, merchant_index, row)
        result = score_payment(payment, history)
        log_decision(result, payment, path=db_path)
        if result["decision"] == "review":
            reviews += 1
            # Leave odd reviews open so the analyst queue has cases.
            if reviews % 2 == 0:
                label = int(row["is_fraud"])
                record_disposition(
                    result["transaction_id"],
                    "confirmed_fraud" if label == 1 else "legitimate",
                    analyst="simulated",
                    note="Simulated from the synthetic is_fraud label. Not a human review.",
                    is_simulated=1,
                    path=db_path,
                )
        logged += 1
        if logged % 1000 == 0:
            print(f"  logged {logged:,} / {len(sample):,}", flush=True)

    ensure_watch_stage(db_path)
    metrics = get_metrics(db_path)
    print()
    print("get_metrics()")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    seed()


if __name__ == "__main__":
    main()
