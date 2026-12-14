"""Decision log: queue, dispositions, and metrics stay distinct.

Uses a temporary database. The saved model and data/app.db are not touched.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.db import get_metrics, get_review_queue, list_decisions, log_decision, record_disposition


def _result(transaction_id: str, decision: str, score: float) -> dict:
    return {
        "transaction_id": transaction_id,
        "scored_at": "2026-12-14T12:00:00+00:00",
        "decision": decision,
        "score": score,
        "model_decision": decision,
        "rules_fired": [],
        "reasons": ["Amount is 2.0× this payer's usual"],
        "model_version": "test",
        "thresholds_used": {"review_threshold": 0.5, "block_threshold": 0.9},
        "latency_ms": 1.0,
    }


def _payment(transaction_id: str, is_fraud: int) -> dict:
    return {
        "transaction_id": transaction_id,
        "payer_id": "P1",
        "merchant_id": "M1",
        "amount_dzd": 100.0,
        "is_fraud": is_fraud,
    }


def test_review_queue_is_highest_score_first_and_disposition_closes_it(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    log_decision(_result("T_LOW", "review", 0.2), _payment("T_LOW", 1), path=db)
    log_decision(_result("T_HIGH", "review", 0.9), _payment("T_HIGH", 1), path=db)
    log_decision(_result("T_OK", "approve", 0.99), _payment("T_OK", 0), path=db)

    queue = get_review_queue(db)
    assert [row["transaction_id"] for row in queue] == ["T_HIGH", "T_LOW"]

    record_disposition("T_HIGH", "confirmed_fraud", analyst="amina", note="checked", path=db)
    queue = get_review_queue(db)
    assert [row["transaction_id"] for row in queue] == ["T_LOW"]
    listed = list_decisions({"decision": "review"}, path=db)
    assert {row["transaction_id"] for row in listed} == {"T_HIGH", "T_LOW"}


def test_is_simulated_is_stored(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    log_decision(_result("T1", "review", 0.6), _payment("T1", 0), path=db)
    record_disposition(
        "T1",
        "legitimate",
        analyst="simulated",
        is_simulated=1,
        path=db,
    )
    import sqlite3

    row = sqlite3.connect(db).execute(
        "SELECT is_simulated, analyst, disposition FROM dispositions"
    ).fetchone()
    assert row == (1, "simulated", "legitimate")


def test_metrics_keep_flagged_separate_from_confirmed(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    log_decision(_result("T_FLAGGED_FRAUD", "review", 0.7), _payment("T_FLAGGED_FRAUD", 1), path=db)
    log_decision(_result("T_FLAGGED_LEGIT", "block", 0.95), _payment("T_FLAGGED_LEGIT", 0), path=db)
    log_decision(_result("T_APPROVED_FRAUD", "approve", 0.1), _payment("T_APPROVED_FRAUD", 1), path=db)

    record_disposition("T_FLAGGED_FRAUD", "confirmed_fraud", analyst="amina", is_simulated=0, path=db)
    record_disposition("T_FLAGGED_LEGIT", "legitimate", analyst="simulated", is_simulated=1, path=db)

    metrics = get_metrics(db)
    assert metrics["by_decision"] == {"approve": 1, "review": 1, "block": 1}
    assert metrics["flagged_review_or_block"] == 2
    assert metrics["confirmed_fraud_from_dispositions"] == 1
    assert metrics["known_label_fraud"] == 2
    assert metrics["flagged_review_or_block"] != metrics["confirmed_fraud_from_dispositions"]
    assert metrics["legit_wrongly_flagged"] == 1
    assert metrics["flagged_confirmed_by_known_label"] == 1
    assert metrics["fraud_missed_known_label"] == 1
    assert metrics["confirmed_fraud_disposition_human"] == 1
    assert metrics["confirmed_fraud_disposition_simulated"] == 0
    assert metrics["dispositions_human"]["confirmed_fraud"] == 1
    assert metrics["dispositions_simulated"]["legitimate"] == 1
    assert metrics["dispositions_simulated"]["confirmed_fraud"] == 0
    assert metrics["dispositions_human"]["legitimate"] == 0


def test_transaction_id_cannot_be_logged_twice(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    log_decision(_result("T1", "review", 0.4), _payment("T1", 1), path=db)
    with pytest.raises(ValueError, match="already logged"):
        log_decision(_result("T1", "block", 0.99), _payment("T1", 1), path=db)
