"""SQLite decision log and analyst dispositions.

The file is ``data/app.db``. Dispositions are not model labels: a simulated
analyst record and a known synthetic ``is_fraud`` label are counted apart
from each other, and apart from payments the model only flagged.

Run (local CPU, project venv):
    python -m src.db
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src import config

_DECISIONS = ("approve", "review", "block")
_DISPOSITIONS = ("confirmed_fraud", "legitimate", "escalated")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    transaction_id TEXT NOT NULL UNIQUE,
    scored_at TEXT NOT NULL,
    payer_id TEXT NOT NULL,
    merchant_id TEXT NOT NULL,
    amount_dzd REAL NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approve', 'review', 'block')),
    score REAL NOT NULL,
    model_decision TEXT NOT NULL CHECK (model_decision IN ('approve', 'review', 'block')),
    rules_fired_json TEXT NOT NULL,
    reasons_json TEXT NOT NULL,
    payment_json TEXT NOT NULL,
    model_version TEXT NOT NULL,
    thresholds_json TEXT NOT NULL,
    latency_ms REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS dispositions (
    id INTEGER PRIMARY KEY,
    decision_id INTEGER NOT NULL REFERENCES decisions(id),
    transaction_id TEXT NOT NULL,
    disposition TEXT NOT NULL CHECK (
        disposition IN ('confirmed_fraud', 'legitimate', 'escalated')
    ),
    analyst TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    decided_at TEXT NOT NULL,
    is_simulated INTEGER NOT NULL CHECK (is_simulated IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_decisions_decision ON decisions(decision);
CREATE INDEX IF NOT EXISTS idx_dispositions_decision_id ON dispositions(decision_id);
"""


def _db_path(path: Path | None) -> Path:
    return config.APP_DB if path is None else Path(path)


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, np.generic):
        if isinstance(value, np.floating) and math.isnan(float(value)):
            return None
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat) and not isinstance(value, (str, bytes)):
        try:
            return isoformat()
        except TypeError:
            pass
    return value


def _dumps(value: Any) -> str:
    return json.dumps(_json_ready(value), separators=(",", ":"))


def _loads(text: str) -> Any:
    return json.loads(text)


def init_db(path: Path | None = None) -> Path:
    """Create the decision log and the disposition table if they are missing."""
    db_path = _db_path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA)
    return db_path


def count_decisions(path: Path | None = None) -> int:
    """How many scored payments are stored. Missing file counts as zero."""
    db_path = _db_path(path)
    if not db_path.is_file():
        return 0
    try:
        with _connect(db_path) as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM decisions").fetchone()
    except sqlite3.Error:
        return 0
    if row is None:
        return 0
    return int(row["n"])


def log_decision(result: dict, payment: dict, *, path: Path | None = None) -> int:
    """Store one ``score_payment`` result and the payment it scored.

    A transaction_id that is already in the log is rejected.
    """
    missing = [
        key
        for key in (
            "transaction_id",
            "scored_at",
            "decision",
            "score",
            "model_decision",
            "rules_fired",
            "reasons",
            "model_version",
            "thresholds_used",
            "latency_ms",
        )
        if key not in result
    ]
    if missing:
        raise ValueError(f"score result is missing fields: {missing}.")
    for key in ("transaction_id", "payer_id", "merchant_id", "amount_dzd"):
        if key not in payment:
            raise ValueError(f"payment is missing {key}.")
    transaction_id = str(result["transaction_id"])
    if str(payment["transaction_id"]) != transaction_id:
        raise ValueError("payment transaction_id does not match the score result.")
    if result["decision"] not in _DECISIONS or result["model_decision"] not in _DECISIONS:
        raise ValueError("decision must be approve, review, or block.")

    db_path = init_db(path)
    row = (
        transaction_id,
        str(result["scored_at"]),
        str(payment["payer_id"]),
        str(payment["merchant_id"]),
        float(payment["amount_dzd"]),
        str(result["decision"]),
        float(result["score"]),
        str(result["model_decision"]),
        _dumps(result["rules_fired"]),
        _dumps(result["reasons"]),
        _dumps(payment),
        str(result["model_version"]),
        _dumps(result["thresholds_used"]),
        float(result["latency_ms"]),
    )
    try:
        with _connect(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO decisions (
                    transaction_id, scored_at, payer_id, merchant_id, amount_dzd,
                    decision, score, model_decision, rules_fired_json, reasons_json,
                    payment_json, model_version, thresholds_json, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                row,
            )
            return int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"transaction_id {transaction_id} is already logged.") from exc


def _row_to_decision(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["rules_fired"] = _loads(item.pop("rules_fired_json"))
    item["reasons"] = _loads(item.pop("reasons_json"))
    item["payment"] = _loads(item.pop("payment_json"))
    item["thresholds"] = _loads(item.pop("thresholds_json"))
    return item


def get_review_queue(path: Path | None = None) -> list[dict[str, Any]]:
    """Review decisions with no final disposition, highest score first.

    ``confirmed_fraud`` and ``legitimate`` close a case. ``escalated`` does not.
    """
    db_path = init_db(path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT d.*
            FROM decisions AS d
            WHERE d.decision = 'review'
              AND NOT EXISTS (
                  SELECT 1 FROM dispositions AS p
                  WHERE p.decision_id = d.id
                    AND p.disposition IN ('confirmed_fraud', 'legitimate')
              )
            ORDER BY d.score DESC, d.id ASC
            """
        ).fetchall()
    return [_row_to_decision(row) for row in rows]


def record_disposition(
    transaction_id: str,
    disposition: str,
    analyst: str,
    note: str = "",
    *,
    is_simulated: int = 0,
    decided_at: str | None = None,
    path: Path | None = None,
) -> int:
    """Attach an analyst record to a logged decision.

    ``is_simulated`` is 1 for a label-driven stand-in and 0 for a person.
    """
    if disposition not in _DISPOSITIONS:
        raise ValueError(f"disposition must be one of {_DISPOSITIONS}.")
    if str(analyst).strip() == "":
        raise ValueError("analyst is empty.")
    simulated = int(is_simulated)
    if simulated not in (0, 1):
        raise ValueError("is_simulated must be 0 or 1.")
    when = decided_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    db_path = init_db(path)
    with _connect(db_path) as conn:
        found = conn.execute(
            "SELECT id FROM decisions WHERE transaction_id = ?",
            (str(transaction_id),),
        ).fetchone()
        if found is None:
            raise ValueError(f"transaction_id {transaction_id} is not in the decision log.")
        cursor = conn.execute(
            """
            INSERT INTO dispositions (
                decision_id, transaction_id, disposition, analyst, note,
                decided_at, is_simulated
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(found["id"]),
                str(transaction_id),
                disposition,
                str(analyst),
                "" if note is None else str(note),
                when,
                simulated,
            ),
        )
        return int(cursor.lastrowid)


def list_decisions(
    filters: dict | None = None,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return logged decisions. Supported filters: decision, payer_id, merchant_id, transaction_id."""
    filters = dict(filters or {})
    allowed = {"decision", "payer_id", "merchant_id", "transaction_id"}
    unknown = set(filters) - allowed
    if unknown:
        raise ValueError(f"Unsupported filters: {sorted(unknown)}.")
    clauses = []
    params: list[Any] = []
    for key in ("decision", "payer_id", "merchant_id", "transaction_id"):
        if key in filters and filters[key] is not None:
            clauses.append(f"{key} = ?")
            params.append(filters[key])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    db_path = init_db(path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM decisions {where} ORDER BY scored_at ASC, id ASC",
            params,
        ).fetchall()
    return [_row_to_decision(row) for row in rows]


def _known_label(payment: dict) -> int | None:
    if "is_fraud" not in payment or payment["is_fraud"] is None:
        return None
    try:
        return int(payment["is_fraud"])
    except (TypeError, ValueError):
        return None


def _empty_disposition_counts() -> dict[str, int]:
    return {name: 0 for name in _DISPOSITIONS}


def get_metrics(path: Path | None = None) -> dict[str, Any]:
    """Counts from the log only.

    Flagged payments, disposition confirmations, and known ``is_fraud`` labels
    are separate numbers. A simulated disposition is not counted as a human one.
    """
    db_path = init_db(path)
    with _connect(db_path) as conn:
        decisions = conn.execute(
            "SELECT decision, payment_json FROM decisions"
        ).fetchall()
        dispositions = conn.execute(
            "SELECT disposition, is_simulated FROM dispositions"
        ).fetchall()

    by_decision = {name: 0 for name in _DECISIONS}
    known_label_fraud = 0
    known_label_legit = 0
    labelled = 0
    legit_wrongly_flagged = 0
    flagged_confirmed_by_known_label = 0
    fraud_missed_known_label = 0
    for row in decisions:
        decision = row["decision"]
        by_decision[decision] = by_decision.get(decision, 0) + 1
        payment = _loads(row["payment_json"])
        label = _known_label(payment)
        if label is None:
            continue
        labelled += 1
        if label == 1:
            known_label_fraud += 1
            if decision in ("review", "block"):
                flagged_confirmed_by_known_label += 1
            elif decision == "approve":
                fraud_missed_known_label += 1
        else:
            known_label_legit += 1
            if decision in ("review", "block"):
                legit_wrongly_flagged += 1

    flagged = by_decision["review"] + by_decision["block"]
    simulated = _empty_disposition_counts()
    human = _empty_disposition_counts()
    for row in dispositions:
        bucket = simulated if int(row["is_simulated"]) == 1 else human
        bucket[row["disposition"]] += 1

    return {
        "n_decisions": len(decisions),
        "by_decision": by_decision,
        "flagged_review_or_block": flagged,
        "confirmed_fraud_from_dispositions": (
            simulated["confirmed_fraud"] + human["confirmed_fraud"]
        ),
        "confirmed_fraud_disposition_human": human["confirmed_fraud"],
        "confirmed_fraud_disposition_simulated": simulated["confirmed_fraud"],
        "flagged_confirmed_by_known_label": flagged_confirmed_by_known_label,
        "fraud_missed_known_label": fraud_missed_known_label,
        "known_label_fraud": known_label_fraud,
        "legit_wrongly_flagged": legit_wrongly_flagged,
        "legit_wrongly_flagged_rate": (
            (legit_wrongly_flagged / known_label_legit) if known_label_legit else None
        ),
        "labelled_payments": labelled,
        "dispositions_simulated": simulated,
        "dispositions_human": human,
    }


def list_log_rows(path: Path | None = None) -> list[dict[str, Any]]:
    """Decisions with their latest disposition, for the analyst log."""
    db_path = init_db(path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                d.transaction_id, d.scored_at, d.payer_id, d.merchant_id,
                d.amount_dzd, d.decision, d.score, d.model_decision,
                d.rules_fired_json, d.reasons_json,
                p.disposition, p.analyst, p.note, p.is_simulated, p.decided_at
            FROM decisions AS d
            LEFT JOIN dispositions AS p
              ON p.id = (
                  SELECT id FROM dispositions
                  WHERE decision_id = d.id
                  ORDER BY id DESC
                  LIMIT 1
              )
            ORDER BY d.scored_at ASC, d.id ASC
            """
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["rules_fired"] = _loads(item.pop("rules_fired_json"))
        item["reasons"] = _loads(item.pop("reasons_json"))
        out.append(item)
    return out


def table_schemas(path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Column definitions for the two tables, for inspection."""
    db_path = init_db(path)
    with _connect(db_path) as conn:
        return {
            name: [dict(row) for row in conn.execute(f"PRAGMA table_info({name})").fetchall()]
            for name in ("decisions", "dispositions")
        }
