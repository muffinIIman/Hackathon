"""Store the verdict only. The photo, the name, and the document number are not written."""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src import config

_SALT = config.DATA_DIR / "kyc_salt.key"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS kyc_checks (
    id INTEGER PRIMARY KEY,
    checked_at TEXT NOT NULL,
    verdict TEXT NOT NULL,
    checks_json TEXT NOT NULL,
    expiry_date TEXT NOT NULL DEFAULT '',
    document_hash TEXT NOT NULL DEFAULT ''
);
"""


def document_hash(number: str, salt: bytes) -> str:
    """SHA-256 of the document number with the local salt. The number is not kept."""
    return hashlib.sha256(salt + number.encode("utf-8")).hexdigest()


def load_salt(path: Path | None = None) -> bytes:
    """Read the local salt, creating it on the first check."""
    target = _SALT if path is None else Path(path)
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(secrets.token_bytes(32))
    return target.read_bytes()


def record_check(result: dict, *, path: Path | None = None, salt_path: Path | None = None) -> str:
    """Write the verdict, the checks, the expiry, the time, and the salted hash."""
    number = str(result.get("document_number") or "")
    digest = document_hash(number, load_salt(salt_path)) if number else ""
    target = config.APP_DB if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    try:
        conn.executescript(_SCHEMA)
        conn.execute(
            """
            INSERT INTO kyc_checks (checked_at, verdict, checks_json, expiry_date, document_hash)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                str(result.get("verdict") or ""),
                json.dumps(dict(result.get("checks") or {}), sort_keys=True),
                str(result.get("expiry_date") or ""),
                digest,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return digest
