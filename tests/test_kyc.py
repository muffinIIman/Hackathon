"""TD1 identity check. The sample person is invented and is not stored in full."""
from __future__ import annotations

import sqlite3
from datetime import date

import cv2
import numpy as np

from app.phone_link import choose_ipv4
from src.kyc.mrz import check_digit, mask_name, parse_td1
from src.kyc.ocr import read_card
from src.kyc.store import document_hash, record_check

_TODAY = date(2026, 12, 15)


def _zone(birth: str = "900101", expiry: str = "300101", number: str = "123456789") -> list[str]:
    line1 = "IDDZA" + number + check_digit(number) + ("<" * 15)
    body = birth + check_digit(birth) + "F" + expiry + check_digit(expiry) + "DZA" + ("<" * 11)
    source = line1[5:30] + body[0:7] + body[8:15] + body[18:29]
    line2 = body + check_digit(source)
    line3 = "BENALI<<AMINA" + ("<" * 17)
    assert len(line1) == len(line2) == len(line3) == 30
    return [line1, line2, line3]


def test_check_digit_uses_weights_7_3_1() -> None:
    assert check_digit("A<1") == "1"


def test_valid_mrz_parses_the_fake_person() -> None:
    result = parse_td1(_zone(), today=_TODAY)
    assert result["verdict"] == "VALID"
    assert result["document_number"] == "123456789"
    assert result["nationality"] == "DZA"
    assert result["birth_date"] == "1990-01-01"
    assert result["sex"] == "F"
    assert result["expiry_date"] == "2030-01-01"
    assert result["surname"] == "BENALI"
    assert result["given_names"] == "AMINA"
    assert all(result["checks"].values())
    assert mask_name(result["surname"]) == "BE****"
    assert mask_name("CADA") == "CA**"


def test_changed_digit_is_invalid() -> None:
    lines = _zone()
    lines[0] = lines[0][:13] + "8" + lines[0][14:]
    result = parse_td1(lines, today=_TODAY)
    assert result["verdict"] == "INVALID"
    assert result["checks"]["document_number"] is False


def test_past_expiry_is_expired() -> None:
    result = parse_td1(_zone(expiry="200101"), today=_TODAY)
    assert result["verdict"] == "EXPIRED"
    assert result["expiry_date"] == "2020-01-01"
    assert all(result["checks"].values())


def test_garbage_is_unreadable() -> None:
    result = parse_td1(["hello", "still not a zone"], today=_TODAY)
    assert result["verdict"] == "UNREADABLE"
    assert result["document_number"] == ""
    assert result["surname"] == ""


def test_missing_tesseract_is_unreadable(monkeypatch) -> None:
    monkeypatch.setattr("src.kyc.ocr._tesseract_ready", lambda: False)
    result = read_card(b"this is not a photo")
    assert result["verdict"] == "UNREADABLE"
    assert result["reason"] == "tesseract_missing"
    assert result["surname"] == ""


def test_ocr_repairs_number_fields(monkeypatch) -> None:
    image = np.full((80, 240), 255, np.uint8)
    _ok, encoded = cv2.imencode(".png", image)
    lines = _zone()
    chars = list(lines[1])
    chars[1] = "O"
    lines[1] = "".join(chars)

    def _fake_text(*_args, **_kwargs) -> str:
        return "\n".join(lines)

    monkeypatch.setattr("src.kyc.ocr._tesseract_ready", lambda: True)
    monkeypatch.setattr("src.kyc.ocr.pytesseract.image_to_string", _fake_text)
    result = read_card(encoded.tobytes(), today=_TODAY)
    assert result["verdict"] == "VALID"
    assert result["birth_date"] == "1990-01-01"


def test_hash_is_stable_and_the_database_has_no_name(tmp_path) -> None:
    result = parse_td1(_zone(), today=_TODAY)
    database = tmp_path / "kyc.db"
    salt_path = tmp_path / "kyc_salt.key"
    first = record_check(result, path=database, salt_path=salt_path)
    second = record_check(result, path=database, salt_path=salt_path)
    assert first == second
    assert first == document_hash("123456789", salt_path.read_bytes())
    assert "123456789" not in first
    blob = database.read_bytes()
    assert b"123456789" not in blob
    assert b"BENALI" not in blob
    assert b"AMINA" not in blob
    conn = sqlite3.connect(database)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(kyc_checks)")}
        stored = conn.execute("SELECT verdict, document_hash FROM kyc_checks").fetchall()
        linked = conn.execute("SELECT payer_id, transaction_id FROM kyc_checks").fetchall()
    finally:
        conn.close()
    assert "document_number" not in columns
    assert "surname" not in columns
    assert "payer_id" in columns
    assert "transaction_id" in columns
    assert stored[0][0] == "VALID"
    assert stored[0][1] == first
    assert linked == [(None, None), (None, None)]


def test_old_check_keeps_a_null_payer_and_a_new_check_stores_the_ids(tmp_path) -> None:
    database = tmp_path / "kyc.db"
    conn = sqlite3.connect(database)
    conn.execute(
        """
        CREATE TABLE kyc_checks (
            id INTEGER PRIMARY KEY,
            checked_at TEXT NOT NULL,
            verdict TEXT NOT NULL,
            checks_json TEXT NOT NULL,
            expiry_date TEXT NOT NULL DEFAULT '',
            document_hash TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        "INSERT INTO kyc_checks (checked_at, verdict, checks_json) VALUES ('2020-01-01', 'VALID', '{}')"
    )
    conn.commit()
    conn.close()
    result = parse_td1(_zone(), today=_TODAY)
    record_check(
        result,
        payer_id="PA",
        transaction_id="T9",
        path=database,
        salt_path=tmp_path / "salt.key",
    )
    conn = sqlite3.connect(database)
    try:
        rows = conn.execute(
            "SELECT verdict, payer_id, transaction_id FROM kyc_checks ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("VALID", None, None), ("VALID", "PA", "T9")]
    blob = database.read_bytes()
    assert b"123456789" not in blob
    assert b"BENALI" not in blob


def test_phone_address_prefers_the_hotspot() -> None:
    assert choose_ipv4(
        [
            ("docker0", "10.42.0.1"),
            ("eth0", "192.168.0.10"),
            ("wlan0", "192.168.1.20"),
        ]
    ) == "192.168.1.20"
    assert choose_ipv4(
        [
            ("eth0", "192.168.0.10"),
            ("wlp3s0", "10.42.0.1"),
            ("virbr0", "192.168.122.1"),
        ]
    ) == "10.42.0.1"
    assert choose_ipv4(
        [
            ("br-1234", "172.18.0.1"),
            ("vethabc", "10.8.0.2"),
            ("enp0s3", "10.1.1.8"),
        ]
    ) == "10.1.1.8"
    assert choose_ipv4([("docker0", "172.17.0.1")]) == "127.0.0.1"
