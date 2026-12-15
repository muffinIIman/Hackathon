"""Security watch signals, the access log, and a map with no base layer."""
from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pandas as pd

from app.i18n import t
from src.db import (
    add_watch,
    init_db,
    list_access,
    list_decisions,
    log_access,
    log_decision,
    watch_status,
)
from src.explain import reason_text
from src.kyc.store import record_check
from src.watch import (
    WEIGHTS,
    ensure_watch_stage,
    find_signals,
    latest_kyc,
    mask_id,
    open_profile,
    payment_map,
    profile_for,
)
from src.wilaya_data import haversine_km


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _row(**kwargs) -> dict:
    base = {
        "timestamp": "2026-12-10 12:00:00",
        "payer_id": "P1",
        "device_id": "D1",
        "merchant_id": "M1",
        "merchant_wilaya": "Alger",
        "decision": "approve",
        "amount_dzd": 100.0,
        "tx_latitude": 36.75,
        "tx_longitude": 3.06,
        "transaction_id": "T1",
        "rules_fired": [],
    }
    base.update(kwargs)
    return base


def test_repeat_review_or_block_for_payer_and_device() -> None:
    frame = _frame(
        [
            _row(transaction_id="T1", timestamp="2026-12-10 10:00", decision="review", payer_id="P1", device_id="D9"),
            _row(transaction_id="T2", timestamp="2026-12-10 11:00", decision="block", payer_id="P1", device_id="D9"),
            _row(transaction_id="T3", timestamp="2026-12-10 12:00", decision="approve", payer_id="P2", device_id="D2"),
        ]
    )
    found = {item["id_value"]: item for item in find_signals(frame)}
    assert "P1" in found
    assert "repeat" in found["P1"]["signals"]
    assert found["P1"]["reasons"][0]["params"]["count"] == 2
    assert "D9" in found
    assert "P2" not in found
    assert "D2" not in found


def test_burst_rule_and_cadence_use_the_rule_window() -> None:
    rule_only = _frame(
        [
            _row(
                payer_id="PB",
                rules_fired=[{"name": "BURST", "severity": "review", "text": "burst"}],
            )
        ]
    )
    ruled = find_signals(rule_only)
    assert ruled[0]["id_value"] == "PB"
    assert "burst" in ruled[0]["signals"]
    assert ruled[0]["reasons"][0]["key"] == "watch.reason.burst_rule"

    start = pd.Timestamp("2026-12-10 09:00")
    rows = [
        _row(
            payer_id="PC",
            transaction_id=f"C{i}",
            timestamp=start + timedelta(minutes=i),
            device_id="DC",
        )
        for i in range(5)
    ]
    cadence = find_signals(_frame(rows))
    assert cadence[0]["reasons"][0] == {
        "key": "watch.reason.burst",
        "params": {"count": 5, "window": 10},
    }
    short = find_signals(_frame(rows[:4]))
    assert short == []


def test_shared_device_needs_three_payers() -> None:
    rows = [
        _row(payer_id="P1", device_id="DX", transaction_id="A"),
        _row(payer_id="P2", device_id="DX", transaction_id="B"),
    ]
    assert find_signals(_frame(rows)) == []
    rows.append(_row(payer_id="P3", device_id="DX", transaction_id="C"))
    found = find_signals(_frame(rows))
    assert found[0]["id_type"] == "device"
    assert found[0]["id_value"] == "DX"
    assert found[0]["reasons"][0]["params"]["count"] == 3


def test_impossible_travel_uses_haversine_over_800() -> None:
    km = haversine_km(36.7, 3.0, 22.8, 5.5)
    start = pd.Timestamp("2026-12-10 08:00")
    fast_hours = km / 900.0
    slow_hours = km / 100.0
    fast = _frame(
        [
            _row(
                transaction_id="A",
                timestamp=start,
                tx_latitude=36.7,
                tx_longitude=3.0,
                merchant_wilaya="Annaba",
                decision="approve",
            ),
            _row(
                transaction_id="B",
                timestamp=start + timedelta(seconds=fast_hours * 3600),
                tx_latitude=22.8,
                tx_longitude=5.5,
                merchant_wilaya="Tamanrasset",
                decision="approve",
            ),
        ]
    )
    found = find_signals(fast)
    assert "impossible_travel" in found[0]["signals"]
    assert found[0]["reasons"][0]["key"] == "watch.reason.travel"
    assert found[0]["reasons"][0]["params"]["speed"] > 800
    slow = _frame(
        [
            _row(transaction_id="A", timestamp=start, tx_latitude=36.7, tx_longitude=3.0),
            _row(
                transaction_id="B",
                timestamp=start + timedelta(seconds=slow_hours * 3600),
                tx_latitude=22.8,
                tx_longitude=5.5,
            ),
        ]
    )
    assert find_signals(slow) == []


def test_young_merchant_reuses_rule_limits() -> None:
    start = pd.Timestamp("2026-12-02 10:00")
    rows = []
    for index in range(20):
        rows.append(
            _row(
                transaction_id=f"Y{index}",
                payer_id=f"N{index}",
                merchant_id="MY",
                device_id=f"DY{index}",
                timestamp=start + timedelta(minutes=index),
                merchant_registration_date="2026-12-01",
            )
        )
    rows.append(
        _row(
            transaction_id="Y20",
            payer_id="N20",
            merchant_id="MY",
            device_id="DY20",
            timestamp=start + timedelta(minutes=30),
            merchant_registration_date="2026-12-01",
        )
    )
    found = find_signals(_frame(rows))
    assert found[0]["id_type"] == "merchant"
    assert found[0]["id_value"] == "MY"
    assert found[0]["reasons"][0]["params"]["count"] >= 20
    short_rows = []
    for index in range(19):
        short_rows.append(
            _row(
                transaction_id=f"S{index}",
                payer_id=f"S{index}",
                merchant_id="MS",
                device_id=f"DS{index}",
                timestamp=start + timedelta(minutes=index),
                merchant_registration_date="2026-12-01",
            )
        )
    short_rows.append(
        _row(
            transaction_id="S19",
            payer_id="S19",
            merchant_id="MS",
            device_id="DS19",
            timestamp=start + timedelta(hours=1),
            merchant_registration_date="2026-12-01",
        )
    )
    assert find_signals(_frame(short_rows)) == []
    old_rows = []
    for index in range(25):
        old_rows.append(
            _row(
                transaction_id=f"O{index}",
                payer_id=f"O{index}",
                merchant_id="MO",
                device_id=f"DO{index}",
                timestamp=start + timedelta(minutes=index),
                merchant_registration_date="2026-10-01",
            )
        )
    assert find_signals(_frame(old_rows)) == []


def test_watch_score_adds_weights_and_keeps_reason_keys() -> None:
    km = haversine_km(36.7, 3.0, 22.8, 5.5)
    start = pd.Timestamp("2026-12-10 08:00")
    frame = _frame(
        [
            _row(
                transaction_id="A",
                timestamp=start,
                decision="review",
                tx_latitude=36.7,
                tx_longitude=3.0,
                merchant_wilaya="Annaba",
            ),
            _row(
                transaction_id="B",
                timestamp=start + timedelta(seconds=(km / 900.0) * 3600),
                decision="block",
                tx_latitude=22.8,
                tx_longitude=5.5,
                merchant_wilaya="Tamanrasset",
            ),
        ]
    )
    found = find_signals(frame)
    payer = next(item for item in found if item["id_value"] == "P1")
    assert payer["score"] == WEIGHTS["repeat"] + WEIGHTS["impossible_travel"]
    keys = {reason["key"] for reason in payer["reasons"]}
    assert "watch.reason.repeat" in keys
    assert "watch.reason.travel" in keys


def test_window_keeps_only_recent_events() -> None:
    frame = _frame(
        [
            _row(transaction_id="A", timestamp="2026-12-01 10:00", decision="review"),
            _row(transaction_id="B", timestamp="2026-12-01 11:00", decision="block"),
            _row(transaction_id="C", timestamp="2026-12-10 12:00", decision="approve", payer_id="P9"),
        ]
    )
    assert find_signals(frame, "24h", now=pd.Timestamp("2026-12-10 12:00")) == []
    assert find_signals(frame, "all")


def test_mask_id_keeps_ends() -> None:
    assert mask_id("P00123487") == "P00****87"
    assert mask_id("P003786") == "P00****86"
    assert "P003786" not in mask_id("P003786")


def _result(transaction_id: str, decision: str = "review") -> dict:
    return {
        "transaction_id": transaction_id,
        "scored_at": "2026-12-14T12:00:00+00:00",
        "decision": decision,
        "score": 0.5,
        "model_decision": decision,
        "rules_fired": [],
        "reasons": [],
        "model_version": "test",
        "thresholds_used": {"review_threshold": 0.5, "block_threshold": 0.9},
        "latency_ms": 1.0,
    }


def _payment(transaction_id: str, payer: str, device: str) -> dict:
    return {
        "transaction_id": transaction_id,
        "payer_id": payer,
        "merchant_id": "M1",
        "amount_dzd": 100.0,
        "timestamp": "2026-12-10T12:00:00",
        "device_id": device,
        "merchant_wilaya": "Alger",
        "tx_latitude": 36.7,
        "tx_longitude": 3.0,
        "is_fraud": 0,
    }


def test_a_payers_check_stays_off_every_other_profile(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    conn = sqlite3.connect(db)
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
        "INSERT INTO kyc_checks (checked_at, verdict, checks_json) VALUES ('2020-01-01', 'INVALID', '{}')"
    )
    conn.commit()
    conn.close()
    record_check(
        {"verdict": "EXPIRED", "checks": {}, "document_number": "", "expiry_date": ""},
        payer_id="PA",
        transaction_id="TA",
        path=db,
        salt_path=tmp_path / "salt.key",
    )
    frame = _frame(
        [
            _row(payer_id="PA", transaction_id="TA", device_id="DA"),
            _row(payer_id="PB", transaction_id="TB", device_id="DB"),
        ]
    )
    assert latest_kyc("PA", db)["verdict"] == "EXPIRED"
    assert latest_kyc("PB", db) is None
    assert latest_kyc("", db) is None
    assert profile_for(frame, "payer", "PA", path=db)["kyc"]["verdict"] == "EXPIRED"
    assert profile_for(frame, "payer", "PB", path=db)["kyc"] is None
    assert profile_for(frame, "device", "DA", path=db)["kyc"] is None
    conn = sqlite3.connect(db)
    try:
        old = conn.execute(
            "SELECT payer_id, transaction_id FROM kyc_checks WHERE verdict = 'INVALID'"
        ).fetchone()
    finally:
        conn.close()
    assert old == (None, None)


def test_opening_a_profile_writes_access_log(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    log_decision(_result("T1"), _payment("T1", "P100", "D100"), path=db)
    frame = _frame([_row(payer_id="P100", device_id="D100", transaction_id="T1")])
    open_profile(frame, "payer", "P100", "Lina", path=db)
    rows = list_access(db)
    assert rows == [
        {
            "analyst": "Lina",
            "id_type": "payer",
            "id_value": "P100",
            "viewed_at": rows[0]["viewed_at"],
        }
    ]
    assert rows[0]["viewed_at"]


def test_watchlist_actions_and_stage_leave_decisions_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    log_decision(_result("TA", "block"), _payment("TA", "PA", "DA"), path=db)
    log_decision(_result("TB", "approve"), _payment("TB", "PB", "DB"), path=db)
    log_decision(_result("TC", "approve"), _payment("TC", "PC", "DC"), path=db)
    before = list_decisions(path=db)
    add_watch("payer", "PA", "watch", "odd hours", "Lina", path=db)
    assert watch_status("payer", "PA", db) == "watch"
    add_watch("payer", "PA", "freeze_demo", "stage freeze", "Lina", path=db)
    assert watch_status("payer", "PA", db) == "freeze_demo"
    add_watch("device", "DA", "cleared", "done", "Lina", path=db)
    assert watch_status("device", "DA", db) is None
    stage = ensure_watch_stage(db)
    assert stage["created"] is True
    assert stage["device_id"] == "DA"
    assert stage["payer_ids"] == ["PA", "PB", "PC"]
    again = ensure_watch_stage(db)
    assert again["created"] is False
    after = list_decisions(path=db)
    assert [(row["transaction_id"], row["decision"], row["score"], row["payment"]["device_id"]) for row in before] == [
        (row["transaction_id"], row["decision"], row["score"], row["payment"]["device_id"]) for row in after
    ]
    log_access("Lina", "payer", "PA", path=db)
    assert len(list_access(db)) == 1


def test_migration_creates_watch_tables(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    import sqlite3

    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE decisions (id INTEGER PRIMARY KEY, transaction_id TEXT, decision TEXT)"
    )
    conn.execute("INSERT INTO decisions (transaction_id, decision) VALUES ('T1', 'approve')")
    conn.commit()
    conn.close()
    init_db(db)
    conn = sqlite3.connect(db)
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    conn.close()
    assert {"watchlist", "access_log", "watch_stage", "decisions"} <= names


def test_map_has_no_geo_trace_and_no_url(tmp_path: Path) -> None:
    outline = tmp_path / "outline.geojson"
    outline.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    km = haversine_km(36.7, 3.0, 22.8, 5.5)
    start = pd.Timestamp("2026-12-10 08:00")
    payments = [
        {
            "timestamp": start,
            "payer_id": "P1",
            "transaction_id": "A",
            "amount_dzd": 500,
            "merchant_wilaya": "Annaba",
            "decision": "approve",
            "tx_latitude": 36.7,
            "tx_longitude": 3.0,
        },
        {
            "timestamp": start + timedelta(seconds=(km / 900.0) * 3600),
            "payer_id": "P1",
            "transaction_id": "B",
            "amount_dzd": 800,
            "merchant_wilaya": "Tamanrasset",
            "decision": "block",
            "tx_latitude": 22.8,
            "tx_longitude": 5.5,
        },
    ]
    fig, missing = payment_map(payments, title="Where payments were made", outline_path=outline)
    assert missing is False
    blob = json.dumps(fig.to_plotly_json())
    assert "http://" not in blob
    assert "https://" not in blob
    assert "mapbox" not in blob.lower()
    assert "scattergeo" not in blob.lower()
    assert all(trace.type == "scatter" for trace in fig.data)
    bare, absent = payment_map(payments, title="Where payments were made", outline_path=tmp_path / "missing.geojson")
    assert absent is True
    assert all(trace.type == "scatter" for trace in bare.data)
    page = Path("app/pages/12_Security_watch.py").read_text(encoding="utf-8")
    source = Path("src/watch.py").read_text(encoding="utf-8")
    assert "live location" not in page.lower()
    assert "live location" not in source.lower()
    assert "Scattergeo" not in source
    assert "mapbox" not in source


def test_reason_keys_render_in_three_languages() -> None:
    samples = [
        ("watch.reason.repeat", {"count": 2}),
        ("watch.reason.burst", {"count": 5, "window": 10}),
        ("watch.reason.burst_rule", {}),
        ("watch.reason.shared", {"count": 3}),
        ("watch.reason.travel", {"km": 10, "origin": "Annaba", "destination": "Tamanrasset", "speed": 900}),
        ("watch.reason.young", {"age": 3, "count": 20}),
        ("watch.map.title", {}),
    ]
    for key, params in samples:
        for language in ("en", "fr", "ar"):
            if params:
                text = reason_text({"key": key, "params": params}, language)
            else:
                text = t(key) if language == "en" else reason_text({"key": key, "params": {}}, language)
            assert text
            assert text != key
            if language == "ar":
                assert any("\u0600" <= char <= "\u06ff" for char in text)
