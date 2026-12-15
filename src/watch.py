"""Suspicious-ID signals over the decision log. Scoring is not called."""
from __future__ import annotations

import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src import config
from src.db import (
    init_db,
    insert_stage_links,
    log_access,
    stage_links,
    watch_status,
)
from src.wilaya_data import centroid_or_nan, haversine_km

TRAVEL_KMH = 800.0
SHARED_PAYER_MIN = 3
REPEAT_MIN = 2
WEIGHTS = {
    "repeat": 2,
    "burst": 3,
    "shared_device": 2,
    "impossible_travel": 4,
    "young_merchant": 2,
}
_DECISION_COLOR = {
    "approve": "#34D399",
    "review": "#FBBF24",
    "block": "#F87171",
}
_OUTLINE = config.REFERENCE_DIR / "geo" / "algeria_adm0.geojson"
_WINDOWS = {"24h": timedelta(hours=24), "7d": timedelta(days=7)}


def mask_id(value: object) -> str:
    """First three characters, four stars, and the last two."""
    text = str(value or "").strip()
    if text == "":
        return "****"
    if len(text) <= 5:
        return text[:1] + "****" + text[-1:]
    return text[:3] + "****" + text[-2:]


def _as_frame(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    if "timestamp" not in work.columns:
        work["timestamp"] = pd.NaT
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    for column in (
        "payer_id",
        "device_id",
        "merchant_id",
        "merchant_wilaya",
        "decision",
        "transaction_id",
        "share_device",
    ):
        if column not in work.columns:
            work[column] = pd.NA
    if "rules_fired" not in work.columns:
        work["rules_fired"] = [[] for _ in range(len(work))]
    return work


def _window_frame(frame: pd.DataFrame, window: str, now: pd.Timestamp | None) -> pd.DataFrame:
    if window not in {"24h", "7d", "all"}:
        raise ValueError("window must be 24h, 7d, or all.")
    work = _as_frame(frame)
    work = work.loc[work["timestamp"].notna()].sort_values("timestamp")
    if work.empty or window == "all":
        return work
    end = work["timestamp"].max() if now is None else pd.Timestamp(now)
    start = end - _WINDOWS[window]
    return work.loc[work["timestamp"] >= start]


def _text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _finite(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def _point(row: pd.Series) -> tuple[float, float]:
    if _finite(row.get("tx_latitude")) and _finite(row.get("tx_longitude")):
        return float(row["tx_latitude"]), float(row["tx_longitude"])
    return centroid_or_nan(str(row.get("merchant_wilaya") or ""))


def _rule_names(value: object) -> set[str]:
    if not isinstance(value, (list, tuple)):
        return set()
    names: set[str] = set()
    for item in value:
        if isinstance(item, dict) and item.get("name"):
            names.add(str(item["name"]))
        elif isinstance(item, str):
            names.add(item)
    return names


def _repeat_signals(work: pd.DataFrame) -> list[dict[str, Any]]:
    flagged = work.loc[work["decision"].isin(["review", "block"])]
    found: list[dict[str, Any]] = []
    for column, kind in (("payer_id", "payer"), ("device_id", "device")):
        grouped = flagged.dropna(subset=[column])
        grouped = grouped.loc[grouped[column].astype(str).str.strip() != ""]
        if grouped.empty:
            continue
        for value, grp in grouped.groupby(column, sort=False):
            count = int(len(grp))
            if count < REPEAT_MIN:
                continue
            found.append(
                {
                    "id_type": kind,
                    "id_value": str(value),
                    "signal": "repeat",
                    "at": grp["timestamp"].max(),
                    "reasons": [
                        {"key": "watch.reason.repeat", "params": {"count": count}},
                    ],
                }
            )
    return found


def _burst_signals(work: pd.DataFrame) -> list[dict[str, Any]]:
    window_min = int(config.BURST_WINDOW_MIN)
    minimum = int(config.BURST_MIN_TXS)
    span = timedelta(minutes=window_min)
    found: list[dict[str, Any]] = []
    payers = work.dropna(subset=["payer_id"])
    for payer, grp in payers.groupby("payer_id", sort=False):
        ordered = grp.sort_values("timestamp")
        times = ordered["timestamp"].tolist()
        best = 0
        left = 0
        for right, stamp in enumerate(times):
            while stamp - times[left] > span:
                left += 1
            best = max(best, right - left + 1)
        rule = any("BURST" in _rule_names(item) for item in ordered["rules_fired"])
        if best < minimum and not rule:
            continue
        reasons: list[dict[str, Any]] = []
        if rule:
            reasons.append({"key": "watch.reason.burst_rule", "params": {}})
        if best >= minimum:
            reasons.append(
                {
                    "key": "watch.reason.burst",
                    "params": {"count": int(best), "window": window_min},
                }
            )
        found.append(
            {
                "id_type": "payer",
                "id_value": str(payer),
                "signal": "burst",
                "at": ordered["timestamp"].max(),
                "reasons": reasons,
            }
        )
    return found


def _shared_signals(work: pd.DataFrame) -> list[dict[str, Any]]:
    column = "share_device" if work["share_device"].notna().any() else "device_id"
    devices = work.dropna(subset=[column, "payer_id"])
    devices = devices.loc[devices[column].astype(str).str.strip() != ""]
    found: list[dict[str, Any]] = []
    if devices.empty:
        return found
    for device, grp in devices.groupby(column, sort=False):
        payers = sorted({str(item) for item in grp["payer_id"] if str(item).strip()})
        if len(payers) < SHARED_PAYER_MIN:
            continue
        found.append(
            {
                "id_type": "device",
                "id_value": str(device),
                "signal": "shared_device",
                "at": grp["timestamp"].max(),
                "reasons": [
                    {
                        "key": "watch.reason.shared",
                        "params": {"count": len(payers)},
                    }
                ],
            }
        )
    return found


def travel_legs(work: pd.DataFrame) -> list[dict[str, Any]]:
    """Consecutive payer payments faster than 800 km/h."""
    legs: list[dict[str, Any]] = []
    payers = _as_frame(work).dropna(subset=["payer_id"]).sort_values(["payer_id", "timestamp"])
    for payer, grp in payers.groupby("payer_id", sort=False):
        rows = [row for _, row in grp.iterrows()]
        for earlier, later in zip(rows, rows[1:]):
            hours = (later["timestamp"] - earlier["timestamp"]).total_seconds() / 3600.0
            if hours <= 0:
                continue
            lat1, lon1 = _point(earlier)
            lat2, lon2 = _point(later)
            if not all(map(math.isfinite, (lat1, lon1, lat2, lon2))):
                continue
            km = float(haversine_km(lat1, lon1, lat2, lon2))
            speed = km / hours
            if speed <= TRAVEL_KMH:
                continue
            legs.append(
                {
                    "payer_id": str(payer),
                    "at": later["timestamp"],
                    "km": round(km, 1),
                    "hours": round(hours, 2),
                    "speed": round(speed, 1),
                    "origin": str(earlier.get("merchant_wilaya") or ""),
                    "destination": str(later.get("merchant_wilaya") or ""),
                    "start_id": str(earlier.get("transaction_id") or ""),
                    "end_id": str(later.get("transaction_id") or ""),
                }
            )
    return legs


def _travel_signals(work: pd.DataFrame) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for leg in travel_legs(work):
        current = best.get(leg["payer_id"])
        if current is None or float(leg["speed"]) > float(current["speed"]):
            best[leg["payer_id"]] = leg
    found = []
    for payer, leg in best.items():
        found.append(
            {
                "id_type": "payer",
                "id_value": payer,
                "signal": "impossible_travel",
                "at": leg["at"],
                "reasons": [
                    {
                        "key": "watch.reason.travel",
                        "params": {
                            "km": leg["km"],
                            "origin": leg["origin"] or "—",
                            "destination": leg["destination"] or "—",
                            "speed": leg["speed"],
                        },
                    }
                ],
            }
        )
    return found


def _young_signals(work: pd.DataFrame) -> list[dict[str, Any]]:
    max_age = int(config.YOUNG_MERCHANT_MAX_AGE_DAYS)
    minimum = int(config.YOUNG_MERCHANT_MIN_NEW_PAYERS_24H)
    day = timedelta(hours=24)
    found: list[dict[str, Any]] = []
    merchants = work.dropna(subset=["merchant_id", "payer_id"])
    if "merchant_registration_date" not in merchants.columns:
        return found
    for merchant, grp in merchants.groupby("merchant_id", sort=False):
        ordered = grp.sort_values("timestamp")
        registered = ordered["merchant_registration_date"].dropna()
        if registered.empty:
            continue
        reg = pd.Timestamp(registered.iloc[0])
        if pd.isna(reg):
            continue
        first_at: dict[str, pd.Timestamp] = {}
        flagged_at = None
        new_count = 0
        age_days = 0
        times = ordered["timestamp"].tolist()
        payers = [str(item) for item in ordered["payer_id"].tolist()]
        for stamp, payer in zip(times, payers):
            age = int(max(0, (stamp.normalize() - reg.normalize()).days))
            if age >= max_age:
                if payer not in first_at:
                    first_at[payer] = stamp
                continue
            cutoff = stamp - day
            fresh = {
                name
                for name, seen in first_at.items()
                if cutoff <= seen < stamp
            }
            if payer not in first_at:
                first_at[payer] = stamp
            if len(fresh) >= minimum:
                flagged_at = stamp
                new_count = len(fresh)
                age_days = age
        if flagged_at is None:
            continue
        found.append(
            {
                "id_type": "merchant",
                "id_value": str(merchant),
                "signal": "young_merchant",
                "at": flagged_at,
                "reasons": [
                    {
                        "key": "watch.reason.young",
                        "params": {"age": int(age_days), "count": int(new_count)},
                    }
                ],
            }
        )
    return found


def find_signals(
    frame: pd.DataFrame,
    window: str = "all",
    now: pd.Timestamp | None = None,
) -> list[dict[str, Any]]:
    """One row per suspicious ID, highest score first."""
    work = _window_frame(frame, window, now)
    raw: list[dict[str, Any]] = []
    if work.empty:
        return []
    raw.extend(_repeat_signals(work))
    raw.extend(_burst_signals(work))
    raw.extend(_shared_signals(work))
    raw.extend(_travel_signals(work))
    raw.extend(_young_signals(work))
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for item in raw:
        key = (item["id_type"], item["id_value"])
        slot = grouped.get(key)
        if slot is None:
            slot = {
                "id_type": item["id_type"],
                "id_value": item["id_value"],
                "score": 0,
                "at": item["at"],
                "reasons": [],
                "signals": [],
            }
            grouped[key] = slot
        if item["signal"] not in slot["signals"]:
            slot["signals"].append(item["signal"])
            slot["score"] += WEIGHTS[item["signal"]]
            slot["reasons"].extend(item["reasons"])
        if item["at"] > slot["at"]:
            slot["at"] = item["at"]
    ranked = list(grouped.values())
    ranked.sort(key=lambda item: (int(item["score"]), pd.Timestamp(item["at"])), reverse=True)
    return ranked


def _connect_rows(path: Path | None) -> pd.DataFrame:
    db_path = init_db(path)
    import sqlite3

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT
                d.transaction_id, d.payer_id, d.merchant_id, d.amount_dzd, d.decision,
                d.rules_fired_json, d.scored_at,
                json_extract(d.payment_json, '$.timestamp') AS paid_at,
                json_extract(d.payment_json, '$.device_id') AS device_id,
                json_extract(d.payment_json, '$.merchant_wilaya') AS merchant_wilaya,
                json_extract(d.payment_json, '$.tx_latitude') AS tx_latitude,
                json_extract(d.payment_json, '$.tx_longitude') AS tx_longitude,
                json_extract(d.payment_json, '$.merchant_registration_date') AS merchant_registration_date,
                s.device_id AS stage_device,
                p.disposition AS verdict,
                p.analyst AS analyst
            FROM decisions AS d
            LEFT JOIN watch_stage AS s ON s.transaction_id = d.transaction_id
            LEFT JOIN dispositions AS p
              ON p.id = (
                  SELECT id FROM dispositions
                  WHERE decision_id = d.id
                  ORDER BY id DESC
                  LIMIT 1
              )
            """
        ).fetchall()
    finally:
        conn.close()
    records = []
    for row in rows:
        rules = json.loads(row["rules_fired_json"] or "[]")
        stamp = row["paid_at"] or row["scored_at"]
        device = row["device_id"]
        records.append(
            {
                "transaction_id": row["transaction_id"],
                "timestamp": stamp,
                "payer_id": row["payer_id"],
                "merchant_id": row["merchant_id"],
                "amount_dzd": row["amount_dzd"],
                "decision": row["decision"],
                "device_id": device,
                "share_device": row["stage_device"] or device,
                "merchant_wilaya": row["merchant_wilaya"],
                "tx_latitude": row["tx_latitude"],
                "tx_longitude": row["tx_longitude"],
                "merchant_registration_date": row["merchant_registration_date"],
                "rules_fired": rules,
                "verdict": row["verdict"] or "",
                "analyst": row["analyst"] or "",
                "staged": bool(row["stage_device"]),
            }
        )
    return pd.DataFrame(records)


def load_log_frame(path: Path | None = None) -> pd.DataFrame:
    """Payments from the decision log, with stage device links applied for sharing only."""
    return _connect_rows(path)


def _stage_choice(frame: pd.DataFrame) -> list[dict[str, str]]:
    devices = frame.dropna(subset=["device_id", "payer_id", "transaction_id"])
    devices = devices.loc[devices["device_id"].astype(str).str.strip() != ""]
    if devices.empty:
        return []
    counts = devices.groupby(devices["device_id"].astype(str))["payer_id"].nunique()
    if bool((counts >= SHARED_PAYER_MIN).any()):
        return []
    one = (
        devices.sort_values("transaction_id")
        .groupby("payer_id", as_index=False)
        .first()
        .sort_values("payer_id")
    )
    if len(one) < SHARED_PAYER_MIN:
        return []
    chosen = one.iloc[:SHARED_PAYER_MIN]
    device = str(chosen.iloc[0]["device_id"])
    return [
        {
            "device_id": device,
            "payer_id": str(row["payer_id"]),
            "transaction_id": str(row["transaction_id"]),
        }
        for _, row in chosen.iterrows()
    ]


def ensure_watch_stage(path: Path | None = None) -> dict[str, Any]:
    """Link three existing payments when no device is shared.

    Decision rows, scores, and stored payment JSON stay as they are.
    """
    frame = load_log_frame(path)
    if frame.empty:
        return {"device_id": "", "payer_ids": [], "created": False}
    existing = stage_links(path)
    if existing:
        device = str(existing[0]["device_id"])
        payers = sorted({str(row["payer_id"]) for row in existing})
        return {"device_id": device, "payer_ids": payers, "created": False}
    choice = _stage_choice(frame)
    if not choice:
        return {"device_id": "", "payer_ids": [], "created": False}
    insert_stage_links(choice, path)
    return {
        "device_id": choice[0]["device_id"],
        "payer_ids": [row["payer_id"] for row in choice],
        "created": True,
    }


def latest_kyc(payer_id: str, path: Path | None = None) -> dict[str, str] | None:
    """Latest identity-check verdict stored for this payer. Other IDs are ignored."""
    payer = str(payer_id or "").strip()
    if payer == "":
        return None
    db_path = config.APP_DB if path is None else Path(path)
    if not db_path.is_file():
        return None
    import sqlite3

    from src.kyc.store import ensure_kyc_table

    conn = sqlite3.connect(db_path)
    try:
        found = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'kyc_checks'"
        ).fetchone()
        if found is None:
            return None
        ensure_kyc_table(conn)
        conn.commit()
        row = conn.execute(
            """
            SELECT verdict, checked_at
            FROM kyc_checks
            WHERE payer_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (payer,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return {"verdict": str(row[0] or ""), "checked_at": str(row[1] or "")}


def profile_for(
    frame: pd.DataFrame,
    id_type: str,
    id_value: str,
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    """Latest payments and linked IDs. Does not write the access log."""
    work = _as_frame(frame)
    value = str(id_value)
    if id_type == "payer":
        matched = work.loc[work["payer_id"].astype(str) == value]
    elif id_type == "device":
        share = work["share_device"].astype(str)
        stored = work["device_id"].astype(str)
        matched = work.loc[(share == value) | (stored == value)]
    elif id_type == "merchant":
        matched = work.loc[work["merchant_id"].astype(str) == value]
    else:
        raise ValueError("id_type must be payer, device, or merchant.")
    ordered = matched.sort_values("timestamp")
    latest = ordered.tail(20)
    payments = []
    for _, row in latest.iterrows():
        payments.append(
            {
                "timestamp": row["timestamp"],
                "amount_dzd": row.get("amount_dzd"),
                "merchant_id": _text(row.get("merchant_id")),
                "merchant_wilaya": _text(row.get("merchant_wilaya")),
                "device_id": _text(row.get("device_id")),
                "share_device": _text(row.get("share_device")) or _text(row.get("device_id")),
                "decision": _text(row.get("decision")),
                "verdict": _text(row.get("verdict")),
                "transaction_id": _text(row.get("transaction_id")),
                "tx_latitude": row.get("tx_latitude"),
                "tx_longitude": row.get("tx_longitude"),
                "staged": _text(row.get("staged")) in {"1", "True", "true"},
            }
        )
    devices = sorted({item["device_id"] for item in payments if item["device_id"]})
    merchants = sorted({item["merchant_id"] for item in payments if item["merchant_id"]})
    device_ids = {str(item) for item in ordered["share_device"].dropna().astype(str) if item}
    device_ids.update(item["device_id"] for item in payments if item["device_id"])
    others = work.loc[work["share_device"].astype(str).isin(device_ids) | work["device_id"].astype(str).isin(device_ids)]
    other_payers = sorted(
        {
            str(item)
            for item in others["payer_id"].dropna().astype(str)
            if item and item != value
        }
    )
    status = None
    if path is not None:
        status = watch_status(id_type, value, path)
    return {
        "id_type": id_type,
        "id_value": value,
        "payments": payments,
        "map_payments": [
            {
                "timestamp": row["timestamp"],
                "amount_dzd": row.get("amount_dzd"),
                "merchant_wilaya": _text(row.get("merchant_wilaya")),
                "decision": _text(row.get("decision")),
                "transaction_id": _text(row.get("transaction_id")),
                "tx_latitude": row.get("tx_latitude"),
                "tx_longitude": row.get("tx_longitude"),
                "payer_id": str(row.get("payer_id") or ""),
            }
            for _, row in ordered.iterrows()
        ],
        "devices": devices,
        "merchants": merchants,
        "other_payers": other_payers,
        "kyc": latest_kyc(value, path) if path is not None and id_type == "payer" else None,
        "watch_status": status,
        "staged": any(item["staged"] and item["share_device"] != item["device_id"] for item in payments),
    }


def open_profile(
    frame: pd.DataFrame,
    id_type: str,
    id_value: str,
    analyst: str,
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    """Build a profile and write one access-log row."""
    log_access(analyst, id_type, id_value, path=path)
    return profile_for(frame, id_type, id_value, path=path)


def resolve_id(frame: pd.DataFrame, query: str) -> tuple[str, str] | None:
    """Match a payer, then a device, then a merchant."""
    text = str(query).strip()
    if text == "":
        return None
    work = _as_frame(frame)
    if (work["payer_id"].astype(str) == text).any():
        return "payer", text
    devices = set(work["device_id"].dropna().astype(str)) | set(work["share_device"].dropna().astype(str))
    if text in devices:
        return "device", text
    if (work["merchant_id"].astype(str) == text).any():
        return "merchant", text
    return None


def _rings(payload: object) -> list[list[tuple[float, float]]]:
    rings: list[list[tuple[float, float]]] = []

    def add_ring(ring: object) -> None:
        if not isinstance(ring, list):
            return
        points = []
        for point in ring:
            if isinstance(point, (list, tuple)) and len(point) >= 2 and _finite(point[0]) and _finite(point[1]):
                points.append((float(point[0]), float(point[1])))
        if len(points) >= 2:
            rings.append(points)

    def walk(node: object) -> None:
        if not isinstance(node, dict):
            return
        kind = node.get("type")
        coords = node.get("coordinates")
        if kind == "Polygon":
            for ring in coords or []:
                add_ring(ring)
        elif kind == "MultiPolygon":
            for poly in coords or []:
                for ring in poly or []:
                    add_ring(ring)
        elif kind == "Feature":
            walk(node.get("geometry"))
        elif kind == "FeatureCollection" or "features" in node:
            for feature in node.get("features") or []:
                walk(feature)
        elif kind == "GeometryCollection":
            for geom in node.get("geometries") or []:
                walk(geom)

    walk(payload)
    return rings


def outline_rings(path: Path | None = None) -> list[list[tuple[float, float]]]:
    """Longitude, latitude rings from a local GeoJSON file."""
    target = _OUTLINE if path is None else Path(path)
    if not target.is_file():
        return []
    return _rings(json.loads(target.read_text(encoding="utf-8")))


def payment_map(
    payments: list[dict[str, Any]],
    *,
    title: str,
    outline_path: Path | None = None,
) -> tuple[go.Figure, bool]:
    """Scatter on plain lon/lat axes. No base map."""
    fig = go.Figure()
    rings = outline_rings(outline_path)
    for ring in rings:
        fig.add_trace(
            go.Scatter(
                x=[point[0] for point in ring],
                y=[point[1] for point in ring],
                mode="lines",
                line={"color": "#334155", "width": 1},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    ordered = sorted(payments, key=lambda item: pd.Timestamp(item.get("timestamp")))
    points = []
    for item in ordered:
        lat, lon = _point(pd.Series(item))
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        points.append((item, lat, lon))
    if len(points) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[lon for _, _, lon in points],
                y=[lat for _, lat, _ in points],
                mode="lines",
                line={"color": "#64748B", "width": 1},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        work = pd.DataFrame(
            [
                {
                    "timestamp": item.get("timestamp"),
                    "payer_id": item.get("payer_id") or "map",
                    "merchant_wilaya": item.get("merchant_wilaya"),
                    "tx_latitude": lat,
                    "tx_longitude": lon,
                    "transaction_id": item.get("transaction_id"),
                }
                for item, lat, lon in points
            ]
        )
        fast = {
            (leg["start_id"], leg["end_id"])
            for leg in travel_legs(work)
            if leg["start_id"] and leg["end_id"]
        }
        for (left, lat1, lon1), (right, lat2, lon2) in zip(points, points[1:]):
            pair = (str(left.get("transaction_id") or ""), str(right.get("transaction_id") or ""))
            if pair not in fast:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[lon1, lon2],
                    y=[lat1, lat2],
                    mode="lines",
                    line={"color": "#F87171", "width": 2},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
    by_decision: dict[str, list[tuple[dict, float, float]]] = {}
    for item, lat, lon in points:
        by_decision.setdefault(str(item.get("decision") or ""), []).append((item, lat, lon))
    for decision, group in by_decision.items():
        hover = []
        for item, _, _ in group:
            stamp = pd.Timestamp(item.get("timestamp"))
            when = stamp.strftime("%Y-%m-%d %H:%M") if not pd.isna(stamp) else ""
            amount = item.get("amount_dzd")
            try:
                amount_text = f"{float(amount):.0f} DZD"
            except (TypeError, ValueError):
                amount_text = ""
            wilaya = str(item.get("merchant_wilaya") or "")
            hover.append(" · ".join(part for part in (when, amount_text, wilaya) if part))
        fig.add_trace(
            go.Scatter(
                x=[lon for _, _, lon in group],
                y=[lat for _, lat, _ in group],
                mode="markers",
                name=decision or "payment",
                marker={
                    "color": _DECISION_COLOR.get(decision, "#94A3B8"),
                    "size": 9,
                },
                text=hover,
                hoverinfo="text",
                showlegend=bool(decision),
            )
        )
    fig.update_layout(
        title={"text": title},
        xaxis={"title": {"text": "lon"}, "zeroline": False},
        yaxis={
            "title": {"text": "lat"},
            "scaleanchor": "x",
            "scaleratio": 1,
            "zeroline": False,
        },
        template=None,
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        font={"color": "#E2E8F0"},
        margin={"l": 48, "r": 24, "t": 48, "b": 40},
        legend={"orientation": "h"},
    )
    return fig, not bool(rings)
