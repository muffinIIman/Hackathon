"""Shared pieces for the offline Streamlit app.

Model, thresholds, rules, and the raw payment history are loaded once.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import config
from src.model_io import load_model
from src.rules import load_rule_severities
from src.scoring import _day_index, _load_artifacts
from src.wilaya_data import WILAYA_CENTROIDS

ASSETS = Path(__file__).resolve().parent / "assets"
DECISION_COLOR = {
    "approve": "#16A34A",
    "review": "#D97706",
    "block": "#DC2626",
}
DECISION_MEANING = {
    "approve": "Payment goes through",
    "review": "Sent to an analyst",
    "block": "Payment stopped",
}
_RECENT_COLUMNS = (
    "timestamp",
    "transaction_id",
    "amount_dzd",
    "merchant_id",
    "merchant_category",
    "device_id",
)


def icon_path(name: str) -> Path:
    """Local SVG. The name is the file stem in app/assets/."""
    path = ASSETS / f"{name}.svg"
    if not path.is_file():
        raise FileNotFoundError(f"Missing local icon {path.name}")
    return path


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.1rem; padding-bottom: 2rem; }
        .brand { font-size: 1.35rem; font-weight: 700; color: #E2E8F0; line-height: 1.1; }
        .brand-sub { color: #94A3B8; font-size: 0.78rem; margin-top: 2px; }
        .pills { display: flex; gap: 8px; justify-content: flex-end; flex-wrap: wrap; }
        .pill { background: #1E293B; color: #E2E8F0; border: 1px solid #334155;
                border-radius: 999px; padding: 4px 10px; font-size: 0.75rem;
                font-weight: 700; letter-spacing: 0.04em; }
        .pill.synth { background: #3F2E12; color: #FCD34D; border-color: #92400E; }
        .pill.offline { background: #134E4A; color: #5EEAD4; border-color: #14B8A6; }
        .section-title { font-size: 1.15rem; font-weight: 700; color: #E2E8F0; margin: 0.2rem 0 0.6rem; }
        .badge { border-radius: 12px; padding: 14px 18px; color: #ffffff; }
        .badge-word { font-size: 1.8rem; font-weight: 800; letter-spacing: 0.04em; }
        .badge-mean { font-size: 0.95rem; opacity: 0.95; margin-top: 2px; }
        .chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 10px; }
        .chip { background: #0F172A; color: #E2E8F0; border: 1px solid #14B8A6;
                border-radius: 999px; padding: 6px 10px; font-size: 0.82rem; line-height: 1.35; }
        .rule { background: #0F172A; border: 1px solid #334155; border-left: 4px solid #14B8A6;
                border-radius: 8px; padding: 8px 12px; margin-bottom: 8px; }
        .rule-name { font-weight: 800; color: #E2E8F0; }
        .rule-action { color: #5EEAD4; font-size: 0.75rem; font-weight: 700;
                       letter-spacing: 0.04em; text-transform: uppercase; }
        .rule-text { color: #CBD5E1; font-size: 0.86rem; margin-top: 2px; }
        .split { background: #0F172A; border: 1px solid #334155; border-radius: 8px;
                 padding: 10px 12px; }
        .split span { display: block; color: #94A3B8; font-size: 0.75rem; }
        .split strong { font-size: 1.15rem; text-transform: uppercase; }
        .gauge-caption { color: #94A3B8; font-size: 0.78rem; margin-bottom: 6px; }
        .track { position: relative; display: flex; height: 14px; border-radius: 999px;
                 overflow: hidden; background: #0F172A; margin-bottom: 14px; }
        .seg-ok { background: #16A34A; height: 100%; }
        .seg-mid { background: #D97706; height: 100%; }
        .seg-bad { background: #DC2626; height: 100%; }
        .needle { position: absolute; top: -3px; width: 3px; height: 20px; background: #F8FAFC;
                  border-radius: 2px; transform: translateX(-1px); }
        .profile-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
        .fact { background: #0F172A; border-radius: 8px; padding: 8px 10px; }
        .fact span { display: block; color: #94A3B8; font-size: 0.72rem; }
        .fact strong { color: #E2E8F0; font-size: 0.95rem; }
        .flow { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
        .flow-step { background: #0F172A; border: 1px solid #334155; color: #E2E8F0;
                     border-radius: 8px; padding: 8px 12px; font-weight: 700; font-size: 0.88rem; }
        .flow-arrow { color: #14B8A6; font-weight: 800; }
        .score-flag { border-radius: 10px; color: #ffffff; text-align: center; padding: 8px 10px; }
        .score-flag .num { font-size: 1.35rem; font-weight: 800; }
        .score-flag .word { font-size: 0.75rem; letter-spacing: 0.06em; font-weight: 700; }
        .card-title { font-weight: 700; color: #E2E8F0; margin-bottom: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def console_header() -> dict:
    """One-line brand bar shared by every page. Returns the cached runtime."""
    inject_css()
    bundle = runtime()
    logo_col, title_col, pill_col = st.columns([0.5, 3.2, 4.2], vertical_alignment="center")
    with logo_col:
        st.image(str(icon_path("logo")), width=40)
    with title_col:
        st.markdown(
            '<div class="brand">QR Fraud Console</div>'
            '<div class="brand-sub">Instant QR payment fraud detection</div>',
            unsafe_allow_html=True,
        )
    with pill_col:
        st.markdown(
            '<div class="pills">'
            '<span class="pill synth">SYNTHETIC DATA</span>'
            f'<span class="pill">{escape(bundle["version"])}</span>'
            '<span class="pill offline">OFFLINE</span>'
            "</div>",
            unsafe_allow_html=True,
        )
    return bundle


def section_title(title: str) -> None:
    st.markdown(f'<div class="section-title">{escape(title)}</div>', unsafe_allow_html=True)


def reason_chips(reasons: list) -> None:
    if not reasons:
        st.caption("No plain-language reason for this payment.")
        return
    chips = "".join(
        f'<span class="chip">{escape(str(text))}</span>' for text in reasons
    )
    st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)


def rule_cards(rules_fired: list) -> None:
    if not rules_fired:
        st.caption("No rule fired.")
        return
    blocks = []
    for rule in rules_fired:
        blocks.append(
            '<div class="rule">'
            f'<div class="rule-name">{escape(str(rule["name"]))}</div>'
            f'<div class="rule-action">{escape(str(rule["severity"]))}</div>'
            f'<div class="rule-text">{escape(str(rule["text"]))}</div>'
            "</div>"
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def score_gauge(score: float, review_threshold: float, block_threshold: float) -> None:
    """Full 0–1 scale, plus the top of the scale where the two cutoffs sit."""
    score_c = min(1.0, max(0.0, float(score)))
    review_c = min(1.0, max(0.0, float(review_threshold)))
    block_c = min(1.0, max(review_c, float(block_threshold)))
    review_pct = review_c * 100
    block_pct = block_c * 100
    st.markdown(
        '<div class="gauge-caption">Full scale, 0 to 1. '
        f"Review cutoff {review_c:.3f}. Block cutoff {block_c:.3f}.</div>"
        '<div class="track">'
        f'<div class="seg-ok" style="width:{review_pct:.2f}%"></div>'
        f'<div class="seg-mid" style="width:{max(0.0, block_pct - review_pct):.2f}%"></div>'
        f'<div class="seg-bad" style="width:{max(0.0, 100 - block_pct):.2f}%"></div>'
        f'<div class="needle" style="left:{score_c * 100:.2f}%"></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    window = 0.90
    span = 1.0 - window

    def _zoom(value: float) -> float:
        return min(100.0, max(0.0, (value - window) / span * 100))

    note = "Score sits left of this window." if score_c < window else "Marker is this payment."
    needle = "" if score_c < window else f'<div class="needle" style="left:{_zoom(score_c):.2f}%"></div>'
    st.markdown(
        '<div class="gauge-caption">Cutoff window, 0.90 to 1.00. '
        f"{note}</div>"
        '<div class="track">'
        f'<div class="seg-ok" style="width:{_zoom(review_c):.2f}%"></div>'
        f'<div class="seg-mid" style="width:{max(0.0, _zoom(block_c) - _zoom(review_c)):.2f}%"></div>'
        f'<div class="seg-bad" style="width:{max(0.0, 100 - _zoom(block_c)):.2f}%"></div>'
        f"{needle}"
        "</div>",
        unsafe_allow_html=True,
    )


def show_decision(result: dict) -> None:
    decision = str(result["decision"])
    model_decision = str(result["model_decision"])
    color = DECISION_COLOR.get(decision, "#334155")
    meaning = DECISION_MEANING.get(decision, "")
    icon_col, text_col = st.columns([0.7, 6], vertical_alignment="center")
    with icon_col:
        st.image(str(icon_path(decision)), width=68)
    with text_col:
        st.markdown(
            f'<div class="badge" style="background:{color}">'
            f'<div class="badge-word">{escape(decision.upper())}</div>'
            f'<div class="badge-mean">{escape(meaning)}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    score_col, gauge_col = st.columns([1, 3])
    with score_col:
        st.metric("Score", f"{float(result['score']):.6f}")
        st.caption(f"Scored in {float(result['latency_ms']):.0f} ms")
    with gauge_col:
        used = result["thresholds_used"]
        score_gauge(result["score"], used["review_threshold"], used["block_threshold"])
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="split"><span>Model decision</span>'
            f'<strong style="color:{DECISION_COLOR.get(model_decision, "#E2E8F0")}">'
            f"{escape(model_decision)}</strong></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="split"><span>Final decision</span>'
            f'<strong style="color:{color}">{escape(decision)}</strong></div>',
            unsafe_allow_html=True,
        )
    st.markdown('<div class="card-title" style="margin-top:12px">Reasons</div>', unsafe_allow_html=True)
    reason_chips(result["reasons"])
    st.markdown('<div class="card-title">Rules fired</div>', unsafe_allow_html=True)
    rule_cards(result["rules_fired"])


def payer_snapshot(bundle: dict, payer_id: str, before: pd.Timestamp) -> dict:
    """Past-only profile for the payer card. Does not score the payment."""
    empty = pd.DataFrame(columns=["date", "amount", "merchant", "category"])
    indexes = bundle["payer_index"].get(payer_id, [])
    if not indexes:
        return {
            "known": False,
            "home": None,
            "median_amount": None,
            "usual_device": None,
            "n_payments": 0,
            "n_shops": 0,
            "recent": empty,
        }
    past = bundle["raw"].iloc[indexes]
    past = past.loc[past["timestamp"] < before]
    if past.empty:
        return {
            "known": True,
            "home": payer_home(bundle, payer_id),
            "median_amount": None,
            "usual_device": None,
            "n_payments": 0,
            "n_shops": 0,
            "recent": empty,
        }
    devices = [device for device in past["device_id"].tolist() if isinstance(device, str) and device]
    os_values = past["device_os"].tolist() if "device_os" in past.columns else []
    systems = [system for system in os_values if isinstance(system, str) and system]
    usual = Counter(devices).most_common(1)[0][0] if devices else "missing"
    if systems and devices:
        usual = f"{usual} · {Counter(systems).most_common(1)[0][0]}"
    recent = past.sort_values("timestamp").tail(10).iloc[::-1]
    table = pd.DataFrame(
        {
            "date": recent["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
            "amount": recent["amount_dzd"].astype(float).round(0),
            "merchant": recent["merchant_id"].astype(str),
            "category": recent["merchant_category"].astype(str),
        }
    )
    return {
        "known": True,
        "home": payer_home(bundle, payer_id),
        "median_amount": float(past["amount_dzd"].median()),
        "usual_device": usual,
        "n_payments": int(len(past)),
        "n_shops": int(past["merchant_id"].nunique()),
        "recent": table,
    }


def page_header(title: str, icon_name: str) -> None:
    icon_col, title_col = st.columns([1, 12])
    with icon_col:
        st.image(str(icon_path(icon_name)), width=48)
    with title_col:
        st.header(title)


def synthetic_banner() -> None:
    st.markdown(
        '<div style="background:#fff3cd;color:#6b5200;padding:12px 16px;'
        'border-radius:8px;font-weight:700;margin-bottom:12px;">'
        "SYNTHETIC DATA — these payments are generated, not real customers."
        "</div>",
        unsafe_allow_html=True,
    )


def decision_badge(decision: str) -> None:
    color = DECISION_COLOR.get(decision, "#333333")
    icon_col, text_col = st.columns([1, 8])
    with icon_col:
        st.image(str(icon_path(decision)), width=72)
    with text_col:
        st.markdown(
            f'<div style="background:{color};color:#ffffff;padding:18px 20px;'
            f'border-radius:10px;font-size:32px;font-weight:700;">'
            f"{decision.upper()}</div>",
            unsafe_allow_html=True,
        )


def simulated_tag() -> None:
    st.markdown(
        '<span class="pill synth">SIMULATED</span>',
        unsafe_allow_html=True,
    )


def _indexes(raw: pd.DataFrame) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    payer_index: dict[str, list[int]] = {}
    merchant_index: dict[str, list[int]] = {}
    for i, (payer_id, merchant_id) in enumerate(zip(raw["payer_id"], raw["merchant_id"])):
        payer_index.setdefault(payer_id, []).append(i)
        merchant_index.setdefault(merchant_id, []).append(i)
    return payer_index, merchant_index


@st.cache_resource
def runtime() -> dict:
    """Load the saved model, thresholds, rules, and payment history once."""
    model, preprocess = load_model()
    _load_artifacts()
    version = config.MODEL_VERSION_TXT.read_text(encoding="utf-8").strip()
    raw = pd.read_csv(
        config.RAW_TRANSACTIONS_CSV,
        parse_dates=["timestamp", "merchant_registration_date"],
    )
    raw["day"] = _day_index(raw["timestamp"])
    raw = raw.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    payer_index, merchant_index = _indexes(raw)
    return {
        "model": model,
        "preprocess": preprocess,
        "version": version,
        "thresholds": json.loads(config.THRESHOLDS_JSON.read_text(encoding="utf-8")),
        "severities": load_rule_severities(),
        "raw": raw,
        "payer_index": payer_index,
        "merchant_index": merchant_index,
        "last_ts": raw["timestamp"].max(),
        "payers": sorted(payer_index),
        "merchants": sorted(merchant_index),
        "wilayas": sorted(WILAYA_CENTROIDS),
    }


def history_before(bundle: dict, payer_id: str, merchant_id: str, when: pd.Timestamp) -> pd.DataFrame:
    """Earlier payments for this payer or merchant.

    ``score_payment`` only reads those rows, so the score matches passing
    the entire earlier log and stays well under a second.
    """
    raw: pd.DataFrame = bundle["raw"]
    indexes = bundle["payer_index"].get(payer_id, []) + bundle["merchant_index"].get(merchant_id, [])
    if not indexes:
        return raw.iloc[0:0]
    history = raw.iloc[indexes]
    history = history.loc[history["timestamp"] < when]
    return history.drop_duplicates(subset=["transaction_id"])


def payer_home(bundle: dict, payer_id: str) -> str | None:
    indexes = bundle["payer_index"].get(payer_id) or []
    if not indexes:
        return None
    return str(bundle["raw"].iloc[indexes[0]]["payer_home_wilaya"])


def merchant_fields(bundle: dict, merchant_id: str) -> tuple[str, str, object]:
    row = bundle["raw"].iloc[bundle["merchant_index"][merchant_id][0]]
    return str(row["merchant_category"]), str(row["merchant_wilaya"]), row["merchant_registration_date"]


def choose_device(bundle: dict, payer_id: str, choice: str) -> str | None:
    if choice == "missing":
        return None
    indexes = bundle["payer_index"].get(payer_id, [])
    seen: list[str] = []
    if indexes:
        for device in bundle["raw"].iloc[indexes]["device_id"].tolist():
            if isinstance(device, str) and device:
                seen.append(device)
    if choice == "usual":
        if not seen:
            return "D_APP_USUAL"
        return Counter(seen).most_common(1)[0][0]
    candidate = "D_APP_NEW"
    taken = set(seen)
    n = 1
    while candidate in taken:
        n += 1
        candidate = f"D_APP_NEW_{n}"
    return candidate


def choose_coordinates(home_wilaya: str, choice: str) -> tuple[float, float] | None:
    if choice == "missing":
        return None
    if choice == "home wilaya":
        return WILAYA_CENTROIDS[home_wilaya]
    for name, pair in WILAYA_CENTROIDS.items():
        if name != home_wilaya:
            return pair
    return None


def recent_payments(bundle: dict, payer_id: str, before: pd.Timestamp, n: int = 10) -> pd.DataFrame:
    raw: pd.DataFrame = bundle["raw"]
    past = raw.loc[(raw["payer_id"] == payer_id) & (raw["timestamp"] < before)]
    return past.loc[:, list(_RECENT_COLUMNS)].tail(n)
