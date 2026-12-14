"""Instant QR Payment Fraud Detection — offline Streamlit entrypoint."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import icon_path, page_header, runtime, synthetic_banner
from src.db import get_metrics

st.set_page_config(
    page_title="Instant QR Payment Fraud Detection",
    page_icon=icon_path("logo"),
    layout="wide",
)


def render_home() -> None:
    page_header("Instant QR Payment Fraud Detection", "home")
    synthetic_banner()
    bundle = runtime()
    metrics = get_metrics()
    counts = metrics["by_decision"]
    st.caption(f"Model {bundle['version']}")
    tiles = [
        ("Payments scored", metrics["n_decisions"], "logo"),
        ("Approve", counts["approve"], "approve"),
        ("Review", counts["review"], "review"),
        ("Block", counts["block"], "block"),
        ("Flagged", metrics["flagged_review_or_block"], "review"),
        ("Confirmed by label", metrics["flagged_confirmed_by_known_label"], "block"),
        ("Confirmed by analyst", metrics["confirmed_fraud_disposition_human"], "block"),
        ("Confirmed by analyst, simulated", metrics["confirmed_fraud_disposition_simulated"], "block"),
        ("False alarms", metrics["legit_wrongly_flagged"], "review"),
        ("Missed fraud", metrics["fraud_missed_known_label"], "approve"),
    ]
    for start in range(0, len(tiles), 4):
        columns = st.columns(4)
        for column, (label, value, icon_name) in zip(columns, tiles[start : start + 4]):
            with column:
                st.image(str(icon_path(icon_name)), width=36)
                st.metric(label, f"{value:,}")


render_home()
