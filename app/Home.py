"""Instant QR Payment Fraud Detection — offline Streamlit entrypoint."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go
import streamlit as st

from app.common import console_header, icon_path, section_title
from src.db import get_metrics

st.set_page_config(
    page_title="QR Fraud Console",
    page_icon=icon_path("logo"),
    layout="wide",
)

_FLOW = ("Payment", "Features", "Model + Rules", "Decision", "Analyst")


def _decision_chart(counts: dict) -> None:
    labels = ["Approve", "Review", "Block"]
    keys = ["approve", "review", "block"]
    values = [int(counts[key]) for key in keys]
    colors = ["#16A34A", "#D97706", "#DC2626"]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{value:,}" for value in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        height=280,
        bargap=0.4,
        yaxis={"gridcolor": "#334155", "title": ""},
        xaxis={"title": ""},
        showlegend=False,
    )
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False, "staticPlot": True},
    )


def _how_it_works() -> None:
    pieces = []
    for index, step in enumerate(_FLOW):
        if index:
            pieces.append('<span class="flow-arrow">→</span>')
        pieces.append(f'<span class="flow-step">{step}</span>')
    st.markdown(f'<div class="flow">{"".join(pieces)}</div>', unsafe_allow_html=True)


def render_home() -> None:
    console_header()
    section_title("Operations")
    metrics = get_metrics()
    counts = metrics["by_decision"]
    tiles = [
        ("Payments scored", metrics["n_decisions"], "logo"),
        ("Approved", counts["approve"], "approve"),
        ("In review", counts["review"], "review"),
        ("Blocked", counts["block"], "block"),
        ("False alarms", metrics["legit_wrongly_flagged"], "alarm"),
        ("Missed fraud", metrics["fraud_missed_known_label"], "miss"),
        ("Confirmed by analyst", metrics["confirmed_fraud_disposition_human"], "analyst"),
    ]
    columns = st.columns(len(tiles))
    for column, (label, value, icon_name) in zip(columns, tiles):
        with column:
            with st.container(border=True):
                st.image(str(icon_path(icon_name)), width=28)
                st.metric(label, f"{value:,}")
    st.caption(
        "Confirmed by analyst counts human reviews only. "
        f"Simulated confirmations stay separate: "
        f"{metrics['confirmed_fraud_disposition_simulated']:,}."
    )
    chart_col, flow_col = st.columns([1.15, 1])
    with chart_col:
        with st.container(border=True):
            section_title("Decisions")
            _decision_chart(counts)
    with flow_col:
        with st.container(border=True):
            section_title("How it works")
            _how_it_works()
            st.caption(
                "Each payment is scored from its own past. "
                "The final decision is the stricter of the model and the rules."
            )


render_home()
