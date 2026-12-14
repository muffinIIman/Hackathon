"""Saved test-set charts. The model is not rescored here."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go
import streamlit as st

from app.common import SCENARIO_LABELS, evaluation, icon_path

st.set_page_config(
    page_title="Model performance",
    page_icon=icon_path("nav_performance"),
    layout="wide",
)

from app.common import section_title, shell


def _chart(figure: go.Figure) -> None:
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "system-ui, sans-serif", "color": "#E2E8F0"},
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        height=320,
        showlegend=False,
    )
    figure.update_xaxes(gridcolor="#243049", title="")
    figure.update_yaxes(gridcolor="#243049", title="")
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False, "staticPlot": True},
    )


def render() -> None:
    report = evaluation()
    rows = int(report["test_period"]["rows"])
    shell(
        "performance",
        "Model performance",
        f"Test period · days 76–90 · {rows:,} payments scored",
    )
    model = report["model_alone"]
    decisions = model["decisions"]
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            section_title("Decisions")
            _chart(
                go.Figure(
                    go.Bar(
                        x=["Approve", "Review", "Block"],
                        y=[
                            int(decisions["approve"]["payments"]),
                            int(decisions["review"]["payments"]),
                            int(decisions["block"]["payments"]),
                        ],
                        marker_color=["#34D399", "#FBBF24", "#F87171"],
                    )
                )
            )
    with right:
        with st.container(border=True):
            section_title("Fraud caught by scenario")
            scenarios = model["per_scenario_recall"]
            weakest = min(scenarios, key=lambda row: row["recall"])["scenario"]
            _chart(
                go.Figure(
                    go.Bar(
                        y=[SCENARIO_LABELS.get(row["scenario"], row["scenario"]) for row in scenarios],
                        x=[100.0 * float(row["recall"]) for row in scenarios],
                        orientation="h",
                        marker_color=[
                            "#FBBF24" if row["scenario"] == weakest else "#14B8A6" for row in scenarios
                        ],
                    )
                )
            )
    caught = int(decisions["review"]["fraud"]) + int(decisions["block"]["fraud"])
    fraud_total = int(report["test_period"]["fraud_count"])
    st.caption(
        f"Model alone. PR-AUC {model['pr_auc']:.3f}. "
        f"Block precision {100 * model['block_precision']:.1f}%. "
        f"Fraud caught {caught:,} of {fraud_total:,}. "
        f"v1 PR-AUC was {report['v1_pr_auc']:.3f}."
    )


render()
