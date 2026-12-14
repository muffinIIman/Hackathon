"""Overview of the saved test evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import SCENARIO_LABELS, evaluation, icon_path

st.set_page_config(
    page_title="Overview",
    page_icon=icon_path("logo"),
    layout="wide",
)

from app.common import shell


def _kpis(report: dict) -> str:
    model = report["model_alone"]
    decisions = model["decisions"]
    fraud_total = int(report["test_period"]["fraud_count"])
    legit_total = int(report["test_period"]["legit_count"])
    caught = int(decisions["review"]["fraud"]) + int(decisions["block"]["fraud"])
    caught_pct = 100.0 * caught / fraud_total
    false_n = int(model["legit_wrongly_flagged"])
    false_pct = 100.0 * false_n / legit_total
    cards = [
        ("Approved", f"{int(decisions['approve']['payments']):,}", "#34D399", f"{int(decisions['approve']['fraud']):,} missed fraud"),
        ("Sent to review", f"{int(decisions['review']['payments']):,}", "#FBBF24", f"{int(decisions['review']['fraud']):,} fraud · {int(decisions['review']['legit']):,} legit"),
        ("Blocked", f"{int(decisions['block']['payments']):,}", "#F87171", f"{100 * model['block_precision']:.1f}% block precision"),
        ("Fraud caught", f"{caught_pct:.1f}%", "#5EEAD4", f"{caught:,} of {fraud_total:,}"),
        ("False alarms", f"{false_pct:.3f}%", "#FBBF24", f"{false_n:,} of {legit_total:,} legit"),
        ("PR-AUC", f"{model['pr_auc']:.3f}", "#E2E8F0", f"v1 was {report['v1_pr_auc']:.3f}"),
    ]
    parts = []
    for label, value, color, sub in cards:
        parts.append(
            '<div class="kpi">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="color:{color}">{value}</div>'
            f'<div class="kpi-sub">{sub}</div>'
            "</div>"
        )
    return f'<div class="kpi-grid">{"".join(parts)}</div>'


def _scenarios(report: dict) -> str:
    rows = report["model_alone"]["per_scenario_recall"]
    weakest = min(rows, key=lambda row: row["recall"])["scenario"]
    lines = []
    for row in rows:
        name = SCENARIO_LABELS.get(row["scenario"], row["scenario"])
        width = max(0.0, min(100.0, 100.0 * float(row["recall"])))
        tone = "weak" if row["scenario"] == weakest else ""
        lines.append(
            '<div class="bar-row">'
            f'<div class="bar-name">{name}</div>'
            f'<div class="bar-track"><div class="bar-fill {tone}" style="width:{width:.1f}%"></div></div>'
            f'<div class="bar-count">{int(row["caught"])}/{int(row["fraud"])}</div>'
            "</div>"
        )
    return (
        '<div class="scenario"><div class="card-title">Fraud caught by scenario</div>'
        + "".join(lines)
        + "</div>"
    )


def render_home() -> None:
    report = evaluation()
    rows = int(report["test_period"]["rows"])
    shell(
        "overview",
        "Overview",
        f"Test period · days 76–90 · {rows:,} payments scored",
    )
    st.markdown(_kpis(report), unsafe_allow_html=True)
    st.caption("Model alone on the held-out test period. The decision log is the local sample an analyst works from.")
    st.markdown(_scenarios(report), unsafe_allow_html=True)


render_home()
