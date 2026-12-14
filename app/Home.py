"""Overview of the saved test evaluation."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page

configure_page("Overview")

from app.common import SCENARIO_LABELS, evaluation, format_when, guard, payment_clocks, shell
from src.db import list_log_rows

_DECISION_COLOR = {
    "approve": "#34D399",
    "review": "#FBBF24",
    "block": "#F87171",
}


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
        ("False alarms", f"{false_pct:.2f}%", "#FBBF24", f"{false_n:,} of {legit_total:,} legit"),
        ("PR-AUC", f"{model['pr_auc']:.4f}", "#E2E8F0", f"v1 was {report['v1_pr_auc']:.4f}"),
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


def _distribution(rows: list[dict]) -> str:
    counts = {"approve": 0, "review": 0, "block": 0}
    for row in rows:
        name = str(row.get("decision") or "")
        if name in counts:
            counts[name] += 1
    if not rows:
        return '<div class="prose">No scored payments in the local log yet.</div>'
    peak = max(counts.values()) or 1
    lines = []
    for name in ("approve", "review", "block"):
        width = 100.0 * counts[name] / peak
        lines.append(
            '<div class="bar-row">'
            f'<div class="bar-name">{name.capitalize()}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%;background:{_DECISION_COLOR[name]}"></div></div>'
            f'<div class="bar-count">{counts[name]:,}</div>'
            "</div>"
        )
    return "".join(lines)


def _flow() -> str:
    steps = ("Payment", "Features", "Model + Rules", "Decision", "Analyst")
    parts = []
    for index, step in enumerate(steps):
        if index:
            parts.append('<span class="flow-arrow">→</span>')
        parts.append(f'<span class="flow-step">{escape(step)}</span>')
    return f'<div class="flow">{"".join(parts)}</div>'


def _recent(rows: list[dict], clocks: dict[str, str]) -> str:
    latest = list(reversed(rows[-5:]))
    if not latest:
        return '<div class="prose">No payment has been scored into the local log yet.</div>'
    lines = []
    for row in latest:
        stamp = clocks.get(str(row["transaction_id"])) or row["scored_at"]
        when = format_when(stamp)
        color = _DECISION_COLOR.get(str(row["decision"]), "#E2E8F0")
        lines.append(
            '<div class="activity-row">'
            f'<span style="color:{color};font-weight:700">{escape(str(row["decision"]))}</span>'
            f'<span>{escape(str(row["payer_id"]))}</span>'
            f'<span>{float(row["amount_dzd"]):,.2f} DZD</span>'
            f'<span>{float(row["score"]):.4f}</span>'
            f"<span>{escape(when)}</span>"
            "</div>"
        )
    return "".join(lines)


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
    logged = list_log_rows()
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Decisions in the log</div>'
                '<div class="prose" style="margin-bottom:8px">Approve, review and block in the local log.</div>'
                + _distribution(logged),
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">How it works</div>'
                + _flow(),
                unsafe_allow_html=True,
            )
    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Recent activity</div>'
            + _recent(logged, payment_clocks()),
            unsafe_allow_html=True,
        )


guard(render_home)
