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

configure_page("nav.overview")

from app.common import decision_label, evaluation, format_when, guard, money, payment_clocks, scenario_name, shell
from app.i18n import t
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
        (t("home.kpi.approved"), f"{int(decisions['approve']['payments']):,}", "#34D399", t("home.sub.missed", n=f"{int(decisions['approve']['fraud']):,}")),
        (t("home.kpi.review"), f"{int(decisions['review']['payments']):,}", "#FBBF24", t("home.sub.review", fraud=f"{int(decisions['review']['fraud']):,}", legit=f"{int(decisions['review']['legit']):,}")),
        (t("home.kpi.blocked"), f"{int(decisions['block']['payments']):,}", "#F87171", t("home.sub.block", pct=f"{100 * model['block_precision']:.1f}")),
        (t("home.kpi.caught"), f"{caught_pct:.1f}%", "#5EEAD4", t("home.sub.caught", caught=f"{caught:,}", total=f"{fraud_total:,}")),
        (t("home.kpi.alarms"), f"{false_pct:.2f}%", "#FBBF24", t("home.sub.alarms", n=f"{false_n:,}", total=f"{legit_total:,}")),
        (t("home.kpi.prauc"), f"{model['pr_auc']:.4f}", "#E2E8F0", t("home.sub.v1", value=f"{report['v1_pr_auc']:.4f}")),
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
        name = escape(scenario_name(row["scenario"]))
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
        f'<div class="scenario"><div class="card-title">{escape(t("home.scenario"))}</div>'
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
        return f'<div class="prose">{escape(t("home.empty_log"))}</div>'
    peak = max(counts.values()) or 1
    lines = []
    for name in ("approve", "review", "block"):
        width = 100.0 * counts[name] / peak
        lines.append(
            '<div class="bar-row">'
            f'<div class="bar-name">{escape(decision_label(name))}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%;background:{_DECISION_COLOR[name]}"></div></div>'
            f'<div class="bar-count">{counts[name]:,}</div>'
            "</div>"
        )
    return "".join(lines)


def _flow() -> str:
    steps = (
        t("flow.payment"),
        t("flow.features"),
        t("flow.model"),
        t("flow.decision"),
        t("flow.analyst"),
    )
    parts = []
    for index, step in enumerate(steps):
        if index:
            parts.append('<span class="flow-arrow">→</span>')
        parts.append(f'<span class="flow-step">{escape(step)}</span>')
    return f'<div class="flow">{"".join(parts)}</div>'


def _recent(rows: list[dict], clocks: dict[str, str]) -> str:
    latest = list(reversed(rows[-5:]))
    if not latest:
        return f'<div class="prose">{escape(t("home.empty_recent"))}</div>'
    lines = []
    for row in latest:
        stamp = clocks.get(str(row["transaction_id"])) or row["scored_at"]
        when = format_when(stamp)
        color = _DECISION_COLOR.get(str(row["decision"]), "#E2E8F0")
        lines.append(
            '<div class="activity-row">'
            f'<span style="color:{color};font-weight:700">{escape(decision_label(str(row["decision"])))}</span>'
            f'<span>{escape(str(row["payer_id"]))}</span>'
            f'<span>{escape(money(float(row["amount_dzd"])))}</span>'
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
        t("nav.overview"),
        t("home.subtitle", rows=f"{rows:,}"),
    )
    st.markdown(_kpis(report), unsafe_allow_html=True)
    st.caption(t("home.caption"))
    st.markdown(_scenarios(report), unsafe_allow_html=True)
    logged = list_log_rows()
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown(
                f'<div class="card-title">{escape(t("home.log_title"))}</div>'
                f'<div class="prose" style="margin-bottom:8px">{escape(t("home.log_note"))}</div>'
                + _distribution(logged),
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True):
            st.markdown(
                f'<div class="card-title">{escape(t("home.how"))}</div>'
                + _flow(),
                unsafe_allow_html=True,
            )
    with st.container(border=True):
        st.markdown(
            f'<div class="card-title">{escape(t("home.recent"))}</div>'
            + _recent(logged, payment_clocks()),
            unsafe_allow_html=True,
        )


guard(render_home)
