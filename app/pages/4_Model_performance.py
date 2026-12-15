"""Test-set performance. Every figure is read from saved files. Nothing is rescored."""
from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go
import streamlit as st

from app.common import configure_page

configure_page("nav.performance")

from app.common import decision_label, evaluation, guard, scenario_name, section_title, shell, test_curve
from app.i18n import t
from src import config
from src.db import get_metrics

def _pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.{digits}f}%"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(
        f"<th class='{'num' if index else ''}'>{escape(cell)}</th>"
        for index, cell in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = "".join(
            f"<td class='{'num' if index else ''}'>{escape(cell)}</td>"
            for index, cell in enumerate(row)
        )
        body.append(f"<tr>{cells}</tr>")
    return (
        "<div class='table-scroll'><table class='pct'><thead><tr>"
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _kpis(report: dict) -> str:
    model = report["model_alone"]
    decisions = model["decisions"]
    fraud_total = int(report["test_period"]["fraud_count"])
    missed = int(decisions["approve"]["fraud"])
    cards = [
        (t("perf.kpi.prauc"), f"{float(model['pr_auc']):.4f}", "#E2E8F0", t("perf.kpi.prauc_sub")),
        (t("perf.kpi.block"), _pct(model["block_precision"]), "#34D399", t("perf.kpi.block_sub")),
        (
            t("perf.kpi.rbp"),
            _pct(model["review_block_precision"]),
            "#5EEAD4",
            t("perf.kpi.rbp_sub"),
        ),
        (
            t("perf.kpi.rbr"),
            _pct(model["review_block_recall"]),
            "#5EEAD4",
            t("perf.kpi.rbr_sub", n=f"{fraud_total:,}"),
        ),
        (
            t("perf.kpi.legit"),
            f"{int(model['legit_wrongly_flagged']):,}",
            "#FBBF24",
            t("perf.kpi.legit_sub", pct=_pct(model["legit_wrongly_flagged_rate"])),
        ),
        (
            t("perf.kpi.missed"),
            f"{missed:,}",
            "#F87171",
            t("perf.kpi.missed_sub", pct=_pct(missed / fraud_total)),
        ),
    ]
    parts = []
    for label, value, color, sub in cards:
        parts.append(
            '<div class="kpi">'
            f'<div class="kpi-label">{escape(label)}</div>'
            f'<div class="kpi-value" style="color:{color}">{escape(value)}</div>'
            f'<div class="kpi-sub">{escape(sub)}</div>'
            "</div>"
        )
    return f'<div class="kpi-grid">{"".join(parts)}</div>'


def _pr_chart(curve: dict, *, zoom: bool = False) -> None:
    points = curve["points"]
    review = curve["operating_points"]["review"]
    block = curve["operating_points"]["block"]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[float(row["recall"]) for row in points],
            y=[float(row["precision"]) for row in points],
            mode="lines",
            name=t("perf.trace.pr"),
            line={"color": "#14B8A6", "width": 2.5},
            hovertemplate=(
                t("perf.axis.recall")
                + " %{x:.3f}<br>"
                + t("perf.axis.precision")
                + " %{y:.3f}<extra></extra>"
            ),
        )
    )
    for point, color, symbol in (
        (review, "#FBBF24", "circle"),
        (block, "#F87171", "diamond"),
    ):
        if point["precision"] is None:
            continue
        label = t("decision.review") if point is review else t("decision.block")
        figure.add_trace(
            go.Scatter(
                x=[float(point["recall"])],
                y=[float(point["precision"])],
                mode="markers",
                name=t("perf.point", label=label, threshold=f"{float(point['threshold']):.3f}"),
                marker={
                    "color": color,
                    "size": 16 if zoom else 14,
                    "symbol": symbol,
                    "line": {"color": "#0B1220", "width": 1},
                },
                hovertemplate=(
                    t("perf.point", label=label, threshold=f"{float(point['threshold']):.4f}")
                    + "<br>"
                    + t("perf.axis.recall")
                    + " %{x:.3f}<br>"
                    + t("perf.axis.precision")
                    + " %{y:.3f}<extra></extra>"
                ),
            )
        )
    if zoom:
        for point, color, name, ax, ay in (
            (review, "#FBBF24", t("decision.review"), 36, 54),
            (block, "#F87171", t("decision.block"), -48, -58),
        ):
            if point["precision"] is None:
                continue
            figure.add_annotation(
                x=float(point["recall"]),
                y=float(point["precision"]),
                text=(
                    f"{name}<br>{100 * float(point['precision']):.1f}% {t('perf.word.precision')}"
                    f"<br>{100 * float(point['recall']):.1f}% {t('perf.word.recall')}"
                ),
                showarrow=True,
                arrowhead=0,
                arrowwidth=1.2,
                arrowcolor=color,
                ax=ax,
                ay=ay,
                font={"color": color, "size": 12},
                bgcolor="#111A2E",
                bordercolor=color,
                borderwidth=1,
                borderpad=4,
                align="left",
            )
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "system-ui, sans-serif", "color": "#E2E8F0"},
        margin={"l": 8, "r": 8, "t": 36, "b": 8},
        height=460 if zoom else 400,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 12, "color": "#E2E8F0"},
        },
    )
    span = [0.80, 1.00] if zoom else [0, 1.02]
    axis = {
        "gridcolor": "#243049",
        "zerolinecolor": "#243049",
        "linecolor": "#243049",
        "tickfont": {"color": "#94A3B8"},
        "title_font": {"color": "#94A3B8"},
        "range": span,
    }
    figure.update_xaxes(title_text=t("perf.axis.recall"), **axis)
    figure.update_yaxes(title_text=t("perf.axis.precision"), **axis)
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def _decision_rows(model: dict) -> list[list[str]]:
    rows = []
    for name in ("approve", "review", "block"):
        row = model["decisions"][name]
        rows.append(
            [
                decision_label(name),
                f"{int(row['fraud']):,}",
                f"{int(row['legit']):,}",
                f"{int(row['payments']):,}",
            ]
        )
    return rows


def _tradeoff_rows(curve: dict) -> list[list[str]]:
    rows = []
    for row in curve["tradeoff"]:
        label = f"{100 * float(row['target_recall']):.0f}%"
        if not row["reached"]:
            rows.append([label, "—", "—", "—"])
            continue
        rows.append(
            [
                label,
                f"{int(row['flagged']):,}",
                f"{int(row['false_alarms']):,}",
                f"{int(row['missed_fraud']):,}",
            ]
        )
    return rows


def _tradeoff_sentence(curve: dict) -> str:
    reached = [row for row in curve["tradeoff"] if row.get("reached")]
    if len(reached) < 2:
        return t("perf.tradeoff_short")
    low, high = reached[0], reached[-1]
    return t(
        "perf.tradeoff_long",
        low_recall=f"{100 * float(low['target_recall']):.0f}",
        low_miss=f"{int(low['missed_fraud']):,}",
        low_flags=f"{int(low['false_alarms']):,}",
        high_recall=f"{100 * float(high['target_recall']):.0f}",
        high_miss=f"{int(high['missed_fraud']):,}",
        high_flags=f"{int(high['false_alarms']):,}",
    )


def _scenario_bars(model: dict) -> str:
    rows = model["per_scenario_recall"]
    weakest = min(rows, key=lambda row: float(row["recall"]))["scenario"]
    lines = []
    for row in rows:
        name = scenario_name(row["scenario"])
        width = max(0.0, min(100.0, 100.0 * float(row["recall"])))
        tone = "weak" if row["scenario"] == weakest else ""
        lines.append(
            '<div class="bar-row">'
            f'<div class="bar-name">{escape(name)}</div>'
            f'<div class="bar-track"><div class="bar-fill {tone}" style="width:{width:.1f}%"></div></div>'
            f'<div class="bar-count">{int(row["caught"])}/{int(row["fraud"])}</div>'
            "</div>"
        )
    return "".join(lines)


def _comparison_rows(v1: dict, v2: dict) -> list[list[str]]:
    left, right = v1["model_alone"], v2["model_alone"]

    def missed(block: dict) -> str:
        return f"{int(block['decisions']['approve']['fraud']):,}"

    def legit(block: dict) -> str:
        return (
            f"{int(block['legit_wrongly_flagged']):,} "
            f"({_pct(block['legit_wrongly_flagged_rate'])})"
        )

    return [
        [
            t("perf.row.payments"),
            f"{int(v1['test_period']['rows']):,}",
            f"{int(v2['test_period']['rows']):,}",
        ],
        [
            t("perf.row.frauds"),
            f"{int(v1['test_period']['fraud_count']):,}",
            f"{int(v2['test_period']['fraud_count']):,}",
        ],
        [t("perf.kpi.prauc"), f"{float(left['pr_auc']):.4f}", f"{float(right['pr_auc']):.4f}"],
        [t("perf.kpi.block"), _pct(left["block_precision"]), _pct(right["block_precision"])],
        [
            t("perf.kpi.rbp"),
            _pct(left["review_block_precision"]),
            _pct(right["review_block_precision"]),
        ],
        [
            t("perf.kpi.rbr"),
            _pct(left["review_block_recall"]),
            _pct(right["review_block_recall"]),
        ],
        [t("perf.kpi.legit"), legit(left), legit(right)],
        [t("perf.kpi.missed"), missed(left), missed(right)],
    ]


def _log_card(metrics: dict) -> str:
    simulated = int(metrics["confirmed_fraud_disposition_simulated"])
    facts = [
        (t("perf.log.flagged"), f"{int(metrics['flagged_review_or_block']):,}", "#E2E8F0"),
        (t("perf.log.label"), f"{int(metrics['flagged_confirmed_by_known_label']):,}", "#5EEAD4"),
        (t("perf.log.human"), f"{int(metrics['confirmed_fraud_disposition_human']):,}", "#34D399"),
        (t("perf.log.sim"), f"{simulated:,}", "#FBBF24"),
    ]
    cells = []
    for label, value, color in facts:
        cells.append(
            '<div class="fact">'
            f"<span>{escape(label)}</span>"
            f'<strong style="color:{color}">{escape(value)}</strong>'
            "</div>"
        )
    return (
        f'<div class="profile-grid">{"".join(cells)}</div>'
        f'<div class="prose">{escape(t("perf.log.note", n=f"{int(metrics['n_decisions']):,}"))}</div>'
    )


def _rules_card(report: dict) -> str:
    rules = report["rules_review_where_model_approved"]
    fraud = int(rules["fraud"])
    legit = int(rules["legit"])
    facts = (
        '<div class="profile-grid">'
        f'<div class="fact"><span>{escape(t("perf.rules.fraud"))}</span>'
        f"<strong>{fraud:,}</strong></div>"
        f'<div class="fact"><span>{escape(t("perf.rules.legit"))}</span>'
        f'<strong style="color:#FBBF24">{legit:,}</strong></div>'
        "</div>"
    )
    per_rule = [
        [row["rule"], f"{int(row['payments']):,}", f"{int(row['fraud']):,}", f"{int(row['legit']):,}"]
        for row in rules["per_rule"]
    ]
    return (
        facts
        + '<div class="prose" style="margin-bottom:12px">'
        + escape(
            t(
                "perf.rules.note",
                n=f"{int(rules['unique_payments']):,}",
                fraud=f"{fraud:,}",
                legit=f"{legit:,}",
            )
        )
        + "</div>"
        + _table(
            [t("perf.col.rule"), t("perf.col.payments"), t("perf.col.fraud"), t("perf.col.legit")],
            per_rule,
        )
    )


def render() -> None:
    report = evaluation()
    rows = int(report["test_period"]["rows"])
    shell(
        "performance",
        t("nav.performance"),
        t("perf.subtitle", rows=f"{rows:,}"),
    )
    st.markdown(f'<div class="notice">{escape(t("perf.banner"))}</div>', unsafe_allow_html=True)
    curve_path = config.MODELS_DIR / "test_curve_v2.json"
    if not curve_path.is_file():
        st.error(t("perf.curve_missing"))
        return
    curve = test_curve()
    v1 = json.loads((config.MODELS_DIR / "test_metrics_v1.json").read_text(encoding="utf-8"))
    model = report["model_alone"]

    st.markdown(_kpis(report), unsafe_allow_html=True)
    st.caption(t("perf.caption"))

    chart_col, table_col = st.columns([1.45, 1])
    with chart_col:
        with st.container(border=True):
            section_title(t("perf.pr"))
            _pr_chart(curve)
            st.markdown(
                f'<div class="card-title" style="margin-top:8px">{escape(t("perf.zoom"))}</div>'
                f'<div class="prose" style="margin-bottom:8px">{escape(t("perf.zoom_note"))}</div>',
                unsafe_allow_html=True,
            )
            _pr_chart(curve, zoom=True)
            review = curve["operating_points"]["review"]
            block = curve["operating_points"]["block"]
            operating = t(
                "perf.operating",
                review=f"{float(review['threshold']):.3f}",
                review_precision=_pct(review["precision"]),
                review_recall=_pct(review["recall"]),
                block=f"{float(block['threshold']):.3f}",
                block_precision=_pct(block["precision"]),
                block_recall=_pct(block["recall"]),
            )
            st.markdown(
                f'<div class="prose">{escape(operating)}</div>',
                unsafe_allow_html=True,
            )
    with table_col:
        with st.container(border=True):
            section_title(t("perf.decisions"))
            st.markdown(
                f'<div class="prose" style="margin-bottom:12px">{escape(t("perf.decisions_note"))}</div>'
                + _table(
                    [
                        t("perf.col.decision"),
                        t("perf.col.fraud"),
                        t("perf.col.legit"),
                        t("perf.col.payments"),
                    ],
                    _decision_rows(model),
                ),
                unsafe_allow_html=True,
            )

    trade_col, log_col = st.columns(2)
    with trade_col:
        with st.container(border=True):
            section_title(t("perf.tradeoff"))
            st.markdown(
                f'<div class="prose" style="margin-bottom:12px">{escape(t("perf.tradeoff_note"))}</div>'
                + _table(
                    [
                        t("perf.col.recall"),
                        t("perf.col.flagged"),
                        t("perf.col.alarms"),
                        t("perf.col.missed"),
                    ],
                    _tradeoff_rows(curve),
                )
                + f'<div class="prose" style="margin-top:12px">{escape(_tradeoff_sentence(curve))}</div>',
                unsafe_allow_html=True,
            )
    with log_col:
        with st.container(border=True):
            section_title(t("perf.flagged"))
            st.markdown(_log_card(get_metrics()), unsafe_allow_html=True)

    with st.container(border=True):
        section_title(t("perf.scenario"))
        st.markdown(_scenario_bars(model), unsafe_allow_html=True)

    compare_col, rules_col = st.columns([1.25, 1])
    with compare_col:
        with st.container(border=True):
            section_title(t("perf.compare"))
            st.markdown(
                '<div class="prose" style="margin-bottom:12px">'
                + escape(
                    t(
                        "perf.compare_note",
                        v1=str(v1["model_version"]),
                        v2=str(report["model_version"]),
                    )
                )
                + "</div>"
                + _table(["", "v1", "v2"], _comparison_rows(v1, report)),
                unsafe_allow_html=True,
            )
    with rules_col:
        with st.container(border=True):
            section_title(t("perf.rules"))
            st.markdown(_rules_card(report), unsafe_allow_html=True)


guard(render)
