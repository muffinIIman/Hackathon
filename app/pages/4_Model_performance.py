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

from app.common import SCENARIO_LABELS, evaluation, icon_path, test_curve

st.set_page_config(
    page_title="Model performance",
    page_icon=icon_path("nav_performance"),
    layout="wide",
)

from app.common import section_title, shell
from src import config
from src.db import get_metrics

_BANNER = (
    "Measured once on test days 76–90 (never used for training or tuning). Synthetic data."
)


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
        "<table class='pct'><thead><tr>"
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def _kpis(report: dict) -> str:
    model = report["model_alone"]
    decisions = model["decisions"]
    fraud_total = int(report["test_period"]["fraud_count"])
    missed = int(decisions["approve"]["fraud"])
    cards = [
        ("PR-AUC", f"{float(model['pr_auc']):.4f}", "#E2E8F0", "Test days 76–90"),
        ("Block precision", _pct(model["block_precision"]), "#34D399", "Blocked payments that are fraud"),
        (
            "Review+block precision",
            _pct(model["review_block_precision"]),
            "#5EEAD4",
            "Flagged payments that are fraud",
        ),
        (
            "Review+block recall",
            _pct(model["review_block_recall"]),
            "#5EEAD4",
            f"of {fraud_total:,} test frauds",
        ),
        (
            "Legit wrongly flagged",
            f"{int(model['legit_wrongly_flagged']):,}",
            "#FBBF24",
            f"{_pct(model['legit_wrongly_flagged_rate'], 3)} of legitimate payments",
        ),
        (
            "Fraud missed",
            f"{missed:,}",
            "#F87171",
            f"{_pct(missed / fraud_total)} of test fraud approved",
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
            name="Precision–recall",
            line={"color": "#14B8A6", "width": 2.5},
            hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>",
        )
    )
    for point, color, symbol in (
        (review, "#FBBF24", "circle"),
        (block, "#F87171", "diamond"),
    ):
        if point["precision"] is None:
            continue
        label = "Review" if point is review else "Block"
        figure.add_trace(
            go.Scatter(
                x=[float(point["recall"])],
                y=[float(point["precision"])],
                mode="markers",
                name=f"{label} {float(point['threshold']):.3f}",
                marker={
                    "color": color,
                    "size": 16 if zoom else 14,
                    "symbol": symbol,
                    "line": {"color": "#0B1220", "width": 1},
                },
                hovertemplate=(
                    f"{label} threshold {float(point['threshold']):.4f}"
                    "<br>Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>"
                ),
            )
        )
    if zoom:
        for point, color, name, ax, ay in (
            (review, "#FBBF24", "Review", 36, 54),
            (block, "#F87171", "Block", -48, -58),
        ):
            if point["precision"] is None:
                continue
            figure.add_annotation(
                x=float(point["recall"]),
                y=float(point["precision"]),
                text=(
                    f"{name}<br>{100 * float(point['precision']):.1f}% precision"
                    f"<br>{100 * float(point['recall']):.1f}% recall"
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
    figure.update_xaxes(title_text="Recall", **axis)
    figure.update_yaxes(title_text="Precision", **axis)
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def _decision_rows(model: dict) -> list[list[str]]:
    rows = []
    for name in ("approve", "review", "block"):
        row = model["decisions"][name]
        rows.append(
            [
                name.capitalize(),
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
        return "Each row is the highest score cutoff that still reaches that recall on the test days."
    low, high = reached[0], reached[-1]
    return (
        f"At {100 * float(low['target_recall']):.0f}% recall the test set misses "
        f"{int(low['missed_fraud']):,} frauds and flags {int(low['false_alarms']):,} "
        f"legitimate payments; at {100 * float(high['target_recall']):.0f}% recall it misses "
        f"{int(high['missed_fraud']):,} frauds and flags {int(high['false_alarms']):,} "
        f"legitimate payments, so catching more fraud also raises false alarms."
    )


def _scenario_bars(model: dict) -> str:
    rows = model["per_scenario_recall"]
    weakest = min(rows, key=lambda row: float(row["recall"]))["scenario"]
    lines = []
    for row in rows:
        name = SCENARIO_LABELS.get(row["scenario"], row["scenario"])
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
            "Test payments",
            f"{int(v1['test_period']['rows']):,}",
            f"{int(v2['test_period']['rows']):,}",
        ],
        [
            "Test frauds",
            f"{int(v1['test_period']['fraud_count']):,}",
            f"{int(v2['test_period']['fraud_count']):,}",
        ],
        ["PR-AUC", f"{float(left['pr_auc']):.4f}", f"{float(right['pr_auc']):.4f}"],
        ["Block precision", _pct(left["block_precision"]), _pct(right["block_precision"])],
        [
            "Review+block precision",
            _pct(left["review_block_precision"]),
            _pct(right["review_block_precision"]),
        ],
        [
            "Review+block recall",
            _pct(left["review_block_recall"]),
            _pct(right["review_block_recall"]),
        ],
        ["Legit wrongly flagged", legit(left), legit(right)],
        ["Fraud missed", missed(left), missed(right)],
    ]


def _log_card(metrics: dict) -> str:
    simulated = int(metrics["confirmed_fraud_disposition_simulated"])
    facts = [
        ("Flagged (review + block)", f"{int(metrics['flagged_review_or_block']):,}", "#E2E8F0"),
        ("Confirmed by known label", f"{int(metrics['flagged_confirmed_by_known_label']):,}", "#5EEAD4"),
        ("Confirmed by analyst (human)", f"{int(metrics['confirmed_fraud_disposition_human']):,}", "#34D399"),
        ("Confirmed, simulated", f"{simulated:,}", "#FBBF24"),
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
        '<div class="prose">These four counts stay separate. Flagged payments are candidates. '
        "Confirmed fraud comes from a known test label, a human analyst, or a simulated disposition. "
        f"The log holds {int(metrics['n_decisions']):,} scored payments. "
        "A simulated disposition is labelled simulated.</div>"
    )


def _rules_card(report: dict) -> str:
    rules = report["rules_review_where_model_approved"]
    fraud = int(rules["fraud"])
    legit = int(rules["legit"])
    facts = (
        '<div class="profile-grid">'
        '<div class="fact"><span>Frauds caught only by rules</span>'
        f"<strong>{fraud:,}</strong></div>"
        '<div class="fact"><span>Legitimate payments added only by rules</span>'
        f'<strong style="color:#FBBF24">{legit:,}</strong></div>'
        "</div>"
    )
    per_rule = [
        [row["rule"], f"{int(row['payments']):,}", f"{int(row['fraud']):,}", f"{int(row['legit']):,}"]
        for row in rules["per_rule"]
    ]
    return (
        facts
        + '<div class="prose" style="margin-bottom:12px">The model had approved these payments. '
        f"Review rules then sent {int(rules['unique_payments']):,} of them to review: "
        f"{fraud:,} fraud and {legit:,} legitimate. A payment can fire more than one rule. "
        "The two totals count each payment once.</div>"
        + _table(["Rule", "Payments", "Fraud", "Legit"], per_rule)
    )


def render() -> None:
    report = evaluation()
    rows = int(report["test_period"]["rows"])
    shell(
        "performance",
        "Model performance",
        f"Test period · days 76–90 · {rows:,} payments scored",
    )
    st.markdown(f'<div class="notice">{escape(_BANNER)}</div>', unsafe_allow_html=True)
    curve_path = config.MODELS_DIR / "test_curve_v2.json"
    if not curve_path.is_file():
        st.error("models/test_curve_v2.json is not on disk yet.")
        return
    curve = test_curve()
    v1 = json.loads((config.MODELS_DIR / "test_metrics_v1.json").read_text(encoding="utf-8"))
    model = report["model_alone"]

    st.markdown(_kpis(report), unsafe_allow_html=True)
    st.caption("Model alone on the held-out test days. Rules are counted in their own card.")

    chart_col, table_col = st.columns([1.45, 1])
    with chart_col:
        with st.container(border=True):
            section_title("Precision–recall curve")
            _pr_chart(curve)
            st.markdown(
                '<div class="card-title" style="margin-top:8px">Zoomed view</div>'
                '<div class="prose" style="margin-bottom:8px">'
                "Recall and precision from 0.80 to 1.00, so the review and block points separate."
                "</div>",
                unsafe_allow_html=True,
            )
            _pr_chart(curve, zoom=True)
            review = curve["operating_points"]["review"]
            block = curve["operating_points"]["block"]
            st.markdown(
                '<div class="prose">'
                f"Review threshold {float(review['threshold']):.3f}, "
                f"precision {_pct(review['precision'])}, recall {_pct(review['recall'])}. "
                f"Block threshold {float(block['threshold']):.3f}, "
                f"precision {_pct(block['precision'])}, recall {_pct(block['recall'])}."
                "</div>",
                unsafe_allow_html=True,
            )
    with table_col:
        with st.container(border=True):
            section_title("Decisions")
            st.markdown(
                '<div class="prose" style="margin-bottom:12px">Model alone, before rules.</div>'
                + _table(["Decision", "Fraud", "Legit", "Payments"], _decision_rows(model)),
                unsafe_allow_html=True,
            )

    trade_col, log_col = st.columns(2)
    with trade_col:
        with st.container(border=True):
            section_title("Missed fraud and false alarms")
            st.markdown(
                '<div class="prose" style="margin-bottom:12px">'
                "Each row is the highest score cutoff that still reaches that recall."
                "</div>"
                + _table(
                    ["Recall", "Flagged", "False alarms", "Missed fraud"],
                    _tradeoff_rows(curve),
                )
                + f'<div class="prose" style="margin-top:12px">{escape(_tradeoff_sentence(curve))}</div>',
                unsafe_allow_html=True,
            )
    with log_col:
        with st.container(border=True):
            section_title("Flagged vs confirmed")
            st.markdown(_log_card(get_metrics()), unsafe_allow_html=True)

    with st.container(border=True):
        section_title("Fraud caught by scenario")
        st.markdown(_scenario_bars(model), unsafe_allow_html=True)

    compare_col, rules_col = st.columns([1.25, 1])
    with compare_col:
        with st.container(border=True):
            section_title("v1 and v2")
            st.markdown(
                '<div class="prose" style="margin-bottom:12px">'
                f"Model alone. {escape(v1['model_version'])} and {escape(report['model_version'])}. "
                "The two test periods are different sizes. Synthetic data."
                "</div>"
                + _table(["", "v1", "v2"], _comparison_rows(v1, report)),
                unsafe_allow_html=True,
            )
    with rules_col:
        with st.container(border=True):
            section_title("Rules contribution")
            st.markdown(_rules_card(report), unsafe_allow_html=True)


render()
