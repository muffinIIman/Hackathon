"""What the synthetic payment history is, and what it is not."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page

configure_page("nav.about")

from html import escape

from app.common import SCENARIO_LABELS, evaluation, guard, scenario_name, shell
from app.i18n import known, t
from src import config

_COMPARISON = config.PROJECT_ROOT / "models" / "comparison_v1_v2.md"


def _markdown_tables(text: str) -> list[tuple[str, list[list[str]]]]:
    tables: list[tuple[str, list[list[str]]]] = []
    caption: list[str] = []
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if cells and all(set(cell) <= set("-: ") and cell for cell in cells):
                continue
            rows.append(cells)
            continue
        if rows:
            tables.append((" ".join(caption).strip(), rows))
            rows = []
            caption = []
        elif stripped and not stripped.startswith("#"):
            caption.append(stripped)
    if rows:
        tables.append((" ".join(caption).strip(), rows))
    return tables


def _html_table(rows: list[list[str]]) -> str:
    from html import escape as html_escape

    head, body = rows[0], rows[1:]
    parts = ["<div class='table-scroll'><table class='pct'><thead><tr>"]
    for index, cell in enumerate(head):
        kind = "num" if index else ""
        parts.append(f"<th class='{kind}'>{html_escape(_cell(cell))}</th>")
    parts.append("</tr></thead><tbody>")
    for row in body:
        parts.append("<tr>")
        for index, cell in enumerate(row):
            kind = "num" if index else ""
            parts.append(f"<td class='{kind}'>{html_escape(_cell(cell))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _cell(value: str) -> str:
    cleaned = value.replace("`", "")
    if cleaned in SCENARIO_LABELS:
        return scenario_name(cleaned)
    return known(cleaned).replace("`", "")


def render() -> None:
    report = evaluation()
    data = report["dataset"]
    shell("about", t("nav.about"), t("about.subtitle"))
    rate = 100.0 * int(data["fraud_count"]) / int(data["rows"])
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown(
                f'<div class="card-title">{escape(t("about.what"))}</div>'
                '<div class="prose">'
                + t(
                    "about.what_body",
                    seed=config.SEED,
                    rows=f"{int(data['rows']):,}",
                    payers=f"{int(data['payers']):,}",
                    merchants=f"{int(data['merchants']):,}",
                    rate=f"{rate:.2f}",
                )
                + "</div>",
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True):
            st.markdown(
                f'<div class="card-title">{escape(t("about.split"))}</div>'
                '<div class="prose">'
                + t(
                    "about.split_body",
                    train=f"{config.TRAIN_DAYS[0]}–{config.TRAIN_DAYS[1]}",
                    val=f"{config.VAL_DAYS[0]}–{config.VAL_DAYS[1]}",
                    test=f"{config.TEST_DAYS[0]}–{config.TEST_DAYS[1]}",
                    rows=f"{int(report['test_period']['rows']):,}",
                )
                + "</div>",
                unsafe_allow_html=True,
            )

    try:
        comparison = _COMPARISON.read_text(encoding="utf-8")
    except FileNotFoundError:
        st.info(t("about.missing"))
        return
    tables = _markdown_tables(comparison)
    titles = (t("about.v1"), t("about.scenario"))
    notes = (t("about.note.v1"), t("about.note.scenario"))
    for (_, rows), title, note in zip(tables, titles, notes):
        with st.container(border=True):
            st.markdown(
                f'<div class="card-title">{escape(title)}</div>'
                f'<div class="prose" style="margin-bottom:12px">{escape(known(note))}</div>'
                + _html_table(rows),
                unsafe_allow_html=True,
            )


guard(render)
