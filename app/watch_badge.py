"""Watch and freeze badges for the queue and the decision log."""
from __future__ import annotations

from html import escape

from app.i18n import t


def status_for(marks: dict[tuple[str, str], str], ids: list[tuple[str, object]]) -> str | None:
    """``freeze_demo`` wins over ``watch``."""
    found: list[str] = []
    for kind, value in ids:
        text = str(value or "").strip()
        if text == "":
            continue
        action = marks.get((kind, text))
        if action:
            found.append(action)
    if "freeze_demo" in found:
        return "freeze_demo"
    if "watch" in found:
        return "watch"
    return None


def badge_label(marks: dict[tuple[str, str], str], ids: list[tuple[str, object]]) -> str:
    status = status_for(marks, ids)
    if status == "freeze_demo":
        return t("watch.badge.frozen")
    if status == "watch":
        return t("watch.badge.watched")
    return ""


def badge_html(marks: dict[tuple[str, str], str], ids: list[tuple[str, object]]) -> str:
    label = badge_label(marks, ids)
    if label == "":
        return ""
    tone = "block" if status_for(marks, ids) == "freeze_demo" else "review"
    return f'<span class="origin-tag {tone}">{escape(label)}</span>'
