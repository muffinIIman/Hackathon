"""French catalog, settings file, and visible copy on the pages."""
from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path

from app.i18n import t
from app.settings_store import defaults, load_settings, save_settings

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "app" / "Home.py", *sorted((ROOT / "app" / "pages").glob("*.py"))]
UI_CALLS = {
    "button",
    "caption",
    "chat_input",
    "checkbox",
    "download_button",
    "error",
    "header",
    "info",
    "metric",
    "number_input",
    "radio",
    "selectbox",
    "spinner",
    "subheader",
    "success",
    "text",
    "text_input",
    "title",
    "toast",
    "toggle",
    "warning",
    "write",
}
PHRASE = re.compile(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}")
WORD = re.compile(r"[A-Za-z]{3,}")


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    found: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            found[child] = node
    return found


def _docstring(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    parent = parents.get(node)
    if not isinstance(parent, ast.Expr):
        return False
    owner = parents.get(parent)
    body = getattr(owner, "body", None)
    return bool(body) and body[0] is parent


def _inside_t(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    current: ast.AST | None = node
    while current is not None:
        if isinstance(current, ast.Call):
            func = current.func
            if isinstance(func, ast.Name) and func.id == "t":
                return True
        current = parents.get(current)
    return False


def _literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for item in node.values:
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                parts.append(item.value)
            else:
                parts.append(" ")
        return "".join(parts)
    return None


def _visible_english(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parents = _parents(tree)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _docstring(node, parents) or _inside_t(node, parents):
                continue
            if "<" in node.value or "class=" in node.value:
                continue
            plain = re.sub(r"\{[^{}]*\}", " ", node.value)
            if PHRASE.search(plain) and "font-" not in node.value and "color:" not in node.value:
                found.append(f"{path.name}:{node.lineno}: {plain.strip()[:120]}")
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in UI_CALLS:
            continue
        if not isinstance(func.value, ast.Name) or func.value.id != "st":
            continue
        text = _literal(node.args[0])
        if text and not _inside_t(node.args[0], parents):
            if "<" in text or "class=" in text:
                continue
            plain = text
            if WORD.search(plain) and "font-" not in text and "color:" not in text:
                found.append(f"{path.name}:{node.lineno}: ui {plain.strip()[:120]}")
    return found


def test_every_english_key_exists_in_french() -> None:
    english = json.loads((ROOT / "app/i18n/en.json").read_text(encoding="utf-8"))
    french = json.loads((ROOT / "app/i18n/fr.json").read_text(encoding="utf-8"))
    missing = sorted(set(english) - set(french))
    assert missing == []
    assert english["nav.queue"] == "Analyst queue"
    assert french["nav.queue"] == "File des analystes"


def _placeholders(text: str) -> set[str]:
    return set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", text))


def test_catalogs_share_keys_and_placeholders() -> None:
    catalogs = {
        name: json.loads((ROOT / "app/i18n" / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("en", "fr", "ar")
    }
    english = catalogs["en"]
    assert set(catalogs["fr"]) == set(english)
    assert set(catalogs["ar"]) == set(english)
    assert "settings.ar_note" not in english
    assert "coming in the next step" not in json.dumps(english)
    for key, value in english.items():
        for name in ("en", "fr", "ar"):
            other = catalogs[name][key]
            assert other != key
            assert _placeholders(other) == _placeholders(value)


def test_every_english_key_exists_in_arabic() -> None:
    english = json.loads((ROOT / "app/i18n/en.json").read_text(encoding="utf-8"))
    arabic = json.loads((ROOT / "app/i18n/ar.json").read_text(encoding="utf-8"))
    missing = sorted(set(english) - set(arabic))
    assert missing == []
    assert arabic["decision.approve"] == "موافقة"
    assert arabic["decision.review"] == "مراجعة"
    assert arabic["decision.block"] == "حظر"
    assert arabic["settings.lang.ar"] == "العربية"


def test_arabic_mode_sets_rtl() -> None:
    from app.common import font_face_css, rtl_css

    assert rtl_css("en") == ""
    assert rtl_css("fr") == ""
    arabic = rtl_css("ar")
    assert "direction: rtl" in arabic
    assert "direction: ltr" in arabic
    assert "unicode-bidi: isolate" in arabic
    face = font_face_css()
    assert "@font-face" in face
    assert "data:font/ttf;base64," in face
    assert "http://" not in face
    assert "https://" not in face
    page = (ROOT / "app/pages/9_Settings.py").read_text(encoding="utf-8")
    assert "settings.ar_note" not in page
    assert "settings.font_missing" in page
    assistant = (ROOT / "app/pages/8_Assistant.py").read_text(encoding="utf-8")
    assert "assistant.ar_note" in assistant
    fonts = ROOT / "app/assets/fonts"
    note = (fonts / "README.md").read_text(encoding="utf-8")
    assert "Open Font License" in note
    assert "http://" not in note and "https://" not in note
    for name in ("NotoNaskhArabic-Regular.ttf", "NotoNaskhArabic-Bold.ttf"):
        assert (fonts / name).is_file()


def test_reasons_render_in_three_languages() -> None:
    from src.explain import reason_text

    item = {
        "text": "Amount is 8.0× this payer's usual",
        "key": "reason.amount_ratio",
        "params": {"ratio": "8.0"},
    }
    english = reason_text(item, "en")
    french = reason_text(item, "fr")
    arabic = reason_text(item, "ar")
    assert english == "Amount is 8.0× this payer's usual"
    assert "8.0" in french and french != english
    assert "8.0" in arabic and arabic != english
    assert "المبلغ" in arabic
    older = "Amount is 2.0× this payer's usual"
    assert reason_text(older, "ar") == older
    assert reason_text({"text": older}, "fr") == older


def test_pages_have_no_hard_coded_visible_english() -> None:
    offenders = [item for path in PAGES for item in _visible_english(path)]
    assert offenders == []


def test_settings_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    saved = save_settings(
        {
            "language": "fr",
            "analyst_name": "Lina",
            "show_demo_cases": False,
            "amount_format": "space",
            "date_format": "iso",
            "qr_expiry_minutes": 20,
            "assistant_enabled": False,
            "chat_model": "qwen2.5:3b",
            "answer_length": "detailed",
        },
        path,
    )
    assert load_settings(path) == saved
    assert saved["language"] == "fr"
    assert saved["qr_expiry_minutes"] == 20


def test_invalid_settings_file_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_settings(path) == defaults()
    path.write_text(
        json.dumps({"language": "zz", "qr_expiry_minutes": "soon", "amount_format": "dots"}),
        encoding="utf-8",
    )
    loaded = load_settings(path)
    assert loaded["language"] == "en"
    assert loaded["qr_expiry_minutes"] == 15
    assert loaded["amount_format"] == "comma"


def test_missing_key_falls_back_to_english_once(caplog) -> None:
    from app import i18n

    i18n._MISSING.clear()
    with caplog.at_level(logging.WARNING, logger="app.i18n"):
        assert t("nav.queue") == "Analyst queue"
        assert t("missing.key.for.test") == "missing.key.for.test"
        assert t("missing.key.for.test") == "missing.key.for.test"
    warnings = [record for record in caplog.records if record.name == "app.i18n"]
    assert len(warnings) == 1
