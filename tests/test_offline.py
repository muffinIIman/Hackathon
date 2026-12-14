"""The app and the library stay free of network calls and remote assets."""
from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (ROOT / "app", ROOT / "src")
FORBIDDEN_IMPORTS = {"requests", "urllib", "httpx", "openai", "anthropic"}
URL_RE = re.compile(r"https?://")
ICON_CALL_RE = re.compile(r'icon_path\(\s*["\']([A-Za-z0-9_]+)["\']\s*\)')
SVG_RE = re.compile(r'["\']([A-Za-z0-9_]+\.svg)["\']')


def _python_files() -> list[Path]:
    found = []
    for root in SCAN_ROOTS:
        found.extend(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)
    return found


def _docstring_lines(source: str) -> set[int]:
    lines: set[int] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return lines
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            end = first.end_lineno or first.lineno
            lines.update(range(first.lineno, end + 1))
    return lines


def _code_without_comments_or_docstrings(source: str) -> str:
    doc_lines = _docstring_lines(source)
    pieces = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                continue
            if tok.type == tokenize.STRING and tok.start[0] in doc_lines:
                continue
            if tok.type in {
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            }:
                continue
            pieces.append(tok.string)
    except tokenize.TokenizeError:
        return source
    return "\n".join(pieces)


def _imported_roots(source: str) -> set[str]:
    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _strip_non_python_comments(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    kept = []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        kept.append(line.split("#", 1)[0])
    return "\n".join(kept)


def test_no_remote_urls_or_network_clients() -> None:
    offenders = []
    for path in _python_files():
        source = path.read_text(encoding="utf-8")
        code = _code_without_comments_or_docstrings(source)
        if URL_RE.search(code):
            offenders.append(f"{path.relative_to(ROOT)} contains a URL")
        used = _imported_roots(source) & FORBIDDEN_IMPORTS
        if used:
            offenders.append(f"{path.relative_to(ROOT)} imports {sorted(used)}")
    for root in SCAN_ROOTS:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix == ".py" or "__pycache__" in path.parts:
                continue
            text = _strip_non_python_comments(path.read_text(encoding="utf-8", errors="ignore"))
            if URL_RE.search(text):
                offenders.append(f"{path.relative_to(ROOT)} contains a URL")
    assert offenders == []


def test_every_icon_the_app_uses_is_on_disk() -> None:
    app = ROOT / "app"
    used: set[str] = set()
    for path in app.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        used.update(ICON_CALL_RE.findall(source))
        used.update(name[:-4] for name in SVG_RE.findall(source))
    assert used, "The app does not reference any local icon."
    missing = sorted(name for name in used if not (app / "assets" / f"{name}.svg").is_file())
    assert missing == []
