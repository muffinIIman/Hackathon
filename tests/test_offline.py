"""The app and the library stay on this machine.

A URL is allowed only when its host is localhost or 127.0.0.1.
Every other host is a failure, including lookalike names.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (ROOT / "app", ROOT / "src")
URL_ROOTS = (*SCAN_ROOTS, ROOT / "knowledge")
FORBIDDEN_IMPORTS = {"requests", "urllib", "httpx", "openai", "anthropic"}
ALLOWED_HOSTS = {"localhost", "127.0.0.1"}
URL_RE = re.compile(r"https?://[^\s\"'`<>\\)\]]+")
ICON_CALL_RE = re.compile(r'icon_path\(\s*["\']([A-Za-z0-9_]+)["\']\s*\)')
SVG_RE = re.compile(r'["\']([A-Za-z0-9_]+\.svg)["\']')


def _python_files() -> list[Path]:
    found = []
    for root in SCAN_ROOTS:
        found.extend(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)
    return found


def _imported_roots(source: str) -> set[str]:
    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _found_urls(text: str) -> list[str]:
    return [match.rstrip(".,;:") for match in URL_RE.findall(text)]


def _disallowed_urls(text: str) -> list[str]:
    """Hosts other than localhost and 127.0.0.1, including lookalikes."""
    rejected = []
    for url in _found_urls(text):
        host = (urlparse(url).hostname or "").lower()
        if host not in ALLOWED_HOSTS:
            rejected.append(url)
    return rejected


def test_only_localhost_and_loopback_urls_are_allowed() -> None:
    local = "see http://127.0.0.1:11434/api and http://localhost:11434/api"
    assert _disallowed_urls(local) == []
    remote = " ".join(
        [
            "http://example.com/path",
            "https://10.0.0.8/secret",
            "http://127.0.0.1.evil/steal",
            "http://localhost.evil.com/steal",
            "http://0.0.0.0:11434",
        ]
    )
    assert _disallowed_urls(remote) == [
        "http://example.com/path",
        "https://10.0.0.8/secret",
        "http://127.0.0.1.evil/steal",
        "http://localhost.evil.com/steal",
        "http://0.0.0.0:11434",
    ]


def test_no_remote_urls_or_network_clients() -> None:
    offenders = []
    python_paths = {path.resolve() for path in _python_files()}
    for path in _python_files():
        source = path.read_text(encoding="utf-8")
        for url in _disallowed_urls(source):
            offenders.append(f"{path.relative_to(ROOT)} contains a non-local URL {url}")
        used = _imported_roots(source) & FORBIDDEN_IMPORTS
        if used:
            offenders.append(f"{path.relative_to(ROOT)} imports {sorted(used)}")
    for root in URL_ROOTS:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.resolve() in python_paths or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for url in _disallowed_urls(text):
                offenders.append(f"{path.relative_to(ROOT)} contains a non-local URL {url}")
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
