"""The app and the library stay on this laptop or its local network.

A URL is allowed when its host is localhost, loopback, or a private
network address. Every public host is a failure, including lookalike names.
"""
from __future__ import annotations

import ast
import ipaddress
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


_LAN = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def _local_host(host: str) -> bool:
    """Loopback and RFC1918 addresses. Public names and lookalikes are not."""
    if host in ALLOWED_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if addr.version != 4:
        return False
    return addr.is_loopback or any(addr in net for net in _LAN)


def _disallowed_urls(text: str) -> list[str]:
    """Public hosts, including lookalike names. Private LAN addresses stay."""
    rejected = []
    for url in _found_urls(text):
        host = (urlparse(url).hostname or "").lower()
        if not _local_host(host):
            rejected.append(url)
    return rejected


def test_only_local_network_urls_are_allowed() -> None:
    local = " ".join(
        [
            "http://127.0.0.1:11434/api",
            "http://localhost:11434/api",
            "http://10.0.0.8:8501",
            "http://192.168.1.20:8501",
            "http://172.16.5.4:8501",
        ]
    )
    assert _disallowed_urls(local) == []
    remote = " ".join(
        [
            "http://example.com/path",
            "https://8.8.8.8/secret",
            "http://127.0.0.1.evil/steal",
            "http://localhost.evil.com/steal",
            "http://0.0.0.0:11434",
            "http://203.0.113.5/path",
        ]
    )
    assert _disallowed_urls(remote) == [
        "http://example.com/path",
        "https://8.8.8.8/secret",
        "http://127.0.0.1.evil/steal",
        "http://localhost.evil.com/steal",
        "http://0.0.0.0:11434",
        "http://203.0.113.5/path",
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
