"""Paths and the only embedder host this package may call."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = ROOT / "knowledge"
CHUNKS_PATH = ROOT / "data" / "chunks.json"
INDEX_PATH = ROOT / "data" / "rag_index.npz"

# Loopback only. Passing this host stops the client from reading OLLAMA_HOST.
OLLAMA_HOST = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"

_HOST_RE = re.compile(r"https?://([^/:]+)")
_ALLOWED_HOSTS = {"localhost", "127.0.0.1"}


def local_host(host: str = OLLAMA_HOST) -> str:
    """Return ``host`` when it is localhost or 127.0.0.1."""
    match = _HOST_RE.match(host.strip())
    name = match.group(1).lower() if match else ""
    if name not in _ALLOWED_HOSTS:
        raise RuntimeError("Ollama host must be localhost or 127.0.0.1.")
    return host
