"""Split the knowledge notes and embed them with the local Ollama model.

Rebuild the on-disk index with:

    python -m src.rag.index
"""
from __future__ import annotations

import json
import re

import numpy as np

from src.rag.settings import (
    CHUNKS_PATH,
    EMBED_MODEL,
    INDEX_PATH,
    KNOWLEDGE_DIR,
    OLLAMA_HOST,
    local_host,
)

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_WORD_MAX = 500


def _word_count(text: str) -> int:
    return len(text.split())


def _sections(text: str, fallback_title: str) -> list[tuple[str, str]]:
    matches = list(_HEADING.finditer(text))
    if not matches:
        body = text.strip()
        return [(fallback_title, body)] if body else []
    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((fallback_title, preamble))
    for index, match in enumerate(matches):
        title = match.group(2).strip()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if not body:
            continue
        sections.append((title, f"{title}\n\n{body}"))
    return sections


def _split_long(paragraph: str) -> list[str]:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph) if part.strip()]
    if len(sentences) <= 1:
        words = paragraph.split()
        return [" ".join(words[start : start + _WORD_MAX]) for start in range(0, len(words), _WORD_MAX)]
    pieces: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        n = _word_count(sentence)
        if current and count + n > _WORD_MAX:
            pieces.append(" ".join(current))
            current, count = [sentence], n
        else:
            current.append(sentence)
            count += n
    if current:
        pieces.append(" ".join(current))
    return pieces


def _pack(body: str) -> list[str]:
    """Keep a short note whole. Longer notes break on paragraphs near 500 words."""
    if _word_count(body) <= _WORD_MAX:
        return [body]
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    pieces: list[str] = []
    current: list[str] = []
    count = 0
    for paragraph in paragraphs:
        n = _word_count(paragraph)
        if n > _WORD_MAX:
            if current:
                pieces.append("\n\n".join(current))
                current, count = [], 0
            pieces.extend(_split_long(paragraph))
            continue
        if current and count + n > _WORD_MAX:
            pieces.append("\n\n".join(current))
            current, count = [paragraph], n
        else:
            current.append(paragraph)
            count += n
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def build_chunks() -> list[dict[str, str]]:
    """One record per chunk: title, source file, and text."""
    chunks: list[dict[str, str]] = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        source = f"knowledge/{path.name}"
        fallback = path.stem.replace("_", " ")
        text = path.read_text(encoding="utf-8")
        for title, body in _sections(text, fallback):
            for piece in _pack(body):
                chunks.append({"title": title, "source": source, "text": piece})
    if not chunks:
        raise FileNotFoundError(f"No Markdown notes in {KNOWLEDGE_DIR}.")
    return chunks


def _embed(texts: list[str]) -> np.ndarray:
    import ollama

    client = ollama.Client(host=local_host(OLLAMA_HOST))
    vectors: list[np.ndarray] = []
    batch = 16
    for start in range(0, len(texts), batch):
        group = texts[start : start + batch]
        response = client.embed(
            model=EMBED_MODEL,
            input=[f"search_document: {text}" for text in group],
        )
        vectors.extend(np.asarray(row, dtype=np.float32) for row in response.embeddings)
    matrix = np.vstack(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def write_index(chunks: list[dict[str, str]] | None = None) -> tuple[int, int]:
    """Embed every chunk and write ``data/chunks.json`` plus ``data/rag_index.npz``."""
    records = chunks if chunks is not None else build_chunks()
    matrix = _embed([record["text"] for record in records])
    if matrix.shape[0] != len(records):
        raise RuntimeError("Embedding rows do not match the chunk list.")
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez(INDEX_PATH, embeddings=matrix)
    return len(records), int(matrix.shape[1])


def main() -> None:
    count, width = write_index()
    print(f"Indexed {count} chunks ({width} dimensions) from {KNOWLEDGE_DIR.name}/")
    print(f"Wrote {CHUNKS_PATH}")
    print(f"Wrote {INDEX_PATH}")


if __name__ == "__main__":
    main()
