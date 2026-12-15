"""Retrieve knowledge chunks. Cosine similarity when Ollama answers, keywords otherwise."""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from src.rag.settings import CHUNKS_PATH, EMBED_MODEL, INDEX_PATH, OLLAMA_HOST, local_host

_TOKEN = re.compile(r"[a-z0-9]+")
_K1 = 1.5
_B = 0.75


def load_chunks() -> list[dict[str, str]]:
    if not CHUNKS_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {CHUNKS_PATH.name}. Rebuild with: python -m src.rag.index"
        )
    loaded = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if not isinstance(loaded, list) or not loaded:
        raise ValueError(f"{CHUNKS_PATH.name} has no chunks.")
    return loaded


def embed_query(question: str) -> np.ndarray:
    """Embed one question with the local nomic model. Raises if Ollama is down."""
    import ollama

    client = ollama.Client(host=local_host(OLLAMA_HOST))
    response = client.embed(model=EMBED_MODEL, input=f"search_query: {question}")
    vector = np.asarray(response.embeddings[0], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def keyword_scores(question: str, chunks: list[dict[str, str]]) -> np.ndarray:
    """BM25 over the same chunks. Pure Python, no network."""
    documents = [_tokens(f"{chunk['title']}\n{chunk['text']}") for chunk in chunks]
    query = _tokens(question)
    count = len(documents)
    scores = np.zeros(count, dtype=np.float64)
    if count == 0 or not query:
        return scores
    average = sum(len(document) for document in documents) / count
    if average == 0:
        return scores
    document_frequency: dict[str, int] = {}
    for document in documents:
        for term in set(document):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    for term in query:
        frequency = document_frequency.get(term)
        if not frequency:
            continue
        idf = math.log(1.0 + (count - frequency + 0.5) / (frequency + 0.5))
        for index, document in enumerate(documents):
            term_frequency = document.count(term)
            if term_frequency == 0:
                continue
            length_norm = 1.0 - _B + _B * (len(document) / average)
            denominator = term_frequency + _K1 * length_norm
            scores[index] += idf * (term_frequency * (_K1 + 1.0)) / denominator
    return scores


def _load_embeddings() -> np.ndarray:
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(INDEX_PATH.name)
    with np.load(INDEX_PATH) as stored:
        return np.asarray(stored["embeddings"], dtype=np.float32)


def _top(chunks: list[dict[str, str]], scores: np.ndarray, k: int) -> list[dict[str, Any]]:
    limit = max(0, min(int(k), len(chunks)))
    order = sorted(range(len(chunks)), key=lambda index: (-float(scores[index]), index))[:limit]
    return [
        {
            "title": chunks[index]["title"],
            "source": chunks[index]["source"],
            "text": chunks[index]["text"],
            "score": float(scores[index]),
        }
        for index in order
    ]


def retrieve(question: str, k: int = 4) -> list[dict[str, Any]]:
    """Top chunks for ``question``, each with title, source, text, and score.

    Cosine similarity is used when the local embedder answers. Any failure
    there, including a stopped Ollama process, uses BM25 on the saved chunks.
    """
    chunks = load_chunks()
    try:
        query = embed_query(question)
        embeddings = _load_embeddings()
        if embeddings.shape[0] != len(chunks) or embeddings.shape[1] != query.shape[0]:
            raise RuntimeError("Saved embeddings do not match the chunks.")
        scores = embeddings @ query
    except Exception:
        scores = keyword_scores(question, chunks)
    return _top(chunks, scores, k)
