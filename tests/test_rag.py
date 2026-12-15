"""Knowledge retrieval: the expected note is in the top three, with or without Ollama."""
from __future__ import annotations

import pytest

from src.rag.retrieve import retrieve
from src.rag.settings import local_host

# The English question is a heading in the expected file.
QUESTIONS = (
    ("What does review mean?", "knowledge/decisions.md"),
    ("Why is social engineering hard to catch?", "knowledge/fraud_scenarios.md"),
    ("How is a tampered QR detected?", "knowledge/qr_payments.md"),
    ("What is the block threshold?", "knowledge/decisions.md"),
    ("What does the BURST rule require?", "knowledge/rules.md"),
    ("What is the test PR-AUC for v2?", "knowledge/metrics.md"),
    ("Is the payment history real customer data?", "knowledge/data.md"),
    ("What buttons are on the analyst queue?", "knowledge/app_guide.md"),
    ("What is the difference between a simulated disposition and a human one?", "knowledge/analyst_faq.md"),
    ("Does payment data leave this laptop?", "knowledge/privacy_offline.md"),
)


def _top_sources(question: str) -> list[str]:
    return [row["source"] for row in retrieve(question, k=4)[:3]]


def _misses() -> list[str]:
    misses = []
    for question, source in QUESTIONS:
        found = _top_sources(question)
        if source not in found:
            misses.append(f"{question} -> {found}")
    return misses


def test_sample_questions_find_the_expected_file() -> None:
    assert len(QUESTIONS) == 10
    assert _misses() == []


def test_keyword_fallback_when_ollama_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    def stopped(question: str) -> None:
        raise ConnectionError("ollama stopped")

    monkeypatch.setattr("src.rag.retrieve.embed_query", stopped)
    assert _misses() == []
    rows = retrieve("What is the block threshold?", k=4)
    assert rows
    assert all("source" in row and "score" in row for row in rows)


def test_embedder_host_is_only_this_machine() -> None:
    assert local_host("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert local_host("http://localhost:11434") == "http://localhost:11434"
    with pytest.raises(RuntimeError):
        local_host("http://example.com:11434")
    with pytest.raises(RuntimeError):
        local_host("http://127.0.0.1.evil:11434")
