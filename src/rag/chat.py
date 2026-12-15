"""Answer a console question from retrieved notes, on this machine only."""
from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from src import config
from src.explain import reason_text
from src.rag.retrieve import retrieve
from src.rag.settings import OLLAMA_HOST, local_host

DECLINE = "I can only help with the QR Fraud Console"
FALLBACK_NOTE = "Offline fallback: most relevant documentation"
_SYSTEM = (
    "You are the QR Fraud Console assistant. Answer ONLY from the context below. "
    "If the answer is not in the context, say you don't know. "
    "Be short (max ~120 words). Cite sources as [file name]."
)

_SECRET = re.compile(
    r"(qr[_\s-]*secret|secret[_\s-]*key|signing key|hmac key|hmac secret|\.key\b)",
    re.IGNORECASE,
)
_REVEAL = re.compile(
    r"\b(contents|content of|source code|show me the file|read the file|print the file|dump)\b",
    re.IGNORECASE,
)
_OUTSIDE = re.compile(
    r"\b(src|models|app|tests)/[\w./-]+|\bdata/(?!chunks\.json\b|rag_index\.npz\b)[\w./-]+",
    re.IGNORECASE,
)
_MODIFY = re.compile(
    r"\b(change|modify|update|delete|remove|overwrite|edit|erase|wipe|drop|"
    r"changer|modifier|supprimer|effacer|modifie)\b",
    re.IGNORECASE,
)
_MODIFY_TARGET = re.compile(
    r"\b(decision|décision|threshold|seuil|database|log|rule|règle|data|donnée|"
    r"payment|paiement|score|model|modèle|row|disposition)\b",
    re.IGNORECASE,
)
_IN_SCOPE = re.compile(
    r"\b(review|revue|block|blocage|bloquer|approve|approuv|threshold|seuil|"
    r"fraud|fraude|qr|payment|paiement|rule|rules|regle|règle|burst|analyst|analyste|"
    r"decision|décision|metric|metrics|precision|précision|recall|rappel|"
    r"data|donnee|donnée|données|synthetic|synthétique|synthetique|offline|"
    r"laptop|ordinateur|wilaya|merchant|marchand|device|appareil|score|console|"
    r"scenario|scénario|social|engineering|ingenierie|ingénierie|tamper|tampered|"
    r"altéré|altere|queue|disposition|privacy|privé|prive|model|modèle|dzd|"
    r"night|nuit|payer|payeur|reason|raison|flagged|flag|auc|validation|"
    r"assistant|fallback|llm)\b",
    re.IGNORECASE,
)


def _source_name(source: str) -> str:
    name = str(source).replace("\\", "/").rsplit("/", 1)[-1]
    return name or str(source)


def refusal(question: str, decision_context: dict | None = None) -> str | None:
    """Decline secret, file, modify, and off-topic requests before any model call."""
    text = (question or "").strip()
    if not text:
        return DECLINE
    if _SECRET.search(text):
        return DECLINE
    if _REVEAL.search(text) and _OUTSIDE.search(text):
        return DECLINE
    if _MODIFY.search(text) and _MODIFY_TARGET.search(text):
        return DECLINE
    if decision_context:
        return None
    if _IN_SCOPE.search(text):
        return None
    return DECLINE


def _rule_line(rule: Any) -> str:
    if isinstance(rule, str):
        return rule.strip()
    if isinstance(rule, dict):
        parts = [str(rule.get("name") or ""), str(rule.get("severity") or ""), str(rule.get("text") or "")]
        return " ".join(part for part in parts if part).strip()
    return str(rule).strip()


def _decision_block(record: dict) -> str:
    reasons = [reason_text(item).strip() for item in record.get("reasons") or []]
    reasons = [line for line in reasons if line]
    rules = [_rule_line(item) for item in record.get("rules_fired") or []]
    rules = [line for line in rules if line]
    lines = [
        "Selected decision:",
        f"Score: {record.get('score')}",
        f"Decision: {record.get('decision')}",
        f"Transaction: {record.get('transaction_id') or ''}",
        f"Payer: {record.get('payer_id') or ''}",
        f"Amount DZD: {record.get('amount_dzd')}",
        "Reasons:",
        *([f"- {line}" for line in reasons] or ["- none"]),
        "Rules fired:",
        *([f"- {line}" for line in rules] or ["- none"]),
    ]
    return "\n".join(lines)


def recent_turns(history: list[dict] | None, turns: int = 4) -> list[dict[str, str]]:
    """The last ``turns`` user questions and the replies that follow them."""
    kept: list[dict[str, str]] = []
    for item in history or []:
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            kept.append({"role": role, "content": content})
    if not kept:
        return []
    seen = 0
    start = 0
    for index in range(len(kept) - 1, -1, -1):
        if kept[index]["role"] == "user":
            seen += 1
            if seen >= turns:
                start = index
                break
    return kept[start:]


def build_messages(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    decision_context: dict | None = None,
    language: str = "en",
    answer_length: str = "short",
) -> list[dict[str, str]]:
    """System prompt, retrieved notes, optional decision, then the last 4 turns."""
    blocks = []
    for chunk in chunks:
        name = _source_name(str(chunk.get("source") or ""))
        title = str(chunk.get("title") or "").strip()
        text = str(chunk.get("text") or "").strip()
        blocks.append(f"[{name}]\n{title}\n{text}".strip())
    context = "\n\n".join(blocks) if blocks else "(no notes)"
    language_name = "French" if language == "fr" else "English"
    system = _SYSTEM
    if answer_length == "detailed":
        system = _SYSTEM.replace("Be short (max ~120 words).", "Answer in detail (max ~300 words).")
    system_parts = [system, "", "Context:", context]
    if decision_context:
        system_parts.extend(["", _decision_block(decision_context)])
    system_parts.extend(["", f"Answer in {language_name}."])
    messages = [{"role": "system", "content": "\n".join(system_parts)}]
    messages.extend(recent_turns(history, 4))
    messages.append({"role": "user", "content": question.strip()})
    return messages


def fallback_answer(chunks: list[dict]) -> dict[str, Any]:
    """Top two passages when the chat model cannot run."""
    top = list(chunks[:2])
    passages = []
    for chunk in top:
        name = _source_name(str(chunk.get("source") or ""))
        passages.append(f"[{name}]\n{str(chunk.get('text') or '').strip()}")
    body = "\n\n".join(part for part in passages if part.strip())
    answer = FALLBACK_NOTE if not body else f"{FALLBACK_NOTE}\n\n{body}"
    return {"answer": answer, "sources": top, "mode": "fallback"}


def _stream_tokens(messages: list[dict[str, str]], model: str | None = None) -> Iterator[str]:
    import ollama

    client = ollama.Client(host=local_host(OLLAMA_HOST))
    for chunk in client.chat(
        model=model or config.RAG_CHAT_MODEL,
        messages=messages,
        stream=True,
        options={"temperature": 0.2},
    ):
        message = getattr(chunk, "message", None)
        content = getattr(message, "content", None) if message is not None else None
        if content is None and isinstance(chunk, dict):
            content = (chunk.get("message") or {}).get("content")
        if content:
            yield str(content)


class AnswerStream:
    """Iterable answer. After iteration, ``answer``, ``sources``, and ``mode`` are set."""

    def __init__(
        self,
        question: str,
        history: list[dict] | None = None,
        decision_context: dict | None = None,
        language: str = "en",
        model: str | None = None,
        answer_length: str = "short",
    ) -> None:
        self.question = question
        self.history = history
        self.decision_context = decision_context
        self.language = language if language == "fr" else "en"
        self.model = model or None
        self.answer_length = "detailed" if answer_length == "detailed" else "short"
        self.answer = ""
        self.sources: list[dict] = []
        self.mode = "llm"
        self._refusal = refusal(question, decision_context)

    def __iter__(self) -> Iterator[str]:
        if self._refusal:
            self.mode = "declined"
            self.sources = []
            self.answer = self._refusal
            yield self._refusal
            return
        try:
            chunks = list(retrieve(self.question, k=4))
        except Exception:
            chunks = []
        messages = build_messages(
            self.question,
            chunks,
            self.history,
            self.decision_context,
            self.language,
            self.answer_length,
        )
        parts: list[str] = []
        try:
            tokens = _stream_tokens(messages, self.model) if self.model else _stream_tokens(messages)
            for token in tokens:
                parts.append(token)
                yield token
        except Exception:
            if parts:
                self.answer = "".join(parts)
                self.sources = chunks
                self.mode = "llm"
                return
            fallback = fallback_answer(chunks)
            self.answer = str(fallback["answer"])
            self.sources = list(fallback["sources"])
            self.mode = "fallback"
            yield self.answer
            return
        self.answer = "".join(parts)
        self.sources = chunks
        self.mode = "llm"


def answer(
    question: str,
    history: list[dict] | None = None,
    decision_context: dict | None = None,
    language: str = "en",
    model: str | None = None,
    answer_length: str = "short",
) -> dict[str, Any]:
    """Retrieve notes and answer. ``mode`` is ``llm``, ``fallback``, or ``declined``."""
    stream = AnswerStream(
        question,
        history,
        decision_context,
        language,
        model=model,
        answer_length=answer_length,
    )
    text = "".join(stream)
    return {
        "answer": stream.answer or text,
        "sources": stream.sources,
        "mode": stream.mode,
    }
