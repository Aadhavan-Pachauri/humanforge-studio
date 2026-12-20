"""Dedicated small neural models for Grammar / Summarizer / Writer.

Same return shapes as the local suite engines, so the API layer can swap
engines transparently. Each model is downloaded on demand from the registry
and loaded with the shared offloading/memory budget.
"""

from __future__ import annotations

import threading

from app.core.chunking import split_sentences
from app.engines import suite
from app.engines.neural_common import generate_seq2seq, load_seq2seq


class _Seq2SeqTool:
    key = ""

    def __init__(self) -> None:
        self._handle = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._handle is None:
                self._handle = load_seq2seq(self.key, gpu_index=1)
            return self._handle


class NeuralGrammar(_Seq2SeqTool):
    key = "grammar"
    name = "Flan-T5 grammar"

    def check(self, text: str) -> dict:
        handle = self._load()
        corrected = generate_seq2seq(
            handle,
            "Correct the grammar, spelling and punctuation of the following text. "
            "Return only the corrected text:\n" + text,
            max_new_tokens=min(1024, max(128, len(text.split()) * 3)),
        )
        corrected = suite.cleanup_spacing(corrected) or text
        local = suite.grammar_check(text)
        return {
            "score": local["score"],
            "issues": local["issues"],
            "corrected": corrected,
            "summary": local["summary"],
            "stats": local["stats"],
            "engine": self.name,
        }


class NeuralSummarizer(_Seq2SeqTool):
    key = "summarizer"
    name = "BART summarizer"

    def summarize(self, text: str, level: str = "medium") -> dict:
        handle = self._load()
        bounds = split_sentences(text)
        sentences = [text[s:e].strip() for s, e in bounds if text[s:e].strip()]
        chunks: list[str] = []
        current: list[str] = []
        words = 0
        for sent in sentences:
            n = len(sent.split())
            if words + n > 800 and current:
                chunks.append(" ".join(current))
                current, words = [], 0
            current.append(sent)
            words += n
        if current:
            chunks.append(" ".join(current))
        parts: list[str] = []
        for chunk in chunks:
            summary = generate_seq2seq(handle, chunk, max_new_tokens=220, min_new_tokens=20)
            cleaned = suite.cleanup_spacing(summary)
            if cleaned:
                parts.append(cleaned)
        combined = " ".join(parts)
        local = suite.summarize_text(text, level)
        return {
            "summary": combined or local["summary"],
            "bullets": [s.strip() for s in split_sentences(combined)] and [
                combined[s:e].strip() for s, e in split_sentences(combined) if combined[s:e].strip()
            ] or local["bullets"],
            "sentences": local["sentences"],
            "keywords": local["keywords"],
            "stats": {**local["stats"], "model_chunks": len(chunks)},
            "engine": self.name,
        }


class NeuralWriter(_Seq2SeqTool):
    key = "writer"
    name = "Flan-T5 writer"

    def write(self, topic: str, tone: str = "natural", length: str = "medium", seed: int = 7) -> dict:
        handle = self._load()
        prompt = (
            f"Write a {tone} essay about {topic}. Use clear paragraphs with an introduction, "
            "main analysis, and conclusion. Return only the essay text."
        )
        text = generate_seq2seq(handle, prompt, max_new_tokens=900 if length != "short" else 450)
        text = suite.cleanup_spacing(text)
        if len(text.split()) < 25:
            local = suite.write_article(topic, tone, length, seed)
            return {**local, "engine": "local-fallback"}
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()] or [text]
        headings = ["Introduction", "Body", "Conclusion"]
        sections = [
            {"heading": headings[min(i, len(headings) - 1)], "text": p}
            for i, p in enumerate(paragraphs)
        ]
        keys = suite._topic_keywords(topic)  # noqa: SLF001
        return {
            "title": topic.strip().capitalize()[:90],
            "text": text,
            "sections": sections,
            "keywords": keys,
            "words": len(text.split()),
            "engine": self.name,
        }


_TONE_REWRITE = (
    "Rewrite the following text to be clearer, more grammatical and more fluent, "
    "keeping the original meaning. Return only the rewritten text:\n"
)


class NeuralRewriter(_Seq2SeqTool):
    """Grammarly-style 'make it better' rewrite using the small writer model."""

    key = "writer"
    name = "Flan-T5 rewrite"

    def rewrite(self, text: str) -> str:
        handle = self._load()
        out = generate_seq2seq(handle, _TONE_REWRITE + text, max_new_tokens=min(1024, max(128, len(text.split()) * 3)))
        return suite.cleanup_spacing(out) or text
