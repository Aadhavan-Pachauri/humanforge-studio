"""Per-tool intelligence backed by separate Bonsai checkpoints.

Kept as thin adapters so the registry/API keep one call shape per tool.
Grammar returns structured diagnoses with reasons; Summarizer is LLM
map-reduce; Writer is outline-by-sections drafting / make-it-better rewrite.
"""

from __future__ import annotations

import threading

from app.engines.bonsai import BonsaiEngine

_ENGINES: dict[str, BonsaiEngine] = {}
_LOCK = threading.Lock()


def _bonsai(tool: str) -> BonsaiEngine:
    with _LOCK:
        if tool not in _ENGINES:
            _ENGINES[tool] = BonsaiEngine(tool)
        return _ENGINES[tool]


class NeuralGrammar:
    name = "Bonsai 8B grammar"

    def check(self, text: str) -> dict:
        return _bonsai("grammar").grammar(text)


class NeuralSummarizer:
    name = "Bonsai 8B summarizer"

    def summarize(self, text: str, level: str = "medium") -> dict:
        return _bonsai("summarizer").summarize(text, level)


class NeuralWriter:
    name = "Bonsai 8B writer"

    def write(self, topic: str, tone: str = "natural", length: str = "medium", seed: int = 7) -> dict:
        return _bonsai("writer").write(topic, tone, length, seed)

    def rewrite(self, text: str, *, tone: str = "natural") -> str:
        return _bonsai("writer").rewrite_better(text, tone=tone)
