"""Lightweight text statistics used by the detector and the UI."""

from __future__ import annotations

import re
import statistics
from collections import Counter

_WORD = re.compile(r"[A-Za-z0-9\u2019'-]+")
_SENT = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")

_VOWELS = "aeiouy"


def _syllables(word: str) -> int:
    word = word.lower()
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in _VOWELS
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def flesch_reading_ease(text: str) -> float:
    words = _WORD.findall(text)
    sentences = [s for s in _SENT.findall(text) if s.strip()]
    if not words or not sentences:
        return 0.0
    syllables = sum(_syllables(w) for w in words)
    score = 206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syllables / len(words))
    return round(max(0.0, min(120.0, score)), 1)


def text_stats(text: str) -> dict:
    words = _WORD.findall(text)
    sentences = [s.strip() for s in _SENT.findall(text) if s.strip()]
    lengths = [len(_WORD.findall(s)) for s in sentences] or [0]
    tokens = [w.lower() for w in words]
    ttr = (len(set(tokens)) / len(tokens)) if tokens else 0.0
    return {
        "words": len(words),
        "characters": len(text),
        "sentences": len(sentences),
        "paragraphs": len([p for p in re.split(r"\n\s*\n", text) if p.strip()]),
        "avg_sentence_words": round(sum(lengths) / len(lengths), 2),
        "sentence_stdev": round(statistics.pstdev(lengths), 2) if len(lengths) > 1 else 0.0,
        "lexical_diversity": round(ttr, 4),
        "flesch_reading_ease": flesch_reading_ease(text),
        "top_words": [w for w, _ in Counter(tokens).most_common(8)],
    }
