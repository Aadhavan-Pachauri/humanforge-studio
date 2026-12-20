"""Sentence-aware chunking for ultra-long documents.

Chunks never overlap in the emitted output, but each chunk carries the tail of
its predecessor as context so the model can keep pronouns and argument flow
coherent across boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc",
    "e.g", "i.e", "cf", "ltd", "inc", "co", "corp", "dept", "univ", "approx",
    "fig", "no", "vol", "pp", "al", "a.m", "p.m", "u.s", "u.k", "u.n",
    "ph.d", "b.a", "m.a", "d.c", "rev", "hon", "gen", "col", "capt", "sgt",
}

_SENT_END = re.compile(r"(?<=[.!?])[\"'\u201d\u2019)]*\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    start: int
    end: int
    context: str = ""


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character offsets for sentences, preserving all text."""
    if not text:
        return []
    bounds: list[tuple[int, int]] = []
    start = 0
    for m in _SENT_END.finditer(text):
        end = m.end()
        candidate = text[start:end].strip()
        if not candidate:
            start = end
            continue
        last_word = re.split(r"[\s]+", candidate.rstrip(".\"')]"))[-1].lower()
        if last_word in _ABBREV:
            continue
        bounds.append((start, end))
        start = end
    if start < len(text):
        bounds.append((start, len(text)))
    return bounds


def _hard_split(text: str, start: int, max_chars: int) -> list[tuple[int, int]]:
    """Split an oversized sentence on whitespace into usable pieces."""
    out: list[tuple[int, int]] = []
    pos = start
    end_all = start + len(text)
    while pos < end_all:
        limit = min(pos + max_chars, end_all)
        if limit < end_all:
            space = text.rfind(" ", pos, limit)
            if space > pos + max_chars // 2:
                limit = space
        out.append((pos, limit))
        pos = limit
    return out


def _context_from(previous: Chunk, context_sentences: int) -> str:
    if not previous.text:
        return ""
    if context_sentences <= 0:
        return ""
    sentences = split_sentences(previous.text)
    tail = sentences[-context_sentences:] if sentences else []
    if not tail:
        return previous.text[-400:]
    ctx = previous.text[tail[0][0]:tail[-1][1]].strip()
    return ctx[-800:]


def chunk_text(text: str, max_chars: int = 6000, context_sentences: int = 2) -> list[Chunk]:
    """Group sentences into chunks of at most ``max_chars`` characters."""
    if not text.strip():
        return []
    max_chars = max(400, max_chars)
    pieces: list[tuple[int, int]] = []
    for s, e in split_sentences(text):
        if e - s > max_chars:
            pieces.extend(_hard_split(text[s:e], s, max_chars))
        else:
            pieces.append((s, e))

    chunks: list[Chunk] = []
    cur: list[tuple[int, int]] = []
    cur_len = 0
    for s, e in pieces:
        seg_len = e - s
        if cur and cur_len + seg_len > max_chars:
            chunks.append(_make_chunk(text, cur, chunks, context_sentences))
            cur, cur_len = [], 0
        cur.append((s, e))
        cur_len += seg_len
    if cur:
        chunks.append(_make_chunk(text, cur, chunks, context_sentences))
    return chunks


def _make_chunk(
    text: str, bounds: list[tuple[int, int]], prior: list[Chunk], context_sentences: int
) -> Chunk:
    start, end = bounds[0][0], bounds[-1][1]
    body = text[start:end].strip()
    ctx = _context_from(prior[-1], context_sentences) if prior else ""
    return Chunk(text=body, start=start, end=end, context=ctx)


def join_chunks(parts: list[str]) -> str:
    """Reassemble rewritten chunks, keeping paragraph structure where possible."""
    cleaned = [p.strip() for p in parts if p and p.strip()]
    return "\n\n".join(cleaned)


def estimate_chunks(text: str, max_chars: int = 6000) -> int:
    return len(chunk_text(text, max_chars=max_chars)) if text.strip() else 0
