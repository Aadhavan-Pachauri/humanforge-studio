"""Opt-in similarity search against OpenAlex's scholarly metadata and abstracts.

This is not a web-wide plagiarism database. Only the submitted short search
phrases leave the machine; matching is against the returned titles/abstracts.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

from app.core.chunking import split_sentences

_WORDS = re.compile(r"[\w'-]+", re.UNICODE)
_ENDPOINT = "https://api.openalex.org/works"


def search_phrases(text: str, limit: int = 3) -> list[str]:
    """Pick a bounded number of passages spread across the document."""
    candidates = []
    for start, end in split_sentences(text):
        words = _WORDS.findall(text[start:end])
        if len(words) >= 8:
            candidates.append(" ".join(words[:16]))
    if not candidates:
        return []
    if limit <= 0:
        return []
    if len(candidates) <= limit or limit == 1:
        return candidates[:limit]
    return [candidates[round(i * (len(candidates) - 1) / (limit - 1))] for i in range(limit)]


def _abstract(index: dict | None) -> str:
    words: list[tuple[int, str]] = []
    for word, positions in (index or {}).items():
        for position in positions:
            if isinstance(position, int):
                words.append((position, word))
    return " ".join(word for _, word in sorted(words))


def _overlap(source: str, other: str, n: int = 5) -> tuple[float, list[str]]:
    a = [x.lower() for x in _WORDS.findall(source)]
    b = [x.lower() for x in _WORDS.findall(other)]
    if len(a) < n or len(b) < n:
        return 0.0, []
    source_grams = {tuple(a[i:i+n]) for i in range(len(a)-n+1)}
    other_grams = {tuple(b[i:i+n]) for i in range(len(b)-n+1)}
    shared = source_grams & other_grams
    return round(100 * len(shared) / len(source_grams), 2), [" ".join(g) for g in sorted(shared)[:8]]


def search_openalex(text: str) -> dict:
    queries = search_phrases(text)
    if not queries:
        return {"queries": [], "results": [], "searched": 0, "warning": "Add at least eight words for a web search."}
    works: dict[str, dict] = {}
    errors = []
    for query in queries:
        url = _ENDPOINT + "?" + urllib.parse.urlencode({"search": query, "per-page": 5})
        request = urllib.request.Request(url, headers={"User-Agent": "HumanForge/1.0 (scholarly similarity search)"})
        try:
            with urllib.request.urlopen(request, timeout=12) as response:
                payload = json.load(response)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
        for work in payload.get("results", []):
            work_id = work.get("id")
            if not work_id or work_id in works:
                continue
            title = work.get("display_name") or "Untitled"
            abstract = _abstract(work.get("abstract_inverted_index"))
            score, matches = _overlap(text, title + " " + abstract)
            # Search relevance is not proof of copied text. Show only evidence.
            if matches:
                works[work_id] = {
                    "title": title,
                    "url": work.get("doi") or work_id,
                    "year": work.get("publication_year"),
                    "abstract_available": bool(abstract),
                    "score": score,
                    "matches": matches,
                }
    return {
        "provider": "OpenAlex",
        "queries": queries,
        "searched": len(queries) - len(errors),
        "results": sorted(works.values(), key=lambda item: -item["score"]),
        "warning": ("Some searches failed: " + "; ".join(errors[:2])) if errors else None,
        "scope": "Scholarly titles and available abstracts only; not a web-wide or full-text scan.",
    }
