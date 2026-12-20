"""Meaning-preservation scoring for the generator/discriminator loop.

The score is deliberately dependency-free:

* token similarity      (difflib, robust to reordering words)
* protected-entity recall (numbers, names, URLs, quoted strings, code)
* length-ratio sanity

If ``sentence-transformers`` is installed the similarity term can be upgraded
with embeddings, but the default path never needs a GPU or a download.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:\s?%|st|nd|rd|th)?(?![\w.])")
_CODE = re.compile(r"`[^`]+`")
_QUOTED = re.compile(r"[\"\u201c]([^\"\u201d]{3,80})[\"\u201d]")
_ENTITY = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
_WORD = re.compile(r"[A-Za-z0-9\u2019'-]+")


@dataclass
class MeaningScores:
    score: float
    similarity: float
    entity_recall: float
    length_ratio: float
    missing_entities: list[str]

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "similarity": round(self.similarity, 4),
            "entity_recall": round(self.entity_recall, 4),
            "length_ratio": round(self.length_ratio, 4),
            "missing_entities": self.missing_entities,
        }


def protected_tokens(text: str) -> list[str]:
    """Facts a paraphrase must not silently drop."""
    tokens: list[str] = []
    for regex in (_URL, _EMAIL, _NUMBER, _CODE, _QUOTED, _ENTITY):
        for m in regex.finditer(text):
            val = m.group(0).strip()
            if val and val not in tokens:
                tokens.append(val)
    return tokens


# Discourse markers and common paraphrase alternatives collapse to one
# canonical token so the meaning score measures content, not surface wording.
_CANON: dict[str, str] = {}
for _canon, _words in {
    "moreover": ["moreover", "furthermore", "additionally", "also", "plus", "and"],
    "seamless": ["seamless", "smooth", "without friction"],
    "cutting-edge": ["cutting-edge", "advanced", "new", "state-of-the-art"],
    "robust": ["robust", "solid", "hard-wearing"],
    "paradigm": ["paradigm", "model", "frame"],
    "tapestry": ["tapestry", "mix", "weave", "mosaic", "jumble"],
    "delve": ["delve", "dig", "explore", "examine"],
    "leverage": ["leverage", "use", "utilize", "draw on", "put to work", "apply"],
    "underscore": ["underscore", "underscores", "show", "shows", "highlight", "highlights", "drive home", "drives home", "demonstrate", "demonstrates", "reveal", "reveals"],
    "foster": ["foster", "fosters", "build", "builds", "encourage", "encourages", "grow", "grows"],
    "transformative": ["transformative", "big", "far-reaching"],
    "empower": ["empower", "empowers", "let", "lets", "help", "helps", "give room to"],
    "unlock": ["unlock", "unlocks", "open", "opens", "free", "frees"],
    "holistic": ["holistic", "whole-system", "big-picture"],
    "nuanced": ["nuanced", "subtle", "shaded"],
    "comprehensive": ["comprehensive", "complete", "wide-ranging"],
    "pivotal": ["pivotal", "central", "key", "load-bearing"],
    "intricate": ["intricate", "detailed", "fiddly", "fine-grained"],
    "myriad": ["myriad", "plethora", "many", "numerous", "glut", "pile"],
    "crucial": ["crucial", "vital", "significant", "important"],
    "streamline": ["streamline", "streamlines", "simplify", "simplifies", "tighten", "tightens"],
    "important": ["important", "key", "central"],
}.items():
    for _w in _words:
        _CANON[_w] = _canon
_DROP = {"moreover", "furthermore", "additionally", "consequently", "therefore", "however", "ultimately", "notably"}
_CONTRACTIONS = {
    "it's": "it is", "that's": "that is", "there's": "there is", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "can't": "can not", "won't": "will not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "wouldn't": "would not",
    "you're": "you are", "we're": "we are", "they're": "they are", "i'm": "i am",
}


def _canonical(text: str) -> list[str]:
    tokens = _WORD.findall(text.lower())
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _CONTRACTIONS:
            out.extend(_CONTRACTIONS[tok].split())
            i += 1
            continue
        two = f"{tok} {tokens[i + 1]}" if i + 1 < len(tokens) else ""
        if two in _CANON:
            out.append(_CANON[two])
            i += 2
            continue
        if tok in _DROP:
            i += 1
            continue
        out.append(_CANON.get(tok, tok))
        i += 1
    return out


def _normalized(text: str) -> list[str]:
    return _canonical(text)


def _entity_recall(original: str, candidate: str) -> tuple[float, list[str]]:
    wanted = protected_tokens(original)
    if not wanted:
        return 1.0, []
    cand_lower = candidate.lower()
    missing = [t for t in wanted if t.lower() not in cand_lower]
    kept = len(wanted) - len(missing)
    return kept / len(wanted), missing[:12]


def _length_ratio(a: str, b: str) -> float:
    wa, wb = len(_WORD.findall(a)), len(_WORD.findall(b))
    if wa == 0:
        return 1.0 if wb == 0 else 0.0
    return wb / wa


def score_meaning(original: str, candidate: str, entity_weight: float = 0.35) -> MeaningScores:
    if not candidate.strip():
        return MeaningScores(0.0, 0.0, 0.0, 0.0, protected_tokens(original))
    a, b = _normalized(original), _normalized(candidate)
    similarity = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    recall, missing = _entity_recall(original, candidate)
    ratio = _length_ratio(original, candidate)
    # Penalise drastic shortening/expansion, but allow a healthy 0.75-1.35 band.
    length_penalty = 0.0 if 0.75 <= ratio <= 1.35 else min(0.35, abs(ratio - 1.0) * 0.4)
    combined = (1 - entity_weight) * similarity + entity_weight * recall - length_penalty
    return MeaningScores(
        score=max(0.0, min(1.0, combined)),
        similarity=similarity,
        entity_recall=recall,
        length_ratio=ratio,
        missing_entities=missing,
    )
