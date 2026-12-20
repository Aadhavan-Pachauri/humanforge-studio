"""Deterministic local demo engine.

This is *not* a neural model. It is a transparent, rule-based generator and a
feature-based detector that let the entire product (UI, GAN loop, streaming,
history, settings) run on a laptop with no GPU. The neural engines implement
the same contracts and take over when weights are available.
"""

from __future__ import annotations

import hashlib
import random
import re
import statistics
import time

from app.core.chunking import split_sentences
from app.core.meaning import protected_tokens
from app.core.metrics import text_stats
from app.schemas import HumanizeOptions

from .base import Detection, DetectorEngine, HumanizerEngine

# --------------------------------------------------------------------------
# Detector heuristics
# --------------------------------------------------------------------------

_AI_PHRASES: dict[str, float] = {
    "delve": 3.0, "tapestry": 3.2, "testament": 2.4, "multifaceted": 2.8,
    "pivotal": 2.2, "intricate": 2.0, "seamless": 2.2, "leverage": 1.8,
    "utilize": 1.6, "realm": 1.8, "foster": 1.6, "robust": 1.4,
    "comprehensive": 1.2, "nuanced": 1.8, "paradigm": 1.8, "holistic": 2.0,
    "crucial": 1.4, "vital": 1.2, "showcase": 1.6, "embark": 1.8,
    "elevate": 1.8, "unlock": 1.4, "empower": 1.6, "transformative": 2.2,
    "cutting-edge": 1.8, "ever-evolving": 2.6, "landscape": 1.4,
    "navigate": 1.0, "underscores": 2.4, "underscore": 2.0,
    "in today's": 2.6, "at the end of the day": 2.0, "it is worth noting": 3.0,
    "it's worth noting": 3.0, "it is important to note": 3.2,
    "it's important to note": 3.2, "in conclusion": 2.4, "in summary": 1.8,
    "moreover": 2.8, "furthermore": 2.8, "additionally": 2.2, "consequently": 2.0,
    "not only": 1.6, "but also": 1.8, "a myriad of": 2.8, "myriad": 2.0,
    "plethora": 2.4, "pivotal role": 2.4, "rich tapestry": 3.4,
    "deep dive": 1.6, "game-changer": 2.0, "best practices": 1.2,
    "on the other hand": 0.8, "overall": 0.6, "ultimately": 1.2,
    "harness": 1.2, "illuminate": 1.6, "mirror": 0.8, "beacon": 2.0,
    "cornerstone": 2.2, "spearhead": 2.0, "synergy": 2.6, "streamline": 1.4,
}

_TRANSITION_START = re.compile(
    r"^(however|moreover|furthermore|additionally|consequently|therefore|"
    r"in addition|in conclusion|overall|ultimately|firstly|secondly|finally|"
    r"notably|importantly|similarly|likewise|nonetheless|nevertheless)\b",
    re.I,
)
_PASSIVE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?\w+(?:ed|en)\b", re.I
)
_HEDGE = re.compile(r"\b(?:may|might|could|can|often|typically|generally|usually|potentially)\b", re.I)
_CONTRACTION = re.compile(r"\b\w+['\u2019](?:t|s|re|ve|ll|d|m)\b", re.I)
_FRAGMENT = re.compile(r"^(?:and|but|or|so|yet|because|which|while)\b", re.I)


def _clamp(x: float, lo: float = 0.02, hi: float = 0.98) -> float:
    return max(lo, min(hi, x))


def _sentence_features(sentence: str, doc_mean_len: float, doc_stdev: float) -> dict[str, float]:
    low = sentence.lower()
    words = re.findall(r"[A-Za-z0-9\u2019'-]+", sentence)
    n = max(1, len(words))
    phrase_hits = sum(w for p, w in _AI_PHRASES.items() if p in low)
    transitions = 1.0 if _TRANSITION_START.search(sentence.strip()) else 0.0
    passive = len(_PASSIVE.findall(sentence)) / max(1, n / 12)
    hedges = len(_HEDGE.findall(sentence)) / n
    contractions = len(_CONTRACTION.findall(sentence))
    fragment = 1.0 if _FRAGMENT.search(sentence.strip()) else 0.0
    em_dash = sentence.count("\u2014") + sentence.count(" -- ")
    tricolon = 1.0 if re.search(r",\s+[^,]{2,40},?\s+and\s+", sentence) else 0.0
    not_only = 1.0 if re.search(r"not only.*but also", low) else 0.0
    uniformity = 0.0
    if doc_stdev > 0 and doc_mean_len > 0:
        z = abs(len(words) - doc_mean_len) / doc_stdev
        uniformity = max(0.0, 1.0 - min(z, 2.0) / 2.0)

    raw = (
        0.16
        + min(0.42, phrase_hits * 0.055)
        + transitions * 0.06
        + min(0.10, passive * 0.05)
        + min(0.08, hedges * 0.5)
        + em_dash * 0.025
        + tricolon * 0.035
        + not_only * 0.05
        + uniformity * 0.10
        + max(0.0, 0.06 - contractions * 0.02)
        + (0.05 if n > 22 else 0.0)
        + (0.035 if fragment == 0 else -0.04)
        - (0.08 if n < 4 else 0.0)
    )
    # deterministic texture so repeated runs are stable
    jitter = (int(hashlib.sha1(sentence.encode()).hexdigest()[:4], 16) % 100) / 1000 - 0.05
    return {"score": _clamp(raw + jitter), "phrase_hits": phrase_hits, "uniformity": uniformity}


class HeuristicDetector(DetectorEngine):
    name = "demo-heuristic"

    def detect(self, text: str, sensitivity: float = 0.5) -> Detection:
        started = time.perf_counter()
        stats = text_stats(text)
        bounds = split_sentences(text)
        lengths = [len(re.findall(r"[A-Za-z0-9\u2019'-]+", text[s:e])) for s, e in bounds]
        mean_len = statistics.fmean(lengths) if lengths else 0.0
        stdev = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0

        sentences: list[dict] = []
        span_threshold = 0.6 - (sensitivity - 0.5) * 0.25
        spans: list[dict] = []
        open_span: dict | None = None
        tell_counter: dict[str, int] = {}

        for s, e in bounds:
            raw = text[s:e].strip()
            if not raw:
                continue
            feats = _sentence_features(raw, mean_len, stdev)
            score = feats["score"]
            low = raw.lower()
            for phrase in _AI_PHRASES:
                if phrase in low:
                    tell_counter[phrase] = tell_counter.get(phrase, 0) + 1
            sentences.append({"start": s, "end": e, "score": round(score, 4), "text": raw})
            if score >= span_threshold:
                if open_span and s - open_span["end"] <= 2:
                    open_span["end"] = e
                    open_span["score"] = max(open_span["score"], score)
                    open_span["text"] = text[open_span["start"]:e]
                else:
                    if open_span:
                        spans.append(open_span)
                    open_span = {"start": s, "end": e, "score": score, "label": "ai", "text": raw}
            elif open_span:
                spans.append(open_span)
                open_span = None
        if open_span:
            spans.append(open_span)

        weights = [max(1, len(re.findall(r"\w+", x["text"]))) for x in sentences] or [1]
        mean_score = (
            sum(x["score"] * w for x, w in zip(sentences, weights, strict=False)) / sum(weights)
            if sentences
            else 0.0
        )
        p90 = sorted(x["score"] for x in sentences)[int(len(sentences) * 0.9)] if sentences else 0.0
        overall = _clamp(0.7 * mean_score + 0.3 * p90, 0.01, 0.99)
        # document-level signals
        if stats["sentences"] >= 4:
            if stats["sentence_stdev"] < 4:
                overall = _clamp(overall + 0.06)
            if stats["lexical_diversity"] < 0.45:
                overall = _clamp(overall + 0.04)

        stats_out = {
            **stats,
            "mean_sentence_score": round(mean_score, 4),
            "span_threshold": round(span_threshold, 3),
            "burstiness": stats["sentence_stdev"],
            "top_tells": sorted(tell_counter.items(), key=lambda kv: -kv[1])[:8],
            "uniformity": round(1 / (1 + stats["sentence_stdev"] / 8), 3),
        }
        return Detection(
            overall=round(overall, 4),
            spans=[{**sp, "score": round(sp["score"], 4)} for sp in spans],
            sentences=sentences,
            stats=stats_out,
            engine=self.name,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )


# --------------------------------------------------------------------------
# Humanizer (rule-based demo generator)
# --------------------------------------------------------------------------

_REWRITES: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\bdelve into\b", re.I), ["dig into", "get into", "look closely at"]),
    (re.compile(r"\bdelves into\b", re.I), ["digs into", "gets into", "looks closely at"]),
    (re.compile(r"\bdelve\b", re.I), ["dig", "explore", "examine"]),
    (re.compile(r"\brich tapestry\b", re.I), ["mix", "messy weave", "jumble"]),
    (re.compile(r"\btapestry\b", re.I), ["mix", "weave", "mosaic"]),
    (re.compile(r"\bit is important to note that\b", re.I), ["", "Worth saying:", "One thing matters here:"]),
    (re.compile(r"\bit'?s important to note that\b", re.I), ["", "Worth saying:", "One thing matters here:"]),
    (re.compile(r"\bit is worth noting that\b", re.I), ["", "Notably,", "One detail:"]),
    (re.compile(r"\bmoreover\b", re.I), ["Also", "And", "On top of that"]),
    (re.compile(r"\bfurthermore\b", re.I), ["And", "Also", "Beyond that"]),
    (re.compile(r"\badditionally\b", re.I), ["Also", "Plus", "On top of that"]),
    (re.compile(r"\bconsequently\b", re.I), ["So", "As a result"]),
    (re.compile(r"\btherefore\b", re.I), ["So", "Which means"]),
    (re.compile(r"\bin conclusion\b", re.I), ["So", "To wrap up"]),
    (re.compile(r"\bultimately\b", re.I), ["In the end", "Finally"]),
    (re.compile(r"\bmultifaceted\b", re.I), ["many-sided", "layered", "complicated"]),
    (re.compile(r"\bpivotal\b", re.I), ["central", "key", "load-bearing"]),
    (re.compile(r"\bintricate\b", re.I), ["detailed", "fiddly", "fine-grained"]),
    (re.compile(r"\bseamless(ly)?\b", re.I), ["smooth", "effortless"]),
    (re.compile(r"\bleverages\b", re.I), ["uses", "draws on", "harnesses"]),
    (re.compile(r"\bleverage\b", re.I), ["use", "draw on", "put to work"]),
    (re.compile(r"\butilize\b", re.I), ["use", "work with"]),
    (re.compile(r"\bmyriad of\b", re.I), ["many", "a pile of"]),
    (re.compile(r"\ba myriad of\b", re.I), ["many", "a pile of"]),
    (re.compile(r"\bplethora\b", re.I), ["glut", "pile", "surplus"]),
    (re.compile(r"\bfoster(s|ing)?\b", re.I), ["build{s}", "encourage{s}", "grow{s}"]),
    (re.compile(r"\bunderscore(s|d)?\b", re.I), ["show{s}", "highlight{s}", "drive{s} home"]),
    (re.compile(r"\bembark on\b", re.I), ["start", "begin", "set out on"]),
    (re.compile(r"\bever-evolving\b", re.I), ["changing", "moving"]),
    (re.compile(r"\bcutting-edge\b", re.I), ["new", "advanced", "state-of-the-art"]),
    (re.compile(r"\btransformative\b", re.I), ["big", "far-reaching"]),
    (re.compile(r"\bempower(s|ing)?\b", re.I), ["let{s}", "help{s}", "give{s} room to"]),
    (re.compile(r"\bunlock(s|ing)?\b", re.I), ["open{s}", "free{s}", "find{s}"]),
    (re.compile(r"\bholistic\b", re.I), ["whole-system", "big-picture"]),
    (re.compile(r"\bparadigm\b", re.I), ["model", "frame"]),
    (re.compile(r"\bnuanced\b", re.I), ["subtle", "shaded"]),
    (re.compile(r"\brobust\b", re.I), ["solid", "hard-wearing"]),
    (re.compile(r"\bcomprehensive\b", re.I), ["complete", "wide-ranging"]),
    (re.compile(r"\bstreamlin(e|es|ed|ing)\b", re.I), ["simplif{y}", "tighten{s}", "clean{s} up"]),
]

_CONTRACTIONS = [
    (re.compile(r"\bit is\b", re.I), "it's"),
    (re.compile(r"\bthat is\b", re.I), "that's"),
    (re.compile(r"\bthere is\b", re.I), "there's"),
    (re.compile(r"\bdo not\b", re.I), "don't"),
    (re.compile(r"\bdoes not\b", re.I), "doesn't"),
    (re.compile(r"\bdid not\b", re.I), "didn't"),
    (re.compile(r"\bcannot\b", re.I), "can't"),
    (re.compile(r"\bcan not\b", re.I), "can't"),
    (re.compile(r"\bwill not\b", re.I), "won't"),
    (re.compile(r"\bis not\b", re.I), "isn't"),
    (re.compile(r"\bare not\b", re.I), "aren't"),
    (re.compile(r"\bwas not\b", re.I), "wasn't"),
    (re.compile(r"\bwere not\b", re.I), "weren't"),
    (re.compile(r"\bhave not\b", re.I), "haven't"),
    (re.compile(r"\bhas not\b", re.I), "hasn't"),
    (re.compile(r"\bwould not\b", re.I), "wouldn't"),
    (re.compile(r"\byou are\b", re.I), "you're"),
    (re.compile(r"\bwe are\b", re.I), "we're"),
    (re.compile(r"\bthey are\b", re.I), "they're"),
    (re.compile(r"\bI am\b"), "I'm"),
]

def _seed(text: str, options: HumanizeOptions, round_index: int) -> int:
    h = hashlib.sha256(
        f"{text}|{options.model_dump_json()}|{round_index}".encode()
    ).hexdigest()
    return int(h[:16], 16)


def _choose(rng: random.Random, options: list[str]) -> str:
    return options[rng.randrange(len(options))]


def _case_like(replacement: str, original: str) -> str:
    if not replacement:
        return replacement
    if original[:1].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _match_form(replacement: str, matched: str) -> str:
    """Carry a verb ending from the matched word onto the replacement."""
    low = matched.lower()
    # Placeholder forms such as "build{s}" / "simplif{y}".
    if "{y}" in replacement:
        stem = replacement.replace("{y}", "")
        if low.endswith("ing"):
            return stem + "ying"
        if low.endswith("s") and not low.endswith("ss"):
            return (stem[:-1] + "ies") if stem.endswith("y") else stem + "s"
        return stem + "y"
    if "{s}" in replacement:
        stem = replacement.replace("{s}", "")
        parts = stem.split(" ", 1)
        head, tail = parts[0], (" " + parts[1] if len(parts) > 1 else "")
        if low.endswith("ing") and not head.endswith("ing"):
            base = head[:-1] if head.endswith("e") else head
            return base + "ing" + tail
        if low.endswith("ed") and not head.endswith("ed"):
            base = head[:-1] if head.endswith("e") else head
            return base + "ed" + tail
        if low.endswith("s") and not low.endswith("ss") and not head.endswith("s"):
            return head + "s" + tail
        return stem
    if low.endswith("ing") and not replacement.endswith("ing"):
        stem = replacement[:-1] if replacement.endswith("e") else replacement
        return stem + "ing"
    if low.endswith("ed") and not replacement.endswith("ed"):
        stem = replacement[:-1] if replacement.endswith("e") else replacement
        return stem + "ed"
    if low.endswith("s") and not low.endswith("ss") and not replacement.endswith("s"):
        return replacement + "s"
    return replacement


_STARTER_RE = re.compile(
    r"(?:Also|Moreover|Furthermore|Additionally|And|So|Notably|Beyond that|On top of that|"
    r"Worth saying:|One thing matters here:|One detail:|It'?s worth noting that|It is worth noting that|"
    r"It is (?:important|worth) to note that|It'?s important to note that)[,:]?\s+",
    re.I,
)


def dedup_starters(text: str) -> str:
    """Remove stacked discourse starters ('Also Worth saying:', 'Notably, Beyond that,')."""
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)]
    out = text
    for start in reversed(starts):
        segment = out[start:]
        first = _STARTER_RE.match(segment)
        if not first:
            continue
        rest = segment[first.end():]
        if _STARTER_RE.match(rest):
            out = out[:start] + rest
    return out


def _cleanup_spacing(text: str) -> str:
    """Collapse stray spaces and repair punctuation spacing after rewrites."""
    lines: list[str] = []
    for line in text.split("\n"):
        p = re.sub(r"[ \t]+", " ", line)
        p = re.sub(r"\s+([,.!?;:])", r"\1", p)
        p = re.sub(r"^\s*[,;]\s*", "", p)
        p = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", p)
        p = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), p)
        p = re.sub(r"(^|[.!?]\s+)(And|Also|So),\s+", r"\1\2 ", p)
        lines.append(p.strip())
    return dedup_starters("\n".join(lines).strip())


def _protect(text: str) -> tuple[str, dict[str, str]]:
    """Swap protected tokens for placeholders so rules cannot corrupt them."""
    keep: dict[str, str] = {}
    for i, token in enumerate(sorted(protected_tokens(text), key=len, reverse=True)):
        if not token or token not in text:
            continue
        key = f"\u2063P{i}\u2063"
        keep[key] = token
        text = text.replace(token, key)
    return text, keep


def _restore(text: str, keep: dict[str, str]) -> str:
    for key, token in keep.items():
        text = text.replace(key, token)
    return text


def _split_long_sentence(sentence: str, rng: random.Random, aggressiveness: float) -> list[str]:
    if len(re.findall(r"\w+", sentence)) < 26 or rng.random() > aggressiveness:
        return [sentence]
    for marker in (", and ", "; ", ", but ", " which ", ", which "):
        idx = sentence.find(marker)
        if 15 < idx < len(sentence) - 20:
            left = sentence[:idx].rstrip(",;")
            right = sentence[idx + len(marker):]
            if marker.startswith(", which") or marker == " which ":
                return [left + ".", "That " + right[0].lower() + right[1:]]
            return [left + ".", _case_like(right, sentence)]
    return [sentence]


class HeuristicHumanizer(HumanizerEngine):
    name = "demo-rules"

    def humanize(
        self,
        text: str,
        options: HumanizeOptions,
        *,
        feedback: list[dict] | None = None,
        round_index: int = 1,
        progress=None,
    ) -> str:
        rng = random.Random(_seed(text, options, round_index))
        aggressiveness = 0.35 + options.strength / 100 * 0.6
        paragraphs = re.split(r"(\n\s*\n)", text)
        out_paragraphs: list[str] = []
        total = max(1, len(paragraphs))

        for pi, para in enumerate(paragraphs):
            if not para.strip() or para.isspace():
                out_paragraphs.append(para)
                continue
            protected, keep = _protect(para)
            if pi % max(1, total // 3) == 0 and progress:
                progress(
                    {
                        "type": "phase",
                        "phase": "humanizing",
                        "message": f"Rewriting paragraph {pi + 1} of {len(paragraphs)}",
                        "done": pi,
                        "total": len(paragraphs),
                    }
                )
            # paragraph-local aggressiveness boost when the discriminator flagged it
            flagged_here = any(
                (f.get("text") or "")[:40] in para for f in (feedback or []) if f.get("text")
            )
            boost = 0.15 if flagged_here else 0.0
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", protected) if s]
            new_sentences: list[str] = []
            for sent in sentences:
                working = sent
                for pattern, choices in _REWRITES:
                    if pattern.search(working) and rng.random() < min(
                        0.95, aggressiveness + boost
                    ):
                        replacement = _choose(rng, choices)
                        working = pattern.sub(
                            lambda m, r=replacement: _case_like(
                                _match_form(r, m.group(0)), m.group(0)
                            ),
                            working,
                            count=1,
                        )
                if rng.random() < aggressiveness * (0.6 + boost):
                    for pattern, replacement in _CONTRACTIONS:
                        if pattern.search(working):
                            working = pattern.sub(
                                lambda m, r=replacement: _case_like(r, m.group(0)), working, count=1
                            )
                            break
                # Generic synonym pass so later GAN rounds can still move.
                generic = {
                    "important": ["key", "significant"], "big": ["large", "substantial"],
                    "show": ["demonstrate", "reveal"], "shows": ["demonstrates", "reveals"],
                    "help": ["support", "assist"], "helps": ["supports", "assists"],
                    "many": ["numerous"], "people": ["individuals"], "need": ["require"],
                    "needs": ["requires"], "use": ["apply", "work with"], "uses": ["applies"],
                }
                for word, options in generic.items():
                    if rng.random() < aggressiveness * 0.5:
                        working = re.sub(
                            rf"\b{word}\b",
                            lambda m, o=options: _case_like(o[rng.randrange(len(o))], m.group(0)),
                            working,
                            count=1,
                            flags=re.I,
                        )
                working = re.sub(r"\s{2,}", " ", working).strip()
                working = re.sub(r"^\s*[,;]\s*", "", working)
                if working:
                    parts = _split_long_sentence(working, rng, aggressiveness + boost)
                    new_sentences.extend(p.strip() for p in parts if p.strip())
            joined = " ".join(new_sentences)
            joined = re.sub(r"(^|\.\s+)(And|Also|So),\s+", r"\1\2 ", joined)
            joined = _restore(joined, keep)
            out_paragraphs.append(joined)
        result = "".join(out_paragraphs).strip()
        result = _cleanup_spacing(result)
        # never return something meaningfully shorter through over-editing
        if len(result.split()) < len(text.split()) * 0.55:
            return text
        return result
