"""Deterministic human-cadence editing stage for the Humanizer Stack.

This is a rule-based *style transformer*, not a language model. It makes
conservative, grammar-safe edits that move clean AI-style prose toward a more
spoken human cadence:

* drops stock lead-ins ("It is worth noting that", "I would like to emphasise that")
* swaps formal discourse markers for shorter spoken ones ("Furthermore," -> "Also,",
  "However," -> "But ", "Therefore," -> "So ")
* contracts common auxiliaries ("it is" -> "it's", "does not" -> "doesn't")
* swaps inflated vocabulary for plain words ("utilise" -> "use", "numerous" -> "many")
* splits very long sentences at safe clause boundaries (";", ", and", ", but")

It never adds facts, names, numbers or opinions, and never inserts typos.
``cadence_metrics`` reports structural style statistics used by the Critic.
"""

from __future__ import annotations

import re
import statistics

from app.core.ai_vocab import replace_ai_words

_LEADINS = [
    r"it is worth noting that\s+",
    r"it(?:'s| is) important to note that\s+",
    r"it(?:'s| is) important to recognise that\s+",
    r"it(?:'s| is) important to recognize that\s+",
    r"it(?:'s| is) important to remember that\s+",
    r"it(?:'s| is) worth remembering that\s+",
    r"it should be remembered that\s+",
    r"it should be noted that\s+",
    r"we must also remember that\s+",
    r"i would like to emphasi[sz]e that\s+",
    r"it is important to understand that\s+",
    r"it is (?:crucial|essential) to (?:note|recognize|recognise|remember|understand) that\s+",
    r"it is worth remembering that\s+",
    r"as (?:previously|mentioned earlier|noted earlier),?\s+",
    r"in the interests of\s+",
    r"when it comes to\s+",
]

_LEADIN_REPLACEMENTS = {
    r"in the interests of\s+": "for ",
    r"when it comes to\s+": "for ",
}

# (pattern, replacement cycle). "Also" / "Plus" / "On top of that" alternate.
_ADDITIVE_CYCLE = ("Also, ", "Plus, ", "On top of that, ")
_ADDITIVE_PATTERNS = [
    r"furthermore,\s*", r"moreover,\s*", r"additionally,\s*", r"in addition,\s*",
    r"besides that,\s*", r"not only that,\s*",
]
_TRANSITIONS = [
    (r"however,\s*", "But "),
    (r"nevertheless,\s*", "Still, "),
    (r"nonetheless,\s*", "Still, "),
    (r"therefore,\s*", "So "),
    (r"consequently,\s*", "So "),
    (r"thus,\s*", "So "),
    (r"ultimately,\s*", "In the end, "),
    (r"in conclusion,\s*", "All in all, "),
    (r"as a result,\s*", "So "),
    (r"in summary,\s*", "All in all, "),
    (r"to summarize,\s*", "All in all, "),
    (r"to summarise,\s*", "All in all, "),
    (r"first and foremost,\s*", "First, "),
    (r"last but not least,\s*", "Finally, "),
]

_CONTRACTIONS = [
    (r"\bit is\b", "it's"), (r"\bthat is\b", "that's"), (r"\bthere is\b", "there's"),
    (r"\bwhat is\b", "what's"), (r"\bwho is\b", "who's"), (r"\bhere is\b", "here's"),
    (r"\bdoes not\b", "doesn't"), (r"\bdo not\b", "don't"), (r"\bdid not\b", "didn't"),
    (r"\bis not\b", "isn't"), (r"\bare not\b", "aren't"), (r"\bwas not\b", "wasn't"),
    (r"\bwere not\b", "weren't"), (r"\bcannot\b", "can't"), (r"\bcan not\b", "can't"),
    (r"\bwill not\b", "won't"), (r"\bwould not\b", "wouldn't"), (r"\bshould not\b", "shouldn't"),
    (r"\bcould not\b", "couldn't"), (r"\bhave not\b", "haven't"), (r"\bhas not\b", "hasn't"),
    (r"\bhad not\b", "hadn't"), (r"\bwe are\b", "we're"), (r"\bthey are\b", "they're"),
    (r"\byou are\b", "you're"), (r"\bwe will\b", "we'll"), (r"\bthey will\b", "they'll"),
    (r"\byou will\b", "you'll"), (r"\bit will\b", "it'll"), (r"\bi am\b", "I'm"),
    (r"\bwe have\b", "we've"), (r"\bthey have\b", "they've"), (r"\byou have\b", "you've"),
    (r"\bwould have\b", "would've"), (r"\bshould have\b", "should've"),
    (r"\bcould have\b", "could've"), (r"\bmust not\b", "mustn't"),
    (r"\bwe have\b", "we've"), (r"\bthey have\b", "they've"), (r"\byou have\b", "you've"),
    (r"\bwe will\b", "we'll"), (r"\bthey will\b", "they'll"), (r"\byou will\b", "you'll"),
    (r"\bit will\b", "it'll"), (r"\bhe is\b", "he's"), (r"\bshe is\b", "she's"),
    (r"\bi am\b", "I'm"), (r"\blet us\b", "let's"),
]

# Inflated / Latinate vocabulary -> plain equivalents. Case of the first letter is kept.
_PLAIN_WORDS = [
    (r"a multitude of", "many"), (r"a plethora of", "many"), (r"a large number of", "many"),
    (r"the majority of", "most"), (r"in order to", "to"), (r"due to the fact that", "because"),
    (r"for the purpose of", "to"), (r"with regard to", "about"), (r"in terms of", "for"),
    (r"at this point in time", "now"), (r"in the near future", "soon"),
    (r"fundamentally", "really"), (r"numerous", "many"), (r"individuals", "people"),
    (r"utilize|utilise", "use"), (r"utilizes|utilises", "uses"), (r"utilized|utilised", "used"),
    (r"utilizing|utilising", "using"), (r"utilization|utilisation", "use"),
    (r"demonstrate", "show"), (r"demonstrates", "shows"), (r"demonstrated", "showed"), (r"demonstrating", "showing"),
    (r"facilitate", "help"), (r"facilitates", "helps"), (r"facilitated", "helped"), (r"facilitating", "helping"),
    (r"commence", "start"), (r"commences", "starts"), (r"commenced", "started"), (r"commencing", "starting"),
    (r"subsequently", "later"), (r"approximately", "about"), (r"sufficient", "enough"),
    (r"obtain", "get"), (r"obtains", "gets"), (r"obtained", "got"), (r"obtaining", "getting"),
    (r"assist", "help"), (r"assists", "helps"), (r"assisted", "helped"),
    (r"require", "need"), (r"requires", "needs"), (r"required", "needed"),
    (r"provide", "give"), (r"provides", "gives"), (r"provided", "gave"),
    (r"purchase", "buy"), (r"purchases", "buys"), (r"purchased", "bought"),
    (r"endeavour", "try"), (r"endeavours", "tries"), (r"endeavoured", "tried"), (r"endeavor", "try"),
    (r"seamlessly", "smoothly"),
    (r"ensure", "make sure"), (r"ensures", "makes sure"), (r"ensured", "made sure"),
    (r"leverage", "use"), (r"leverages", "uses"), (r"leveraged", "used"), (r"leveraging", "using"),
    (r"streamline", "simplify"), (r"streamlines", "simplifies"), (r"streamlined", "simplified"), (r"streamlining", "simplifying"),
    (r"additional", "more"), (r"initiate", "start"), (r"initiated", "started"),
    (r"ascertain", "find out"), (r"currently", "now"), (r"concerning", "about"),
    (r"regarding", "about"), (r"prior to", "before"), (r"subsequent to", "after"),
    (r"in the event that", "if"), (r"in spite of the fact that", "although"),
    (r"it is possible that", "maybe"), (r"it is clear that", "clearly"),
    (r"has the ability to", "can"), (r"have the ability to", "can"),
    (r"is able to", "can"), (r"are able to", "can"),
    (r"plays a (?:crucial|key|vital|significant) role in", "is central to"),
    (r"make a contribution to", "help"), (r"take into consideration", "consider"),
    (r"a significant number of", "many"), (r"a wide range of", "many"), (r"a variety of", "many"),
    (r"the vast majority of", "most"), (r"on a daily basis", "daily"), (r"on a regular basis", "regularly"),
    (r"in close proximity to", "near"), (r"is capable of", "can"), (r"are capable of", "can"),
    (r"was capable of", "could"), (r"were capable of", "could"), (r"with the exception of", "except"),
    (r"as a means of", "to"), (r"in an attempt to", "to"), (r"in the absence of", "without"),
    (r"for the reason that", "because"), (r"has resulted in", "led to"), (r"have resulted in", "led to"),
    (r"a significant amount of", "a lot of"), (r"a wide variety of", "many kinds of"),
    (r"in today's fast-paced world,?\s*", ""), (r"in the modern era,?\s*", ""),
]

_STOCK_RE = re.compile(
    r"\b(furthermore|moreover|additionally|in addition|it is worth noting|it is important to note|"
    r"it is important to recognize|it is important to recognise|ultimately|in conclusion|"
    r"delve|leverage|leveraging|tapestry|pivotal|crucial|multitude|robust|seamless|seamlessly|"
    r"cutting-edge|paradigm|holistic|underscore|underscores|foster|fosters|unlock|unlocks|"
    r"transformative|empower|empowers|comprehensive|intricate|nuanced|streamline|streamlines)\b",
    re.I,
)
_CONTRACTION_RE = re.compile(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", re.I)

# Level-2 structural edits: real sentence restructuring, still meaning-safe.
_HEDGES = [
    (r"\bhas been shown to\b", "can"), (r"\bhave been shown to\b", "can"),
    (r"\bhas been demonstrated to\b", "can"), (r"\bhave been demonstrated to\b", "can"),
    (r"\bis known to\b", "can"), (r"\bare known to\b", "can"),
    (r"\bis believed to\b", "can"), (r"\bare believed to\b", "can"),
    (r"\bis considered to\b", "can"), (r"\bare considered to\b", "can"),
    (r"\bhas been found to\b", "can"), (r"\bhave been found to\b", "can"),
    (r"\bwas found to\b", "can"), (r"\bwere found to\b", "can"),
    (r"\bit has been shown that\b", "in fact"), (r"\bit has been demonstrated that\b", "in fact"),
    (r"\bit should be noted that\b", ""), (r"\bit must be noted that\b", ""),
]


def _structural_pass(text: str) -> str:
    """Level-2 edits: clause fronting, relative-clause splits, hedge removal."""
    # 1. Evidential hedges -> plain, active phrasing ("has been shown to X" -> "can X").
    for pattern, replacement in _HEDGES:
        text = re.sub(
            pattern,
            lambda match, rep=replacement: _preserve_case(match.group(0), rep),
            text,
            flags=re.I,
        )
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\b(in fact)\s+([a-z])", lambda m: m.group(1) + " " + m.group(2).upper(), text, flags=re.I)

    # 2. Trailing "which" relative clause -> its own sentence.
    #    ("The plan funds X, which was approved yesterday." -> "The plan funds X. It was approved yesterday.")
    def _which(m: re.Match) -> str:
        clause = m.group(1).strip()
        return ". It " + clause + m.group(2)

    text = re.sub(r",\s+which\s+([^,;.!?]{8,})([.!?])", _which, text)

    # 3. "X because Y." -> "X. This is because Y." (adverbial clause split).
    def _because(m: re.Match) -> str:
        return ". This is because " + m.group(1) + m.group(2)

    if not text.lstrip().lower().startswith("because"):
        text = re.sub(r"\s+because\s+([^,.!?]+?)([.!?])", _because, text, count=2)

    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = _sentence_start_capitalize(text)
    return text.strip()


def _cap_first(text: str) -> str:
    text = text.lstrip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def _preserve_case(original: str, replacement: str) -> str:
    if original[:1].isupper() and replacement:
        if original.isupper() and len(original) > 1:
            return replacement.upper()
        return replacement[0].upper() + replacement[1:]
    return replacement


def _sentence_start_capitalize(text: str) -> str:
    return re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )


_SUBJECTIVE_START = re.compile(
    r"^(?:they|it|this|these|those|he|she|there|we|you|i|one|people|teams?|managers?|students?|"
    r"researchers?|users?|customers?|employees?|companies?|the |a |an |his |her |their |our |my )",
    re.I,
)


def _split_long_sentences(text: str, max_words: int = 24) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= max_words:
            out.append(sentence)
            continue
        best = None
        for pattern in (r";\s+", r",\s+and\s+", r",\s+but\s+", r",\s+so\s+", r",\s+yet\s+"):
            for match in re.finditer(pattern, sentence):
                left = sentence[: match.start()].strip()
                right = sentence[match.end():].strip()
                lw, rw = len(left.split()), len(right.split())
                # "; " joins independent clauses; the comma conjunctions only
                # split when the right half carries its own subject (no bare
                # verb fragments like "Improve sleep quality.").
                independent = pattern == r";\s+"
                if lw >= 6 and rw >= 5 and (independent or _SUBJECTIVE_START.match(right)):
                    distance = abs(match.start() - len(sentence) / 2)
                    if best is None or distance < best[0]:
                        best = (distance, left, right)
        if best is not None:
            _, left, right = best
            out.append(left.rstrip(" ,;") + ".")
            out.append(_cap_first(right))
        else:
            out.append(sentence)
    return " ".join(out)


def apply_cadence(text: str, *, level: int = 1) -> str:
    """Apply conservative human-cadence edits. level 1 = full pass."""
    value = str(text or "").strip()
    if not value:
        return value

    # 1. Remove stock lead-ins, capitalising the remaining start of the sentence.
    for pattern in _LEADINS:
        replacement = _LEADIN_REPLACEMENTS.get(pattern, "")
        value = re.sub(
            r"(^|[.!?]\s+)" + pattern,
            lambda m, rep=replacement: m.group(1) + rep,
            value,
            flags=re.I,
        )
    value = _sentence_start_capitalize(value)

    # 2. Additive transitions -> rotating spoken alternatives at sentence starts.
    counter = {"n": 0}

    def _additive(match: re.Match) -> str:
        phrase = _ADDITIVE_CYCLE[counter["n"] % len(_ADDITIVE_CYCLE)]
        counter["n"] += 1
        return match.group(1) + phrase

    for pattern in _ADDITIVE_PATTERNS:
        value = re.sub(r"(^|[.!?]\s+)" + pattern, _additive, value, flags=re.I)

    # 3. Other formal discourse markers.
    for pattern, replacement in _TRANSITIONS:
        value = re.sub(
            r"(^|[.!?]\s+)" + pattern,
            lambda m, rep=replacement: m.group(1) + rep,
            value,
            flags=re.I,
        )

    # 4. Plain words (keep capitalisation of the matched span).
    for pattern, replacement in _PLAIN_WORDS:
        def _swap(match: re.Match, rep: str = replacement) -> str:
            try:
                rep_text = match.expand(rep)
            except (re.error, IndexError):
                rep_text = rep
            return _preserve_case(match.group(0), rep_text)

        value = re.sub(r"\b(?:" + pattern + r")\b", _swap, value, flags=re.I)

    # 4b. Research-backed AI-typical vocabulary -> everyday human words.
    value = replace_ai_words(value)

    # 5. Contractions.
    for pattern, replacement in _CONTRACTIONS:
        def _contract(match: re.Match, rep: str = replacement) -> str:
            return _preserve_case(match.group(0), rep)

        value = re.sub(pattern, _contract, value, flags=re.I)

    # 6. Split very long sentences at safe clause boundaries.
    value = _split_long_sentences(value)

    # 7. Tidy spacing and punctuation produced by removals.
    value = re.sub(r"[ \t]{2,}", " ", value)
    value = re.sub(r"\s+([,.!?;:])", r"\1", value)
    value = re.sub(r",\s*\.", ".", value)
    value = _sentence_start_capitalize(value)
    value = value.strip()

    # 8. Level 2: structural edits (clause splits/fronting, hedge removal).
    if level >= 2:
        value = _structural_pass(value)
    return value


def cadence_metrics(text: str) -> dict:
    """Structural style statistics used by the Critic (not a quality score)."""
    value = str(text or "").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", value) if s.strip()]
    lengths = [len(re.findall(r"[\w\u2019'-]+", s)) for s in sentences] or [0]
    mean = sum(lengths) / max(1, len(lengths))
    stdev = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0
    burstiness = stdev / max(1.0, mean)
    words = max(1, len(re.findall(r"[\w\u2019'-]+", value)))
    contractions = len(_CONTRACTION_RE.findall(value)) / words * 100.0
    stock = len(_STOCK_RE.findall(value))
    return {
        "sentences": len(sentences),
        "mean_sentence_words": round(mean, 2),
        "sentence_stdev": round(stdev, 2),
        "burstiness": round(burstiness, 3),
        "contractions_per_100": round(contractions, 2),
        "stock_phrases": stock,
    }


def cadence_bonus(text: str) -> float:
    """Higher = more human cadence. Used only to break ties between drafts."""
    m = cadence_metrics(text)
    burst = min(1.0, m["burstiness"] / 0.6)
    contractions = min(1.0, m["contractions_per_100"] / 2.0)
    stock_penalty = min(1.0, m["stock_phrases"] / 4.0)
    return round(0.45 * burst + 0.35 * contractions - 0.20 * stock_penalty, 4)
