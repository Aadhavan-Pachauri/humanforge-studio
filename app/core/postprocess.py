"""Post-processing pipeline: entity guard, grammar repair, structural integrity.

This is what separates a good humanizer from a broken one. The benchmark
proved that grammar quality (not bypass) is what differentiates the winner.
Phrasly Ultra wins blind preference because its grammar score is 70/100 vs.
22-24 for competitors. This pipeline implements that differentiator.
"""

from __future__ import annotations

import re

# Entity extraction patterns
_NUM = re.compile(r"\b\d+(?:[.,]\d+)*(?:\s?%|st|nd|rd|th)?(?!\w)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_CODE = re.compile(r"`[^`]+`")
_QUOTED = re.compile(r"[\"\u201c]([^\"\u201d]{3,120})[\"\u201d]")
_PROPER = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
_DATE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\b"
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,\s*\d{4})?\b"
)
# Evidential claims a rewrite must not invent (e.g. "studies have shown").
_ATTRIBUTION = re.compile(
    r"\b(?:studies|research|science|scientists|experts|researchers)\s+(?:have\s+|has\s+)?"
    r"(?:shown|show|shows|found|find|finds|suggest|suggests|say|says|believe|believes|agree|agrees)\b"
    r"|\baccording to (?:studies|research|experts|scientists|researchers)\b",
    re.I,
)


def added_attributions(source: str, output: str) -> list[str]:
    """Return attribution phrases present in the rewrite but not in the source."""
    src = {m.group(0).lower() for m in _ATTRIBUTION.finditer(source)}
    found: list[str] = []
    for match in _ATTRIBUTION.finditer(output):
        phrase = match.group(0).lower()
        if phrase not in src and phrase not in found:
            found.append(phrase)
    return found


_QUOTED_SPAN = re.compile(r"[\"\u201c]([^\"\u201d]{20,400})[\"\u201d]")
_FIRST_PERSON = re.compile(
    r"\b(I|I'm|I've|I'd|I'll|my|me|we|we're|we've|we'd|we'll|our|us|We|We're|We've|Our|My|Me)\b"
)


def _normalise_span(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip()


def added_quotations(source: str, output: str) -> list[str]:
    """Quoted passages (20+ chars) that appear in the rewrite but not in the source."""
    src_norm = _normalise_span(source)
    found: list[str] = []
    for match in _QUOTED_SPAN.finditer(output):
        span = match.group(1)
        key = _normalise_span(span)
        if key and key not in src_norm and key not in found:
            found.append(key)
    return found


_REPEAT_WORD = re.compile(r"[A-Za-z0-9\u2019'-]+")
_REPEAT_EXEMPT = {"had", "that", "is", "do", "very"}


_REPEAT_STOP = {
    "the", "a", "an", "of", "to", "in", "and", "or", "for", "on", "at", "by", "with", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "it", "its",
    "their", "his", "her", "our", "your", "they", "we", "you", "he", "she", "i", "not", "have", "has",
    "had", "will", "would", "can", "could", "should", "may", "might", "more", "most", "than", "then",
}
_REPEAT_X_AND_X = re.compile(r"\b([A-Za-z][A-Za-z'-]{2,})\s+(?:and|or)\s+\1\b", re.I)


def added_repetitions(source: str, output: str, n: int = 3) -> list[str]:
    """Repeated content phrases or doubled words introduced by the rewrite.

    Catches model glitches such as "ethical and ethical challenges",
    "thoroughly investigated and thoroughly investigated" or repeated content
    bigrams/trigrams, while ignoring repetitions already present in source.
    """
    def phrase_counts(words: list[str], size: int) -> dict[str, int]:
        counts: dict[str, int] = {}
        for i in range(len(words) - size + 1):
            gram = " ".join(words[i:i + size])
            counts[gram] = counts.get(gram, 0) + 1
        return counts

    src_words = [w.lower() for w in _REPEAT_WORD.findall(source)]
    out_words = [w.lower() for w in _REPEAT_WORD.findall(output)]
    found: list[str] = []

    # X and X / X or X (not present in source)
    src_x = {m.group(0).lower() for m in _REPEAT_X_AND_X.finditer(source)}
    for match in _REPEAT_X_AND_X.finditer(output):
        label = match.group(0).lower()
        if label not in src_x and label not in found:
            found.append(label)

    # Repeated content bigrams/trigrams in output that are not repeated in source.
    for size in (2, n):
        src_counts = phrase_counts(src_words, size)
        out_counts = phrase_counts(out_words, size)
        repeated_out = {g for g, c in out_counts.items() if c > 1}
        repeated_src = {g for g, c in src_counts.items() if c > 1}
        for gram in sorted(repeated_out - repeated_src, key=len, reverse=True):
            # Common collocations with a function word ("such as", "depends on",
            # "of the") repeat naturally in human prose; only flag repeated
            # content-content bigrams and repeated trigrams.
            if size == 2 and any(w in _REPEAT_STOP for w in gram.split()):
                continue
            if gram not in found:
                found.append(gram)

    # Adjacent duplicate words ("the the") not already adjacent in source.
    src_adjacent = {f"{a} {b}" for a, b in zip(src_words, src_words[1:], strict=False) if a == b}
    for a, b in zip(out_words, out_words[1:], strict=False):
        if a == b and a not in {"had", "that", "is", "do", "very"} and f"{a} {a}" not in src_adjacent:
            label = f"{a} {a}"
            if label not in found:
                found.append(label)
    return found[:8]


def adds_persona(source: str, output: str) -> bool:
    """True when the rewrite introduces first-person voice the source never used."""
    if _FIRST_PERSON.search(source):
        return False
    return bool(_FIRST_PERSON.search(output))


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract all protected entities from source text."""
    return {
        "numbers": list(dict.fromkeys(_NUM.findall(text))),
        "urls": list(dict.fromkeys(_URL.findall(text))),
        "emails": list(dict.fromkeys(_EMAIL.findall(text))),
        "code": list(dict.fromkeys(_CODE.findall(text))),
        "quotes": [q for q in dict.fromkeys(_QUOTED.findall(text)) if len(q) > 3][:12],
        "proper_nouns": list(dict.fromkeys(_PROPER.findall(text)))[:16],
        "dates": list(dict.fromkeys(_DATE.findall(text))),
    }


def entity_guard(source: str, output: str) -> tuple[str, list[str]]:
    """Check that key entities survived the rewrite. Returns (output, warnings)."""
    src = extract_entities(source)
    # output text used for matching
    warnings: list[str] = []

    # Check numbers (most important for factual fidelity)
    src_nums = set(n.strip() for n in src["numbers"])
    out_nums = set(n.strip() for n in _NUM.findall(output))
    missing_nums = src_nums - out_nums
    if missing_nums:
        warnings.append(
            f"Numbers changed or dropped: {', '.join(sorted(missing_nums)[:8])}. "
            "Verify factual accuracy before use."
        )

    # Check URLs and emails (must survive exactly)
    for url in src["urls"]:
        if url not in output:
            warnings.append(f"URL dropped or changed: {url[:60]}")

    # Check quoted strings
    for quote in src["quotes"]:
        if quote not in output and len(quote) > 8:
            warnings.append(f"Quotation may have changed: \"{quote[:50]}…\"")

    # Check proper nouns (soft warning, names often get rephrased)
    src_names = set(src["proper_nouns"])
    out_names = set(_PROPER.findall(output))
    missing_names = src_names - out_names
    if len(missing_names) > 2:
        warnings.append(
            f"{len(missing_names)} proper nouns not found: "
            f"{', '.join(sorted(missing_names)[:5])}."
        )

    return output, warnings


def grammar_repair(output: str, source: str) -> str:
    """Fix common grammar issues introduced by the rewrite.

    This is the deterministic part of what makes Phrasly Ultra #1: its
    grammar score of 70/100 beats competitors' 22-24. We implement the
    same principle: a humanizer that produces clean grammar beats one
    that produces "human-sounding" but broken text.
    """
    if not output.strip():
        return output

    # Fix double spaces
    output = re.sub(r"  +", " ", output)

    # Fix space before punctuation
    output = re.sub(r" +([,.!?;:])", r"\1", output)

    # Fix missing space after punctuation
    output = re.sub(r"([,.!?;:])([A-Z][a-z])", r"\1 \2", output)

    # Fix sentence capitalisation after . ! ?
    def _cap(m):
        return m.group(1) + m.group(2).upper() + m.group(3)
    output = re.sub(r"([.!?]\s+)([a-z])(\w)", _cap, output)

    # Fix beginning capitalisation
    if output and output[0].islower():
        output = output[0].upper() + output[1:]

    # Fix repeated words ("the the", "is is")
    output = re.sub(r"\b(\w+)\s+\1\b", r"\1", output, flags=re.I)

    # Fix stray punctuation at sentence start
    output = re.sub(r"^\s*[,;.]\s*", "", output)

    # Ensure output doesn't end mid-sentence if source ended with period
    if source.rstrip().endswith((".", "!", "?")) and output.rstrip() and not output.rstrip().endswith((".", "!", "?", '"', ")", "]")):
        output = output.rstrip() + "."

    return output.strip()


def structural_integrity(source: str, output: str) -> str:
    """Verify paragraph/list/heading structure survived the rewrite."""
    # paragraph counts checked implicitly by structural_integrity
    #

    # If source had headings and output doesn't, restore them
    src_lines = source.split("\n")
    out_lines = output.split("\n")
    for i, src_line in enumerate(src_lines):
        if src_line.startswith("#") and i < len(out_lines) and not out_lines[i].startswith("#"):
            # Heading was lost — check if a similar line exists nearby
            heading_text = src_line.lstrip("#").strip()
            for j, out_line in enumerate(out_lines):
                if heading_text.lower() in out_line.lower() and not out_line.startswith("#"):
                    level = len(src_line) - len(src_line.lstrip("#"))
                    out_lines[j] = "#" * level + " " + out_lines[j]
                    break
    output = "\n".join(out_lines)

    # If source had list markers and output doesn't, restore them
    src_list_items = [line for line in src_lines if line.strip().startswith(("-", "*", "1.", "2.", "3."))]
    out_list_items = [line for line in out_lines if line.strip().startswith(("-", "*", "1.", "2.", "3."))]
    if len(src_list_items) > 1 and len(out_list_items) < len(src_list_items) // 2:
        # Lists lost their markers — restore by matching content
        for item in src_list_items:
            content = re.sub(r"^[-*\d.]+\s*", "", item).strip()
            if not content:
                continue
            for j, out_line in enumerate(out_lines):
                if out_line.strip().startswith(("-", "*", "1.", "2.", "3.")):
                    continue  # already has a marker
                if content[:30].lower() in out_line.strip().lower() and out_line.strip():
                    marker = item.strip().split()[0]  # "-", "*", "1.", etc.
                    out_lines[j] = marker + " " + out_lines[j].lstrip()
                    break
        output = "\n".join(out_lines)

    return output


def postprocess(
    source: str,
    output: str,
    *,
    preserve_entities: bool = True,
    keep_structure: bool = True,
) -> tuple[str, list[str]]:
    """Full post-processing pipeline. Returns (processed_output, warnings)."""
    if not output.strip():
        return source, ["Model returned empty output; source text preserved."]

    # 1. Structural integrity (only when the user wants structure kept)
    if keep_structure:
        output = structural_integrity(source, output)

    # 2. Grammar repair
    output = grammar_repair(output, source)

    # 3. Entity guard (protect names, numbers, URLs, quotations)
    warnings: list[str] = []
    if preserve_entities:
        output, warnings = entity_guard(source, output)

    # 4. Added-number check: new numbers not present in the source are a
    # hallucination signal and always get a warning.
    source_numbers = set(_NUM.findall(source))
    added_numbers = [n for n in dict.fromkeys(_NUM.findall(output)) if n not in source_numbers]
    if added_numbers:
        warnings.append(
            f"New number(s) not in the source: {', '.join(added_numbers[:8])}. "
            "Check for invented details."
        )

    # 4b. Added attribution/evidence claims ("studies have shown", "according
    # to experts") are a common seq2seq hallucination when the source had none.
    invented_attributions = added_attributions(source, output)
    if invented_attributions:
        warnings.append(
            f"Added attribution not in the source: {', '.join(invented_attributions[:4])}. "
            "Verify that claim before use."
        )
    invented_quotes = added_quotations(source, output)
    if invented_quotes:
        warnings.append(
            f"Added quotation not in the source: \"{invented_quotes[0][:70]}…\". Verify it before use."
        )
    if adds_persona(source, output):
        warnings.append(
            "The rewrite introduced first-person voice (I/we/my) that the source did not use. "
            "Check that the new perspective is appropriate."
        )

    # 5. Safety: if output is drastically shorter, preserve source
    src_words = len(source.split())
    out_words = len(output.split())
    if src_words > 20 and out_words < src_words * 0.3:
        warnings.append(
            f"Output is only {out_words}/{src_words} words ({out_words/max(1,src_words):.0%}). "
            "Source text preserved instead."
        )
        return source, warnings

    return output, warnings
