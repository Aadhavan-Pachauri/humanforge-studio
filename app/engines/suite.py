"""Full local writing-tool suite inspired by QuillBot-class products.

Every tool runs locally. Neural models enhance paraphrasing/grader writing when
available, but each tool has a transparent local engine so the app is complete
without downloads.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from dataclasses import dataclass

from app.core.chunking import split_sentences
from app.schemas import HumanizeOptions

MODES: dict[str, dict] = {
    "academic": {"label": "Academic", "strength": 65, "temperature": 0.6, "desc": "Recast the passage in a technical, scholarly register without changing evidence."},
    "custom": {"label": "Custom", "strength": 65, "temperature": 0.7, "desc": "Follow the user's custom writing instructions while preserving claims."},
    "standard": {"label": "Standard", "strength": 55, "temperature": 0.7, "desc": "Balanced paraphrases that keep your meaning intact."},
    "fluency": {"label": "Fluency", "strength": 45, "temperature": 0.55, "desc": "Prioritises smooth, natural flow."},
    "formal": {"label": "Formal", "strength": 60, "temperature": 0.5, "desc": "Polished academic and professional tone."},
    "simple": {"label": "Simple", "strength": 70, "temperature": 0.6, "desc": "Plain words and shorter sentences."},
    "creative": {"label": "Creative", "strength": 85, "temperature": 0.95, "desc": "Bolder restructuring and vocabulary."},
    "expand": {"label": "Expand", "strength": 65, "temperature": 0.75, "desc": "Adds connecting detail without inventing facts."},
    "shorten": {"label": "Shorten", "strength": 75, "temperature": 0.5, "desc": "Compresses while preserving key points."},
}

_SYNONYMS = {
    "important": ["key", "central", "significant"], "big": ["large", "substantial"], "small": ["compact", "modest"],
    "help": ["support", "assist"], "helps": ["supports", "assists"], "use": ["apply", "work with"], "uses": ["applies", "works with"],
    "make": ["create", "produce"], "makes": ["creates", "produces"], "good": ["strong", "effective", "solid"],
    "bad": ["poor", "weak"], "fast": ["quick", "rapid"], "many": ["numerous", "a great deal of"],
    "show": ["demonstrate", "reveal"], "shows": ["demonstrates", "reveals"], "change": ["shift", "adjust"],
    "changes": ["shifts", "adjusts"], "people": ["individuals", "readers"], "thing": ["factor", "element"],
    "things": ["factors", "elements"], "need": ["require", "call for"], "needs": ["requires", "calls for"],
    "also": ["as well", "in addition"], "however": ["yet", "even so"], "therefore": ["as a result", "so"],
    "really": ["genuinely", "truly"], "very": ["highly", "remarkably"], "get": ["obtain", "gain"],
    "gets": ["obtains", "gains"], "start": ["begin"], "starts": ["begins"], "end": ["conclude", "finish"],
    "robust": ["solid", "sturdy"], "paradigm": ["framework", "model"], "landscape": ["field", "scene"],
    "solutions": ["approaches", "answers"], "leverage": ["harness", "draw on"], "leverages": ["harnesses", "draws on"],
    "foster": ["encourage", "support"], "seamless": ["smooth", "effortless"], "tapestry": ["weave", "mix"],
    "cutting-edge": ["advanced", "state-of-the-art"], "ever-evolving": ["constantly changing", "moving"],
    "synergy": ["combination", "teamwork"],
}

def _seeded_rng(text: str, mode: str, seed: int) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{text}|{mode}|{seed}".encode()).hexdigest()[:12], 16))

def _replace_synonyms(text: str, rng: random.Random, amount: float, formal: bool = False) -> str:
    def repl(m: re.Match) -> str:
        word = m.group(0)
        options = _SYNONYMS.get(word.lower())
        if not options or rng.random() > amount:
            return word
        choice = options[rng.randrange(len(options))]
        return choice.capitalize() if word[:1].isupper() else choice
    return re.sub(r"\b[A-Za-z'-]+\b", repl, text)

def _contract(text: str, formal: bool) -> str:
    if formal:
        return text
    pairs = [(r"\bit is\b", "it's"), (r"\bdo not\b", "don't"), (r"\bdoes not\b", "doesn't"), (r"\bcannot\b", "can't"), (r"\bwill not\b", "won't"), (r"\bis not\b", "isn't"), (r"\bare not\b", "aren't"), (r"\byou are\b", "you're"), (r"\bwe are\b", "we're"), (r"\bthey are\b", "they're")]
    out = text
    for pat, rep in pairs:
        out = re.sub(pat, lambda m, r=rep: r.capitalize() if m.group(0)[:1].isupper() else r, out, flags=re.I)
    return out

def _shorten(text: str) -> str:
    drop = [r"\bjust\b", r"\breally\b", r"\bvery\b", r"\bactually\b", r"\bbasically\b", r"\bin order to\b"]
    out = text
    for p in drop:
        out = re.sub(p, "", out, flags=re.I)
    clauses = re.split(r"(?<=[.!?])\s+", out)
    cleaned = []
    for c in clauses:
        c = re.sub(r"\s+", " ", c).strip()
        if len(c.split()) <= 45 or "," not in c:
            cleaned.append(c)
        else:
            parts = [p.strip() for p in c.split(",") if p.strip()]
            keep = parts[:2] if parts else [c]
            joined = ", ".join(keep)
            if not joined.endswith((".", "!", "?")):
                joined += "."
            cleaned.append(joined)
    return " ".join(cleaned)

def _expand(text: str, rng: random.Random, formal: bool) -> str:
    connectors = ["That matters because the details connect to the wider argument. ", "In practice, the point is easier to see when the context is kept in view. ", "The implication is straightforward. "]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return text
    idx = rng.randrange(len(sentences))
    insert = connectors[rng.randrange(len(connectors))]
    if formal:
        insert = "This point matters because it connects directly to the wider argument. "
    sentences.insert(idx + 1, insert.strip())
    return " ".join(sentences)

@dataclass
class GrammarIssue:
    start: int
    end: int
    text: str
    issue: str
    category: str
    suggestion: str
    explanation: str

_COMMON_MISSPELLINGS = {
    "teh": "the", "recieve": "receive", "seperate": "separate", "occured": "occurred", "accomodate": "accommodate",
    "enviroment": "environment", "goverment": "government", "definately": "definitely", "neccessary": "necessary",
    "writting": "writing", "readible": "readable", "untill": "until", "wich": "which", "adress": "address",
    "independant": "independent", "existance": "existence", "occurence": "occurrence", "publich": "publish",
}

def grammar_check(text: str) -> dict:
    issues: list[GrammarIssue] = []
    def add(m, issue, category, suggestion, explanation):
        issues.append(GrammarIssue(m.start(), m.end(), m.group(0), issue, category, suggestion, explanation))

    for m in re.finditer(r"\b(\w+)(?:\s+)\1\b", text, flags=re.I):
        add(m, "Repeated word", "Clarity", m.group(1), "The same word appears twice in a row.")
    for m in re.finditer(r"\b(a|an)\s+([A-Za-z]+)", text):
        word = m.group(2)
        needs_an = bool(re.match(r"[aeiouAEIOU]", word))
        art = m.group(1).lower()
        if (needs_an and art == "a") or ((not needs_an) and art == "an"):
            sug = "an" if needs_an else "a"
            if m.group(1)[:1].isupper():
                sug = sug.capitalize()
            issues.append(GrammarIssue(m.start(1), m.end(1), m.group(1), "Incorrect article", "Grammar", sug, "Choose 'a' before consonant sounds and 'an' before vowel sounds."))
    for m in re.finditer(r"\b\w+\b", text):
        w = m.group(0).lower()
        if w in _COMMON_MISSPELLINGS:
            sug = _COMMON_MISSPELLINGS[w]
            if m.group(0)[:1].isupper():
                sug = sug.capitalize()
            add(m, "Possible spelling error", "Spelling", sug, "This looks like a common misspelling.")
    for m in re.finditer(r"\s{2,}", text):
        add(m, "Extra whitespace", "Punctuation", " ", "Use a single space between words.")
    for m in re.finditer(r"\s+([,.!?;:])", text):
        add(m, "Space before punctuation", "Punctuation", m.group(1), "Punctuation normally follows the previous word directly.")
    for m in re.finditer(r"([,.!?;:])([A-Za-z])", text):
        add(m, "Missing space after punctuation", "Punctuation", f"{m.group(1)} {m.group(2)}", "Add a space after sentence punctuation.")
    # Sentence capitalisation
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)]
    for s in starts:
        m = re.search(r"\s*([a-z])", text[s:])
        if m and m.start(1) + s < len(text):
            pos = s + m.start(1)
            ch = text[pos]
            issues.append(GrammarIssue(pos, pos + 1, ch, "Sentence should start with a capital", "Capitalisation", ch.upper(), "Sentences begin with a capital letter."))
    for m in re.finditer(r"\bi\b(?!\w)", text):
        add(m, "Capitalise 'I'", "Capitalisation", "I", "The pronoun I is always capitalised.")
    for m in re.finditer(r"\b(i|we|you|they|he|she|it)\s+(is)\b", text, flags=re.I):
        if m.group(1).lower() in {"we", "you", "they"}:
            add(m, "Subject–verb agreement", "Grammar", f"{m.group(1)} are", "Plural subjects take 'are'.")
    issues.sort(key=lambda x: x.start)
    corrected = apply_grammar_fixes(text, issues) if issues else text
    score = max(0, 100 - len(issues) * 4 - len([i for i in issues if i.category == "Spelling"]) * 2)
    return {
        "score": score,
        "issues": [vars(i) for i in issues],
        "corrected": corrected,
        "summary": Counter(i.category for i in issues),
        "stats": {"words": len(text.split()), "issues": len(issues)},
    }

def apply_grammar_fixes(text: str, issues: list) -> str:
    rows = []
    for i in issues:
        if isinstance(i, dict):
            rows.append((i["start"], i["end"], i["suggestion"]))
        else:
            rows.append((i.start, i.end, i.suggestion))
    out = text
    for s, e, sug in sorted(rows, reverse=True):
        out = out[:s] + sug + out[e:]
    return out

def summarize_text(text: str, level: str = "medium") -> dict:
    bounds = split_sentences(text)
    sentences = [text[s:e].strip() for s, e in bounds if text[s:e].strip()]
    if not sentences:
        return {"summary": "", "bullets": [], "sentences": [], "stats": {}}
    counts: Counter[str] = Counter()
    tokenized = []
    stop = set("the a an and or but if then else of at by for with about into through after over between out against during without before under around among is are was were be been being have has had will would shall should can could may might must do does did this that these those i you he she it we they to in on for with as by".split())
    for sent in sentences:
        toks = [w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", sent) if w.lower() not in stop and len(w) > 2]
        tokenized.append(toks)
        counts.update(toks)
    maxf = max(counts.values()) if counts else 1
    scored = []
    for idx, (sent, toks) in enumerate(zip(sentences, tokenized, strict=False)):
        score = sum(counts[t] / maxf for t in toks) / max(1, len(toks))
        if idx == 0:
            score *= 1.35
        if sent.endswith("?"):
            score *= 0.8
        scored.append((idx, sent, score))
    ratios = {"short": 0.25, "medium": 0.45, "long": 0.65}
    ratio = ratios.get(level, 0.45)
    keep_n = max(1, min(len(sentences), math.ceil(len(sentences) * ratio)))
    chosen = sorted(sorted(scored, key=lambda x: -x[2])[:keep_n], key=lambda x: x[0])
    chosen_idx = {c[0] for c in chosen}
    summary = " ".join(c[1] for c in chosen)
    bullets = [c[1] for c in chosen]
    keywords = [w for w, _ in counts.most_common(12)]
    return {
        "summary": summary,
        "bullets": bullets,
        "sentences": [{"index": idx, "text": sent, "score": round(score, 4), "selected": idx in chosen_idx} for idx, sent, score in scored],
        "keywords": keywords,
        "stats": {"original_sentences": len(sentences), "summary_sentences": len(chosen), "compression": round(len(chosen) / max(1, len(sentences)), 3)},
    }

def cleanup_spacing(text: str) -> str:
    """Repair the spacing/punctuation glitches naive rewrites usually leave."""
    out_paras: list[str] = []
    for para in text.split("\n"):
        p = re.sub(r"[ \t]+", " ", para)
        p = re.sub(r"\s+([,.!?;:])", r"\1", p)
        p = re.sub(r"^\s*[,;]\s*", "", p)
        p = re.sub(r"([.!?])([A-Z][a-z])", r"\1 \2", p)
        p = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), p)
        if p.strip() and p.strip()[0].islower():
            p = p.strip()[0].upper() + p.strip()[1:]
        p = re.sub(r"\s+([.!?])", r"\1", p)
        out_paras.append(p.strip())
    from .mock import dedup_starters

    return dedup_starters("\n".join(out_paras).strip())


def paraphrase_local(text: str, mode: str = "standard", strength: int | None = None, seed: int = 7) -> dict:
    """Mode-aware paraphrase built on the sentence-level demo engine.

    The engine protects entities/code, rewrites whole sentences, applies
    contractions and structural variance, then spacing is repaired — so the
    output reads as edited prose, not swapped tokens.
    """
    from .mock import HeuristicHumanizer

    cfg = MODES.get(mode, MODES["standard"])
    effective_strength = cfg["strength"] if strength is None else strength
    tone_map = {
        "standard": "natural", "fluency": "natural", "formal": "professional",
        "simple": "casual", "creative": "storytelling", "expand": "natural", "shorten": "professional",
    }
    readability_map = {
        "standard": "keep", "fluency": "keep", "formal": "formal",
        "simple": "simple", "creative": "keep", "expand": "keep", "shorten": "balanced",
    }
    options = HumanizeOptions(
        tone=tone_map.get(mode, "natural"),
        strength=effective_strength,
        readability=readability_map.get(mode, "keep"),
        preserve_entities=True,
        keep_structure=True,
        temperature=cfg["temperature"],
        seed=seed,
    )
    output = HeuristicHumanizer().humanize(text, options, round_index=1)
    rng = _seeded_rng(text, mode, seed)
    if mode == "expand":
        output = _expand(output, rng, formal=False)
    elif mode == "shorten":
        output = _shorten(output)
    output = cleanup_spacing(output)
    if len(output.split()) < len(text.split()) * 0.4:
        output = cleanup_spacing(text)
    original_words = re.findall(r"\w+", text.lower())
    output_words = re.findall(r"\w+", output.lower())
    changed = len(set(original_words) ^ set(output_words))
    return {
        "output": output,
        "mode": mode,
        "mode_label": cfg["label"],
        "strength": effective_strength,
        "word_change_estimate": changed,
        "stats": {"input_words": len(original_words), "output_words": len(output_words)},
        "engine": "local-sentence-engine",
    }

def _topic_keywords(topic: str, extra: str = "") -> list[str]:
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", topic + " " + extra)]
    stop = set("write about essay the a an and or for with this that from into about topic please create article paragraph school college student".split())
    seen = []
    for w in words:
        if w not in stop and w not in seen:
            seen.append(w)
    return seen[:10] or ["the topic"]

def write_article(topic: str, tone: str = "natural", length: str = "medium", seed: int = 7) -> dict:
    rng = _seeded_rng(topic + tone + length, "writer", seed)
    keys = _topic_keywords(topic)
    main = " ".join(keys[:3])
    details = keys[3:6] or keys[:2]
    intro_variants = [
        f"{topic.strip().capitalize()} deserves attention because {main} shape how people experience it every day.",
        f"At first glance, {topic.strip().lower()} may look straightforward. Closer inspection shows a more interesting story.",
        f"There is a quiet logic behind {topic.strip().lower()}: small choices around {main} add up to meaningful outcomes.",
    ]
    body_variants = [
        f"The starting point is context. When {details[0]} enters the picture, the conversation becomes concrete very quickly. Clear examples help because they turn an abstract idea into something a reader can test against ordinary experience.",
        f"One useful way to think about it is through cause and effect. A change in {details[0]} rarely stays isolated; it influences behaviour, expectations and the next decision in the chain.",
        f"Evidence matters here. The strongest arguments connect {main} to observable results rather than relying on slogans or-certainty.",
    ]
    closing_variants = [
        f"The practical lesson is modest but durable: pay attention to {main}, ask better questions, and let evidence revise the first impression.",
        f"Seen clearly, {topic.strip().lower()} is less about having a perfect answer and more about building a reliable way to think.",
        f"In the end, progress comes from treating {main} seriously and improving one decision at a time.",
    ]
    tone = tone.lower()
    if tone == "academic":
        intro_variants = [f"This essay examines {topic.strip().lower()} through the lens of {main}, arguing that careful analysis produces a clearer understanding than surface impression."]
    if tone == "casual":
        intro_variants = [f"Here is the thing about {topic.strip().lower()}: it looks simple until you actually pay attention to {main}."]
    sections = [
        {"heading": "Introduction", "text": intro_variants[rng.randrange(len(intro_variants))]},
        {"heading": "Analysis", "text": body_variants[rng.randrange(len(body_variants))]},
        {"heading": "Implications", "text": f"A serious treatment also has to admit limits. {details[-1].capitalize()} matters, but no single factor explains the whole picture. That restraint makes the argument stronger, not weaker."},
        {"heading": "Conclusion", "text": closing_variants[rng.randrange(len(closing_variants))]},
    ]
    if length == "short":
        sections = [sections[0], sections[-1]]
    elif length == "long":
        sections.insert(2, {"heading": "Counterpoints", "text": "A fair reading should also consider the objection that context changes from place to place. That objection is useful: it reminds us to state assumptions plainly and avoid claiming more than the evidence supports."})
    text = "\n\n".join(f"{s['heading']}\n{s['text']}" for s in sections)
    return {"title": topic.strip().capitalize()[:90], "text": text, "sections": sections, "keywords": keys, "words": len(text.split())}

def _shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i:i+n]) for i in range(max(0, len(words)-n+1))}

def plagiarism_check(text: str, sources: list[dict] | None = None, corpus: list[dict] | None = None) -> dict:
    all_sources = list(sources or []) + list(corpus or [])
    target_shingles = _shingles(text)
    if not target_shingles:
        return {"overall": 0.0, "matches": [], "sources": []}
    results = []
    matches = []
    sentences = [text[s:e].strip() for s, e in split_sentences(text) if text[s:e].strip()]
    for src in all_sources:
        src_text = src.get("text", "")
        src_shingles = _shingles(src_text)
        if not src_shingles:
            continue
        overlap = len(target_shingles & src_shingles)
        score = overlap / len(target_shingles) * 100
        results.append({"title": src.get("title", "Untitled source"), "url": src.get("url", ""), "score": round(score, 2), "matched_shingles": overlap})
        src_low = src_text.lower()
        for sent in sentences:
            words = re.findall(r"[a-z0-9']+", sent.lower())
            if len(words) >= 6:
                phrase = " ".join(words[:8])
                idx = src_low.find(phrase)
                if idx >= 0:
                    matches.append({"sentence": sent, "source": src.get("title", "Untitled source"), "offset": idx, "confidence": 0.92})
    overall = max([r["score"] for r in results], default=0.0)
    # sentence phrases add evidence beyond exact 5-grams
    if matches:
        overall = max(overall, min(100.0, len(matches) / max(1, len(sentences)) * 100))
    results.sort(key=lambda r: -r["score"])
    return {"overall": round(overall, 2), "matches": matches[:20], "sources": results}

def _initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0][0].upper() + "."
    return " ".join(p[0].upper() + "." for p in parts[:-1]) + f" {parts[-1].title()}"

def format_citation(data: dict) -> dict:
    authors = data.get("authors") or []
    if isinstance(authors, str):
        authors = [a.strip() for a in re.split(r",| and ", authors) if a.strip()]
    year = str(data.get("year") or "n.d.").strip()
    title = str(data.get("title") or "Untitled").strip().rstrip(".")
    source = str(data.get("source") or "").strip()
    doi = str(data.get("doi") or data.get("url") or data.get("doi_or_url") or "").strip()
    style = str(data.get("style") or "APA").upper()
    author_text = ", ".join(authors)
    if not authors:
        author_text = "Unknown author"
    if style == "APA":
        formatted_authors = ", ".join(_initials(a) for a in authors) if authors else author_text
        result = f"{formatted_authors} ({year}). {title}." + (f" {source}." if source else "") + (f" https://doi.org/{doi}" if doi and not doi.startswith("http") else (f" {doi}" if doi else ""))
    elif style == "MLA":
        formatted_authors = author_text
        result = f"{formatted_authors}. \"{title}.\" {source}, {year}." if source else f"{formatted_authors}. \"{title}.\" {year}."
        if doi:
            result += f" {doi}."
    elif style == "CHICAGO":
        result = f"{author_text}. {year}. \"{title}.\"" + (f" {source}." if source else "") + (f" {doi}." if doi else "")
    elif style == "IEEE":
        formatted_authors = ", ".join(_initials(a) for a in authors) if authors else author_text
        result = f"[{data.get('number') or 1}] {formatted_authors}, \"{title},\" {source}, {year}." if source else f"[{data.get('number') or 1}] {formatted_authors}, \"{title},\" {year}."
        if doi:
            result += f" [Online]. Available: {doi if doi.startswith('http') else 'https://doi.org/' + doi}"
    elif style == "VANCOUVER":
        formatted_authors = ", ".join((a.split()[-1][:1].upper() + ". " + a.split()[-1].title()) if a.split() else a for a in authors) if authors else author_text
        result = f"{formatted_authors}. {title}. {source}. {year}." if source else f"{formatted_authors}. {title}. {year}."
    else:
        result = f"{author_text} ({year}). {title}. {source}."
    return {"style": style, "citation": result, "data": data}

_DICTIONARIES: dict[tuple[str, str], dict[str, str]] = {
    ("en", "es"): {"the": "el", "a": "un", "and": "y", "is": "es", "are": "son", "this": "esto", "that": "eso", "hello": "hola", "thank": "gracias", "you": "tú", "we": "nosotros", "people": "personas", "water": "agua", "book": "libro", "student": "estudiante", "teacher": "profesor", "school": "escuela", "good": "bueno", "today": "hoy"},
    ("en", "fr"): {"the": "le", "a": "un", "and": "et", "is": "est", "are": "sont", "this": "ceci", "hello": "bonjour", "thank": "merci", "you": "vous", "we": "nous", "people": "personnes", "water": "eau", "book": "livre", "student": "étudiant", "teacher": "professeur", "school": "école", "good": "bon", "today": "aujourd'hui"},
    ("en", "de"): {"the": "das", "a": "ein", "and": "und", "is": "ist", "are": "sind", "this": "das", "hello": "hallo", "thank": "danke", "you": "Sie", "we": "wir", "people": "Menschen", "water": "Wasser", "book": "Buch", "student": "Student", "teacher": "Lehrer", "school": "Schule", "good": "gut", "today": "heute"},
}
_REVERSE = {pair: {v.lower(): k for k, v in d.items()} for pair, d in _DICTIONARIES.items()}

def translate_local(text: str, source: str = "en", target: str = "es") -> dict:
    dictionary = _DICTIONARIES.get((source, target))
    if dictionary is None and (target, source) in _DICTIONARIES:
        dictionary = _REVERSE.get((target, source), {})
    if dictionary is None:
        return {"translation": text, "source": source, "target": target, "coverage": 0.0, "note": "Local dictionary is available for English, Spanish, French and German pairs. Other pairs need the neural translation model."}
    hits = 0
    total = 0
    def repl(m: re.Match) -> str:
        nonlocal hits, total
        word = m.group(0)
        total += 1
        translated = dictionary.get(word.lower())
        if translated:
            hits += 1
            return translated.capitalize() if word[:1].isupper() else translated
        return word
    translated_text = re.sub(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", repl, text)
    return {"translation": translated_text, "source": source, "target": target, "coverage": round(hits / max(1, total), 3), "note": "Local dictionary translation. Install neural models for full-document translation."}
