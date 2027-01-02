"""Research-backed AI-typical vocabulary and plain human alternatives.

Sources for the word list:
  * Kobak et al. (2024) "Delving into ChatGPT usage in academic writing" —
    excess frequency of words like delve, tapestry, meticulous, commendable,
    intricate, pivotal, paramount, foster, leverage, showcase, underscore,
    intricate, myriad, realm, interplay, intricate...
  * Liang et al. (2023) "GPT detectors are biased against non-native English
    writers" and Juzek & Ward (2025) — inflated/formal vocabulary typical of
    LLM output (utilize, facilitate, comprehensive, holistic, seamless, robust,
    streamline, cutting-edge, game-changer, empower, unlock, embark, testament).
  * Our RAID sample frequency analysis (240 AI vs 240 human documents):
    AI-overused words include explores, delves, leverages, efficiency,
    effectiveness, demonstrate, significantly, optimization, applications,
    computational, proposed, novel, various, provides.

Each pattern is grammar-safe (verb forms handled explicitly) and replacements
are everyday alternatives. ``replace_ai_words`` preserves capitalisation.
"""

from __future__ import annotations

import re

# (pattern, replacement) — lower-case patterns, applied case-insensitively.
AI_WORD_REPLACEMENTS: list[tuple[str, str]] = [
    # delve family
    (r"delves into", "digs into"), (r"delve into", "dig into"),
    (r"delving into", "digging into"), (r"delved into", "dug into"),
    (r"delves", "digs"), (r"delve", "dig"), (r"delving", "digging"), (r"delved", "dug"),
    # tapestry / myriad / plethora
    (r"rich tapestry of", "mix of"), (r"tapestry of", "mix of"), (r"tapestry", "mix"),
    (r"myriad of", "many"), (r"myriad", "many"),
    (r"plethora of", "plenty of"), (r"plethora", "plenty"),
    # adjectives
    (r"meticulously", "carefully"), (r"meticulous", "careful"),
    (r"commendable", "impressive"), (r"intricacies", "details"), (r"intricate", "complex"),
    (r"pivotal", "key"), (r"paramount", "most important"), (r"vibrant", "lively"),
    (r"robust", "strong"), (r"comprehensive", "complete"), (r"holistic", "whole"),
    (r"unparalleled", "unmatched"), (r"multifaceted", "varied"), (r"nuanced", "subtle"),
    (r"cutting-edge", "new"), (r"game[- ]changer", "big deal"), (r"seamless", "smooth"),
    (r"novel", "new"), (r"various", "different"), (r"additional", "more"),
    # verbs
    (r"fostering", "building"), (r"fostered", "built"), (r"fosters", "builds"), (r"foster", "build"),
    (r"leveraging", "using"), (r"leveraged", "used"), (r"leverages", "uses"), (r"leverage", "use"),
    (r"showcasing", "showing"), (r"showcased", "showed"), (r"showcases", "shows"), (r"showcase", "show"),
    (r"underscoring", "highlighting"), (r"underscored", "highlighted"), (r"underscores", "highlights"), (r"underscore", "highlight"),
    (r"streamlining", "simplifying"), (r"streamlined", "simplified"), (r"streamlines", "simplifies"), (r"streamline", "simplify"),
    (r"facilitating", "helping"), (r"facilitated", "helped"), (r"facilitates", "helps"), (r"facilitate", "help"),
    (r"empowering", "helping"), (r"empowered", "helped"), (r"empowers", "helps"), (r"empower", "help"),
    (r"unlocking", "opening"), (r"unlocked", "opened"), (r"unlocks", "opens"), (r"unlock", "open"),
    (r"transforming", "changing"), (r"transformed", "changed"), (r"transforms", "changes"), (r"transform", "change"),
    (r"elevating", "raising"), (r"elevated", "raised"), (r"elevates", "raises"), (r"elevate", "raise"),
    (r"embarking on", "starting"), (r"embarked on", "started"), (r"embarks on", "starts"), (r"embark on", "start"),
    (r"utilizing", "using"), (r"utilized", "used"), (r"utilizes", "uses"), (r"utilize", "use"),
    (r"utilising", "using"), (r"utilised", "used"), (r"utilises", "uses"), (r"utilise", "use"),
    (r"harnessing", "using"), (r"harnessed", "used"), (r"harnesses", "uses"), (r"harness", "use"),
    (r"illuminating", "explaining"), (r"illuminated", "explained"), (r"illuminates", "explains"), (r"illuminate", "explain"),
    (r"bolstering", "boosting"), (r"bolstered", "boosted"), (r"bolsters", "boosts"), (r"bolster", "boost"),
    (r"unveiling", "revealing"), (r"unveiled", "revealed"), (r"unveils", "reveals"), (r"unveil", "reveal"),
    (r"endeavouring", "trying"), (r"endeavoring", "trying"), (r"endeavoured", "tried"), (r"endeavored", "tried"),
    (r"endeavours", "tries"), (r"endeavors", "tries"), (r"endeavour", "try"), (r"endeavor", "try"),
    (r"explores", "looks at"), (r"explored", "looked at"), (r"exploring", "looking at"), (r"explore", "look at"),
    (r"demonstrating", "showing"), (r"demonstrated", "showed"), (r"demonstrates", "shows"), (r"demonstrate", "show"),
    (r"presents", "shows"), (r"presented", "showed"), (r"presenting", "showing"),
    # nouns / adverbs
    (r"testament", "proof"), (r"adept", "skilled"), (r"interplay", "link"),
    (r"landscape", "field"), (r"realm", "area"), (r"significantly", "much"),
    (r"efficiency", "speed"), (r"effectiveness", "impact"), (r"numerous", "many"),
    (r"individuals", "people"), (r"assistance", "help"),
]
_COMPILED = [(re.compile(r"\b(?:" + p + r")\b", re.I), r) for p, r in AI_WORD_REPLACEMENTS]

# Base forms counted as AI-typical words when auditing text (not exhaustive).
AI_TYPICAL_WORDS = sorted({
    "delve", "delves", "delving", "tapestry", "meticulous", "meticulously", "commendable",
    "intricate", "intricacies", "pivotal", "paramount", "foster", "fosters", "fostering",
    "leverage", "leverages", "leveraging", "showcase", "showcases", "showcasing",
    "underscore", "underscores", "underscoring", "vibrant", "landscape", "realm", "navigate",
    "navigates", "navigating", "robust", "streamline", "streamlines", "comprehensive",
    "holistic", "unparalleled", "multifaceted", "nuanced", "facilitate", "facilitates",
    "empower", "empowers", "unlock", "unlocks", "transform", "transforms", "elevate",
    "embark", "testament", "adept", "interplay", "cutting-edge", "seamless", "seamlessly",
    "game-changer", "myriad", "plethora", "utilize", "utilizes", "utilizing", "harness",
    "harnessing", "illuminate", "bolster", "unveil", "endeavor", "explores", "explored",
    "demonstrate", "demonstrates", "significantly", "efficiency", "effectiveness",
    "optimization", "applications", "computational", "proposed", "novel", "various",
})
_AI_WORD_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in AI_TYPICAL_WORDS) + r")\b", re.I)


def _preserve_case(original: str, replacement: str) -> str:
    if not original or not replacement:
        return replacement
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def replace_ai_words(text: str) -> str:
    """Swap AI-typical vocabulary for plain human alternatives."""
    value = str(text or "")
    for pattern, replacement in _COMPILED:
        value = pattern.sub(lambda m, rep=replacement: _preserve_case(m.group(0), rep), value)
    return value


def find_ai_words(text: str) -> list[str]:
    """Return AI-typical words present in text (lower-case, unique, in order)."""
    seen: list[str] = []
    for match in _AI_WORD_RE.finditer(str(text or "")):
        word = match.group(1).lower()
        if word not in seen:
            seen.append(word)
    return seen


def ai_word_ratio(text: str) -> float:
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", str(text or ""))
    if not words:
        return 0.0
    return len(find_ai_words(text)) / len(words)


STYLE_INSTRUCTION_SUFFIX = (
    'Use plain, everyday human word choices; avoid AI-sounding words such as "delve", '
    '"leverage", "tapestry" and "furthermore".'
)


def style_prompt_prefix(control_percent: int) -> str:
    """Training/inference prompt prefix for the style-conditioned SFT model.

    Must match scripts/build_style_sft_dataset.py and
    Seq2SeqHumanizer._input_text for style_conditioned checkpoints.
    """
    phrase = "rewrite whole sentences" if int(control_percent) >= 100 else "restructure as needed"
    return (
        f"Rewrite this text changing about {int(control_percent)}% of its words ({phrase}): "
        f"{STYLE_INSTRUCTION_SUFFIX}\n"
    )
