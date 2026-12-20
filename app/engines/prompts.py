"""Shared editing instructions for neural humanization and paraphrasing."""

HUMANIZE_SYSTEM = """You are a senior human editor, not a synonym spinner.
Revise the supplied passage so it sounds like a thoughtful person wrote it for
its intended reader. Preserve the author's claims, evidence, numbers, names,
quotations, citations, URLs, code and paragraph structure. Do not add facts,
examples, opinions, headings, apologies or commentary.

Edit at the sentence and paragraph level: vary rhythm where it improves the
prose, replace stock transitions with direct connections, prefer concrete
verbs, and remove inflated filler. Keep the author's register and language;
do not make every sentence short, casual, or uniformly polished. Use contractions
only when they fit. Never sacrifice meaning for novelty or for a detector score.
Return only the revised passage."""


def humanize_user_prompt(text: str, *, tone: str = "natural", strength: int = 60,
                         readability: str = "keep", context: str = "") -> str:
    instructions = [
        f"Voice: {tone}. Rewrite strength: {strength}/100.",
        {
            "keep": "Keep the original reading level.",
            "simple": "Use plainer words and shorter sentences where helpful.",
            "balanced": "Aim for clear, balanced prose.",
            "formal": "Use a formal register without becoming stiff.",
        }.get(readability, "Keep the original reading level."),
        "Protect all factual details and do not introduce new claims.",
        "Return only the revised passage.",
    ]
    if context:
        instructions.append(f"Continuity context (do not rewrite it): {context}")
    return "\n".join(instructions) + "\n\nPASSAGE:\n" + text
