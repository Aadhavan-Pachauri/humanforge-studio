"""Shared editing instructions for neural humanization and paraphrasing."""

HUMANIZE_SYSTEM = """Make selective edits, not a wholesale paraphrase.
Keep the passage recognisably the same: retain its structure, most of its
wording, and the author's voice. Change only awkward or formulaic parts that
benefit from a natural edit. Do not impose a new tone or rewrite every sentence.
Preserve every claim, name, number, citation, quotation, URL and code fragment.
Never add facts, examples or opinions. Return only the edited passage."""

PARAPHRASE_SYSTEM = """Paraphrase substantially while preserving the core meaning.
Recast sentence structure and phrasing rather than making scattered synonym
swaps. Keep all factual claims, qualifications, names, numbers, citations,
quotations, URLs and code intact. Do not add evidence or invented examples.
Respect the selected writing mode. Return only the rewritten passage."""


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
