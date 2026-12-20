"""Humanization uses only the operator's explicitly chosen specialised model."""
from __future__ import annotations

import json

from app.config import CONFIG_DIR
from app.core.chunking import chunk_text
from app.engines.base import HumanizerEngine, ModelNotReady
from app.engines.prompts import HUMANIZE_SYSTEM, humanize_user_prompt
from app.models import manager
from app.models.runtime import pool


class SelectiveHumanizer(HumanizerEngine):
    @property
    def name(self):
        return manager.get_spec("humanizer").name

    def humanize(self, text, options, *, feedback=None, round_index=1, progress=None):
        if not manager.get_spec("humanizer").repo:
            raise ModelNotReady("The specialised humanizer has not been selected.", "Open Models & GPUs and configure its exact repository and 2-bit GGUF filename. No instruction-model or rule fallback was used.")
        parts = []
        for i, chunk in enumerate(chunk_text(text, max_chars=5000)):
            if progress:
                progress({"type": "phase", "phase": "humanizing", "message": f"Selectively editing section {i + 1}"})
            limit = min(2048, max(256, len(chunk.text.split()) * 3))
            if manager.get_spec("humanizer").spec.get("prompt_format") == "humanizer-native":
                # Do NOT prepend a system prompt or extra instructions. This
                # specialised checkpoint was trained on exact completion bytes.
                output = pool.complete("humanizer", native_prompt(chunk.text), max_tokens=limit)
            else:
                output = pool.chat("humanizer", [
                    {"role": "system", "content": HUMANIZE_SYSTEM},
                    {"role": "user", "content": humanize_user_prompt(chunk.text, tone=options.tone, strength=options.strength, context=chunk.context)},
                ], max_tokens=limit, temperature=options.temperature)
            source = text[chunk.start:chunk.end]
            parts.append(source[:len(source)-len(source.lstrip())] + output + source[len(source.rstrip()):])
        return "".join(parts)


def native_prompt(text: str) -> str:
    profile = json.loads((CONFIG_DIR / "humanizer_prompt.json").read_text(encoding="utf-8"))
    return profile["instr"] + "\n\n" + text.strip() + profile["sep"]
