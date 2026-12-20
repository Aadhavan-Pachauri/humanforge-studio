"""12B Q4 generative rewriter (the GAN's generator)."""

from __future__ import annotations

import re
import threading

from app.core import settings_store
from app.core.chunking import chunk_text, join_chunks
from app.core.meaning import score_meaning
from app.schemas import HumanizeOptions

from .base import HumanizerEngine, ProgressFn
from .neural_common import CausalLMHandle, generate_chat, load_causal_lm
from .prompts import HUMANIZE_SYSTEM, humanize_user_prompt


def _strip_wrapper(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:\w+)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^(?:here is|here's) (?:the )?(?:rewritten|revised|humanized) (?:text|version):?\s*", "", text, flags=re.I)
    return text.strip()


class NeuralHumanizer(HumanizerEngine):
    name = "12B-Q4 humanizer"

    def __init__(self) -> None:
        self._handle: CausalLMHandle | None = None
        self._lock = threading.Lock()

    def _load(self) -> CausalLMHandle:
        with self._lock:
            if self._handle is None:
                self._handle = load_causal_lm("humanizer", gpu_index=0)
            return self._handle

    def humanize(
        self,
        text: str,
        options: HumanizeOptions,
        *,
        feedback: list[dict] | None = None,
        round_index: int = 1,
        progress: ProgressFn | None = None,
    ) -> str:
        handle = self._load()
        max_chars = int(settings_store.get_value("generation.chunk_chars", 6000))
        chunks = chunk_text(text, max_chars=max_chars)
        if not chunks:
            return text
        out: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            if progress:
                progress(
                    {
                        "type": "phase",
                        "phase": "humanizing",
                        "message": f"Chunk {i}/{len(chunks)} -> 12B humanizer",
                        "done": i - 1,
                        "total": len(chunks),
                    }
                )
            messages = self._messages(chunk.text, chunk.context, options, feedback, round_index)
            words = len(chunk.text.split())
            max_new = options.max_new_tokens or min(2048, max(160, int(words * 1.8) + 64))
            candidate = generate_chat(
                handle,
                messages,
                max_new_tokens=max_new,
                temperature=options.temperature,
                top_p=options.top_p,
                repetition_penalty=options.repetition_penalty,
            )
            candidate = _strip_wrapper(candidate)
            # Local meaning guard: never let one chunk drift off the source.
            if candidate and score_meaning(chunk.text, candidate).score >= 0.5:
                out.append(candidate)
            else:
                out.append(chunk.text)
        return join_chunks(out)

    @staticmethod
    def _messages(
        text: str,
        context: str,
        options: HumanizeOptions,
        feedback: list[dict] | None,
        round_index: int,
    ) -> list[dict]:
        prompt = humanize_user_prompt(
            text, tone=options.tone, strength=options.strength,
            readability=options.readability, context=context,
        )
        flagged = [f.get("text", "") for f in (feedback or []) if f.get("text")]
        if flagged and round_index > 1:
            prompt += (
                "\n\nThe following passages need particular attention because their rhythm "
                "or wording feels mechanical. Preserve their claims:\n- " + "\n- ".join(flagged[:6])
            )
        return [
            {"role": "system", "content": HUMANIZE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
