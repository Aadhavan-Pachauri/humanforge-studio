"""Configurable OpenAI-compatible text model for the shared humanizer."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from app.core.chunking import chunk_text
from app.engines.base import HumanizerEngine, ModelNotReady, ProgressFn
from app.schemas import HumanizeOptions

from .prompts import HUMANIZE_SYSTEM, humanize_user_prompt


class CompatibleHumanizer(HumanizerEngine):
    """Use an operator-configured model server, such as llama-server or vLLM.

    The URL comes from the server environment, never a request body. Text is
    sent to that server; operators should bind it to localhost or secure it.
    """

    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model
        self.name = f"configured model: {model}"

    def humanize(self, text: str, options: HumanizeOptions, *, feedback=None,
                 round_index: int = 1, progress: ProgressFn | None = None) -> str:
        chunks = chunk_text(text, max_chars=6000)
        parts = []
        for index, chunk in enumerate(chunks):
            if progress:
                progress({"type": "phase", "phase": "humanizing", "message": f"Rewriting section {index + 1} of {len(chunks)}"})
            prompt = humanize_user_prompt(
                chunk.text, tone=options.tone, strength=options.strength,
                readability=options.readability, context=chunk.context,
            )
            body = json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": HUMANIZE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                "temperature": options.temperature,
                "top_p": options.top_p,
                "max_tokens": options.max_new_tokens or min(2048, max(256, len(chunk.text.split()) * 3)),
            }).encode("utf-8")
            request = urllib.request.Request(
                self.url + "/v1/chat/completions", data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    data = json.load(response)
                result = data["choices"][0]["message"]["content"].strip()
                if not result:
                    raise ValueError("model returned an empty response")
            except (urllib.error.URLError, ValueError, KeyError, IndexError, TypeError) as exc:
                raise ModelNotReady(f"Configured humanizer failed: {exc}", "Check the model server URL and model name.") from exc
            # chunk offsets include the original boundary whitespace.
            source = text[chunk.start:chunk.end]
            leading = source[:len(source) - len(source.lstrip())]
            trailing = source[len(source.rstrip()):]
            parts.append(leading + result + trailing)
        return "".join(parts) if parts else text
