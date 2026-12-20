"""Bonsai 8B (PrismML) engine — ternary GGUF weights, Q4_0 KV cache.

Separate Bonsai checkpoints power Grammar (structured diagnosis with reasons),
Summarizer (map-reduce), and Writer (Grammarly-style rewrite + drafting).
Each tool can also use its own endpoint. Runtime options, in order:

1. ``HUMANFORGE_LLAMA_SERVER_URL`` — OpenAI-compatible llama-server endpoint
   (build it with ``scripts/build_prism_llama.sh``; use
   ``--cache-type-k q4_0 --cache-type-v q4_0 --split-mode layer`` there).
2. ``llama-cpp-python`` in-process with ``cache_type_k/v="q4_0"``.
3. Neither → :class:`ModelNotReady` with build instructions; callers fall
   back to the local engines automatically in ``auto`` mode.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from pathlib import Path

from app.engines.base import ModelNotReady
from app.models import manager

from .prompts import HUMANIZE_SYSTEM, humanize_user_prompt

_HINT = (
    "Build the Prism llama.cpp backend with ./scripts/build_prism_llama.sh "
    "(CUDA sm75 for T4), then restart — or set HUMANFORGE_LLAMA_SERVER_URL."
)

_JSON_RE = re.compile(r"\{.*\}", re.S)


def _ctx() -> int:
    try:
        return max(4096, int(os.environ.get("HUMANFORGE_BONSAI_CTX", "32768")))
    except ValueError:
        return 32768


def bonsai_file_path(key: str = "bonsai") -> Path:
    spec = manager.get_spec(key)
    base = manager.repo_cache_path(spec.repo) / "snapshots"
    filename = str(spec.spec.get("file") or "Bonsai-8B.gguf")
    if base.is_dir():
        candidates = sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in candidates:
            candidate = snap / filename
            if candidate.exists():
                return candidate
            ggufs = sorted(snap.glob("*.gguf"))
            if ggufs:
                return ggufs[0]
    raise ModelNotReady(f"{spec.name} is not downloaded yet ({spec.repo}).", "Open Models & GPUs and download Bonsai 8B.")


def parse_json_object(raw: str) -> dict | None:
    match = _JSON_RE.search(raw or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def locate_issues(original: str, issues: list[dict]) -> list[dict]:
    """Map model-reported issue snippets back to exact character offsets."""
    out: list[dict] = []
    cursor = 0
    for issue in issues or []:
        snippet = str(issue.get("text") or issue.get("original") or "")
        if not snippet:
            continue
        start = original.find(snippet, cursor)
        if start < 0:
            start = original.find(snippet)
            if start < 0:
                continue
        end = start + len(snippet)
        cursor = end
        out.append(
            {
                "start": start,
                "end": end,
                "text": snippet,
                "issue": str(issue.get("type") or issue.get("issue") or "Grammar issue"),
                "category": str(issue.get("category") or "Grammar"),
                "suggestion": str(issue.get("suggestion") or issue.get("correction") or ""),
                "explanation": str(issue.get("explanation") or issue.get("reason") or ""),
            }
        )
    out.sort(key=lambda i: i["start"])
    return out


class BonsaiHumanizer:
    """HumanizerEngine adapter for the shared Bonsai runtime."""

    def __init__(self) -> None:
        self.name = "Bonsai 8B humanizer"
        self._engine = BonsaiEngine("humanizer")

    def humanize(self, text, options, *, feedback=None, round_index=1, progress=None):
        from app.core.chunking import chunk_text

        chunks = chunk_text(text, max_chars=6000)
        output = []
        for index, chunk in enumerate(chunks):
            if progress:
                progress({"type": "phase", "phase": "humanizing", "message": f"Humanizing section {index + 1} of {len(chunks)}"})
            output.append(self._engine.rewrite_better(chunk.text, tone=options.tone))
        return "\n\n".join(output) if output else text


class BonsaiEngine:
    name = "Bonsai 8B (PrismML, Q4_0 KV)"

    def __init__(self, tool: str = "writer") -> None:
        self.tool = tool
        if os.environ.get(f"HUMANFORGE_{tool.upper()}_URL"):
            model = os.environ.get(f"HUMANFORGE_{tool.upper()}_MODEL", "configured model")
            self.name = f"{tool}: {model}"
        else:
            self.name = "Bonsai 4B grammar" if tool == "grammar" else "Bonsai 8B (configured runtime)"
        self._llm = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def _load_local(self):
        with self._lock:
            if self._llm is not None:
                return self._llm
            try:
                from llama_cpp import Llama
            except Exception as exc:  # noqa: BLE001
                raise ModelNotReady("llama-cpp-python is not installed.", _HINT) from exc
            path = bonsai_file_path(self.tool if self.tool in {"grammar", "summarizer", "writer"} else "bonsai")
            kwargs: dict = {
                "model_path": str(path),
                "n_ctx": _ctx(),
                "n_gpu_layers": -1,
                "verbose": False,
            }
            try:
                self._llm = Llama(cache_type_k="q4_0", cache_type_v="q4_0", **kwargs)
            except TypeError:
                self._llm = Llama(**kwargs)
            return self._llm

    def chat(self, messages: list[dict], *, max_tokens: int = 1024, temperature: float = 0.3) -> str:
        server = (os.environ.get(f"HUMANFORGE_{self.tool.upper()}_URL") or
                  os.environ.get("HUMANFORGE_LLAMA_SERVER_URL", "")).strip()
        if server:
            body = json.dumps(
                {
                    "model": os.environ.get(f"HUMANFORGE_{self.tool.upper()}_MODEL", "local-model"),
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
            ).encode()
            req = urllib.request.Request(
                server.rstrip("/") + "/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600) as resp:  # noqa: S310
                data = json.loads(resp.read().decode())
            return str(data["choices"][0]["message"]["content"]).strip()
        # Use the compiled Prism CUDA backend, never an accidentally CPU-only
        # pip wheel. The runtime pool reports download/load/offload separately.
        from app.models.runtime import pool
        key = self.tool if self.tool in {"grammar", "summarizer", "writer", "paraphraser"} else "bonsai"
        return pool.chat(key, messages, max_tokens=max_tokens, temperature=temperature)

    # ------------------------------------------------------------------
    # Grammar: diagnosis with reasons (JSON), verified by the local analyzer.
    # ------------------------------------------------------------------
    def grammar(self, text: str) -> dict:
        from app.engines import suite

        prompt = (
            "You are a precise grammar tutor. Analyse the text and return ONLY JSON in this exact shape:\n"
            '{"corrected": "...", "issues": [{"text": "exact substring from the original", '
            '"type": "spelling|agreement|article|punctuation|word-choice|clarity", '
            '"suggestion": "replacement", "explanation": "one sentence explaining why the original is wrong"}]}\n'
            "Include every real error. Do not invent errors in correct text. "
            "The corrected field must be the full text with all suggestions applied.\n\nTEXT:\n" + text
        )
        raw = self.chat(
            [
                {"role": "system", "content": "Return strict JSON only. No markdown, no commentary."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=min(4096, max(512, len(text.split()) * 6)),
            temperature=0.1,
        )
        data = parse_json_object(raw)
        local = suite.grammar_check(text)
        if not data or not str(data.get("corrected") or "").strip():
            raise ModelNotReady("The grammar model did not return the required diagnosis JSON.", "Review the chosen checkpoint and model response format; no rule-only answer was substituted.")
        issues = locate_issues(text, data.get("issues") or [])
        # Merge: neural issues first (they carry reasons), then any local
        # detections the model missed, so nothing is silently dropped.
        covered = {(i["start"], i["end"]) for i in issues}
        for issue in local["issues"]:
            key = (issue["start"], issue["end"])
            if key not in covered and issue["suggestion"]:
                issues.append(issue)
        issues.sort(key=lambda i: i["start"])
        from collections import Counter

        return {
            "score": max(0, 100 - len(issues) * 4),
            "issues": issues,
            "corrected": suite.cleanup_spacing(str(data["corrected"])),
            "summary": Counter(i.get("category") or i.get("type") or "Grammar" for i in issues),
            "stats": local["stats"],
            "engine": self.name,
        }

    # ------------------------------------------------------------------
    def summarize(self, text: str, level: str = "medium") -> dict:
        from app.core.chunking import chunk_text
        from app.engines import suite

        targets = {"short": "in at most 90 words", "medium": "in at most 220 words", "long": "in at most 450 words"}
        target = targets.get(level, targets["medium"])
        chunks = chunk_text(text, max_chars=6000)
        parts: list[str] = []
        for chunk in chunks:
            raw = self.chat(
                [
                    {"role": "system", "content": "You summarise faithfully. Never invent facts. Return only the summary."},
                    {"role": "user", "content": f"Summarise this passage {target}:\n\n{chunk.text}"},
                ],
                max_tokens=700,
                temperature=0.2,
            )
            cleaned = suite.cleanup_spacing(raw)
            if cleaned:
                parts.append(cleaned)
        combined = " ".join(parts)
        if len(chunks) > 2 and len(combined.split()) > 500:
            raw = self.chat(
                [
                    {"role": "system", "content": "You summarise faithfully. Return only the summary."},
                    {"role": "user", "content": f"Combine these partial summaries into one coherent summary {target}:\n\n{combined}"},
                ],
                max_tokens=900,
                temperature=0.2,
            )
            combined = suite.cleanup_spacing(raw) or combined
        local = suite.summarize_text(text, level)
        if not combined.strip():
            raise ModelNotReady("The summarizer returned an empty response.", "Check its runtime log and context settings.")
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", combined) if s.strip()]
        return {
            "summary": combined or local["summary"],
            "bullets": sentences or local["bullets"],
            "sentences": local["sentences"],
            "keywords": local["keywords"],
            "stats": {**local["stats"], "model_chunks": len(chunks)},
            "engine": self.name,
        }

    # ------------------------------------------------------------------
    def rewrite_better(self, text: str, *, tone: str = "natural") -> str:
        """Grammarly-style: clearer, more fluent, same meaning."""
        from app.engines import suite

        raw = self.chat(
            [
                {"role": "system", "content": HUMANIZE_SYSTEM},
                {"role": "user", "content": humanize_user_prompt(text, tone=tone, strength=65)},
            ],
            max_tokens=min(2048, max(256, len(text.split()) * 3)),
            temperature=0.35,
        )
        return suite.cleanup_spacing(raw) or text

    def translate(self, text: str, source: str, target: str) -> dict:
        from app.core.chunking import chunk_text
        from app.engines import suite

        chunks = chunk_text(text, max_chars=5000)
        translated = []
        for chunk in chunks:
            raw = self.chat(
                [
                    {"role": "system", "content": "You are a careful translator. Preserve meaning, names, numbers, markdown and paragraph breaks. Return only the translation."},
                    {"role": "user", "content": f"Translate from {source} to {target}:\n\n{chunk.text}"},
                ],
                max_tokens=min(2048, max(256, len(chunk.text.split()) * 3)),
                temperature=0.15,
            )
            translated.append(suite.cleanup_spacing(raw))
        return {"translation": "\n\n".join(translated), "source": source, "target": target, "coverage": 1.0, "engine": self.name, "note": "Neural translation. Review names, numbers and technical terms."}

    def write(self, topic: str, tone: str = "natural", length: str = "medium", seed: int = 7) -> dict:
        from app.engines import suite

        headings = ["Introduction", "Analysis", "Implications", "Conclusion"]
        if length == "short":
            headings = ["Introduction", "Conclusion"]
        elif length == "long":
            headings = ["Introduction", "Analysis", "Counterpoints", "Implications", "Conclusion"]
        sections: list[dict] = []
        context = ""
        for heading in headings:
            raw = self.chat(
                [
                    {
                        "role": "system",
                        "content": "You write clear, concrete prose. No filler phrases like 'delve', "
                        "'tapestry' or 'it is important to note'. Return only this section's paragraphs.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Write the '{heading}' section of a {tone} essay titled '{topic}'. "
                            f"2-3 paragraphs. Stay on topic; do not repeat earlier sections."
                            + (f"\n\nPrevious sections for continuity:\n{context[-2000:]}" if context else "")
                        ),
                    },
                ],
                max_tokens=650,
                temperature=0.55,
            )
            body = suite.cleanup_spacing(raw)
            if body:
                sections.append({"heading": heading, "text": body})
                context += f"\n{heading}: {body[:600]}"
        if not sections:
            raise ModelNotReady("The writer returned no draft sections.", "Inspect the model runtime instead of using a template as an AI answer.")
        text = "\n\n".join(f"{s['heading']}\n{s['text']}" for s in sections)
        return {
            "title": topic.strip().capitalize()[:90],
            "text": text,
            "sections": sections,
            "keywords": suite._topic_keywords(topic),  # noqa: SLF001
            "words": len(text.split()),
            "engine": self.name,
        }
