"""Local Open Humanizer 4B (Q4_K_M) via llama.cpp on Apple Metal.

Model: gohumanize/gohumanize-open-humanizer (Qwen3-4B fine-tune, Apache-2.0),
2.5 GB Q4_K_M GGUF. This engine:

1. Finds the downloaded GGUF and starts a private ``llama-server`` with Metal
   offload on localhost (one model at a time; nothing else is loaded here).
2. Rewrites each section with several diverse style prompts (best-of-N).
3. Rejects candidates that lose or invent numbers / URLs / quotations, or
   collapse in length.
4. Ranks the survivors by the local calibrated AI detector (sensitivity 0.50)
   and returns the lowest-scoring candidate, so the rewrite is measurably less
   AI-looking instead of just "paraphrased".
5. Reports the before/after local detector scores on ``last_selection``.
   The score is an estimate from the local e5-small model, not a guarantee
   about any external detector.

If the model or llama-server is missing, the engine raises ModelNotReady. It
never silently falls back to rules or another model. Python post-processing
may still adjust grammar and restore headings/lists, and users must review
facts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from app.config import settings
from app.core.chunking import chunk_text
from app.core.meaning import score_meaning
from app.core.postprocess import (
    added_attributions,
    entity_guard,
    grammar_repair,
    structural_integrity,
)
from app.engines.base import HumanizerEngine, ModelNotReady, ProgressFn
from app.models import manager
from app.schemas import HumanizeOptions

ROOT = Path(__file__).resolve().parents[2]

# The exact system prompt the model was trained with (model card).
BASE_SYSTEM = (
    "Rewrite the following text so that it reads as if a person wrote it: varied sentence "
    "length, concrete wording, natural rhythm, no filler transitions. Keep the meaning, the "
    "facts and the order of ideas. Return only the rewritten text."
)

# Diverse prompts for best-of-N. Every prompt keeps the same fact/order contract.
VOICE_SYSTEM = (
    "You are a sharp human editor rewriting AI-sounding text in your own voice. Make it read "
    "like a real person wrote it: mix short sentences with longer ones, use contractions, "
    "plain concrete words, and natural transitions (or none). Cut filler phrases like "
    "'It is worth noting', 'Furthermore', 'Additionally', 'Moreover' and 'In conclusion'. "
    "Do not add facts, names, numbers, examples or opinions that are not in the text. "
    "Keep the meaning, the facts and the order of ideas. Return only the rewritten text."
)

BOLD_SYSTEM = (
    "Rewrite the text boldly so it sounds human-written, not AI-generated. Restructure "
    "sentences instead of swapping synonyms: vary rhythm, shorten bloated clauses, use "
    "everyday wording and direct statements. Use first person or 'you' only if the text "
    "already allows it. Never invent facts, numbers, names or quotes. Keep the meaning, "
    "the facts and the order of ideas. Return only the rewritten text."
)

PLAIN_SYSTEM = (
    "Rewrite the text in clear, direct, spoken-sounding English: mostly short sentences, "
    "everyday words, contractions where they fit, no formal transitions or stock AI phrases. "
    "Add no new facts, names, numbers, examples or opinions. Keep every fact and the order "
    "of ideas. Return only the rewritten text."
)

TONE_HINTS = {
    "natural": "Sound natural and unforced, like a thoughtful person explaining something.",
    "casual": "Sound casual and conversational, like a real person talking to a friend. Contractions and a few short sentences or fragments are welcome.",
    "professional": "Keep a professional register, but write like an experienced individual, not a press release: concrete verbs, varied sentence length, no filler.",
    "academic": "Keep an academic register, but write like a human scholar: vary sentence length, cut generic filler transitions, avoid inflated phrasing. Do not add claims or citations.",
    "storytelling": "Tell it like a human storyteller: concrete images, uneven rhythm, natural pauses. Do not add new events or details.",
    "journalistic": "Write like a human reporter: direct, specific, varied rhythm, attribution kept intact. Do not add facts or quotes.",
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _similarity(a: str, b: str) -> float:
    """Cheap word-bag Jaccard; used only to reject near-identical candidates."""
    wa = set(re.findall(r"[a-z0-9']+", a.lower()))
    wb = set(re.findall(r"[a-z0-9']+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _fact_problems(source: str, output: str) -> list[str]:
    """Numbers, URLs, emails, quotations and >2 missing names."""
    _, warnings = entity_guard(source, output)
    source_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*(?:\s?%)?", source))
    output_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*(?:\s?%)?", output))
    added = sorted(output_numbers - source_numbers)
    if added:
        warnings.append("new numbers: " + ", ".join(added[:6]))
    invented = added_attributions(source, output)
    if invented:
        warnings.append("added attribution: " + ", ".join(invented[:4]))
    return warnings


def _clean_generation(raw: str, source_words: int) -> str:
    text = (raw or "").strip()
    # Strip a wrapping code fence if the model adds one.
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    # Strip common chatty prefixes on the first line.
    text = re.sub(
        r"^(?:rewritten(?:\s+text)?|humanized(?:\s+text)?|output|here(?:'s| is) (?:the|a) rewrit(?:e|ten text)|revised(?:\s+text)?)\s*:\s*",
        "", text, flags=re.I,
    ).strip()
    # If the model wrapped the entire rewrite in matching quotes, unwrap it.
    if len(text) > 2 and text[0] in "\"“" and text[-1] in "\"”":
        inner = text[1:-1]
        if inner.count("\"") == 0 and inner.count("“") == 0:
            text = inner.strip()
    return text


def find_gguf() -> Path | None:
    """Locate the Open Humanizer 4B Q4_K_M GGUF without triggering a download."""
    candidates: list[Path] = []
    env = os.environ.get("HUMANFORGE_OPEN4B_GGUF", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    data_models = settings.data_dir / "models"
    candidates += [
        data_models / "open-humanizer-4b-Q4_K_M.gguf",
        data_models / "gohumanize-open-humanizer-Q4_K_M.gguf",
    ]
    for repo in ("gohumanize/gohumanize-open-humanizer", "akhaliq/open-humanizer-4b"):
        snapshots = manager.repo_cache_path(repo) / "snapshots"
        if not snapshots.is_dir():
            continue
        for snap in sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            candidates += [
                snap / "gguf" / "gohumanize-open-humanizer-Q4_K_M.gguf",
                snap / "gguf" / "open-humanizer-4b-q4_k_m.gguf",
            ]
            try:
                candidates += sorted(snap.rglob("*Q4_K_M*.gguf"))
            except OSError:
                pass
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            if path.is_file() and path.stat().st_size > 1_000_000_000:
                return path
        except OSError:
            continue
    return None


def find_llama_server() -> Path | None:
    env = os.environ.get("HUMANFORGE_LLAMA_SERVER_BIN", "").strip()
    options = [
        Path(env) if env else None,
        ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "llama-server",
        settings.data_dir / "bin" / "llama-server",
    ]
    for path in options:
        if path and path.is_file() and os.access(path, os.X_OK):
            return path
    for name in ("llama-server",):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


class _LlamaServer:
    """Owns one llama-server child process bound to 127.0.0.1."""

    def __init__(self, gguf: Path, port: int, ctx: int = 4096, gpu_layers: int = 999, threads: int = 4):
        self.gguf = gguf
        self.port = port
        self.ctx = ctx
        self.gpu_layers = gpu_layers
        self.threads = threads
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._log_path = settings.data_dir / "logs" / "llama-open4b.log"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=2) as resp:
                data = json.load(resp)
            return str(data.get("status", "")).lower() == "ok"
        except Exception:  # noqa: BLE001
            return False

    def ensure(self) -> None:
        with self._lock:
            if self.healthy():
                return
            binary = find_llama_server()
            if binary is None:
                raise ModelNotReady(
                    "llama-server is not installed.",
                    "Install llama.cpp (macOS: scripts/install_llama_cpp_macos.sh) or set HUMANFORGE_LLAMA_SERVER_BIN.",
                )
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            command = [
                str(binary),
                "-m", str(self.gguf),
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "-ngl", str(self.gpu_layers),
                "-c", str(self.ctx),
                "-t", str(self.threads),
                "--no-webui",
                "--reasoning", "off",
                "--alias", "open-humanizer-4b",
            ]
            log = open(self._log_path, "ab", buffering=0)
            self.proc = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            deadline = time.time() + 180
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    tail = self._log_tail()
                    raise ModelNotReady(
                        "The 4B llama-server exited while loading.",
                        f"See {self._log_path} or run it manually.{tail}",
                    )
                if self.healthy():
                    return
                time.sleep(1.0)
            raise ModelNotReady(
                "The 4B llama-server did not become ready in time.",
                f"See {self._log_path}.",
            )

    def _log_tail(self, lines: int = 6) -> str:
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
            return "\n" + "\n".join(text) if text else ""
        except OSError:
            return ""

    def chat(self, system: str, user: str, *, temperature: float, top_p: float, max_tokens: int) -> tuple[str, str]:
        """Return (content, finish_reason). finish_reason == 'length' means cut off."""
        self.ensure()
        payload = {
            "model": "open-humanizer-4b",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": round(temperature, 3),
            "top_p": round(top_p, 3),
            "max_tokens": int(max_tokens),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                data = json.load(response)
            choice = data["choices"][0]
            content = choice["message"]["content"]
            if content is None:
                raise ValueError("empty response")
            return str(content), str(choice.get("finish_reason") or "stop")
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelNotReady(
                f"The 4B humanizer request failed: {exc}",
                f"Check the llama-server log at {self._log_path}.",
            ) from exc


_ENGINE_LOCK = threading.Lock()
_ENGINES: dict[str, OpenHumanizer4B] = {}


def get_open4b_engine() -> OpenHumanizer4B:
    with _ENGINE_LOCK:
        if "default" not in _ENGINES:
            _ENGINES["default"] = OpenHumanizer4B()
        return _ENGINES["default"]


def stop_open4b_server() -> None:
    with _ENGINE_LOCK:
        for engine in _ENGINES.values():
            engine.stop_server()
        _ENGINES.clear()


class OpenHumanizer4B(HumanizerEngine):
    """Qwen3-4B Open Humanizer with best-of-N selection against the local detector."""

    name = "Open Humanizer 4B (Q4_K_M, local Metal)"

    def __init__(self, port: int | None = None):
        self._gguf = find_gguf()
        if self._gguf is None:
            raise ModelNotReady(
                "Open Humanizer 4B (Q4_K_M) is not downloaded.",
                "Download gohumanize/gohumanize-open-humanizer gguf/gohumanize-open-humanizer-Q4_K_M.gguf (2.5 GB) into data/models, or set HUMANFORGE_OPEN4B_GGUF.",
            )
        self.port = int(port or os.environ.get("HUMANFORGE_OPEN4B_PORT", "8091"))
        self._server = _LlamaServer(self._gguf, self.port)
        self._detector = None
        self._detector_failed = False
        self._detector_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self.used_engine = self.name
        self.last_warnings: list[str] = []
        self.last_selection: dict = {}

    def stop_server(self) -> None:
        proc = getattr(self._server, "proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass

    # ------------------------------------------------------------- detector
    def _score(self, text: str) -> float | None:
        """Calibrated local detector probability at sensitivity 0.50."""
        if self._detector_failed:
            return None
        with self._detector_lock:
            if self._detector is None:
                try:
                    from app.engines.detector import ClassifierDetector

                    self._detector = ClassifierDetector()
                except Exception:  # noqa: BLE001
                    self._detector_failed = True
                    return None
            try:
                result = self._detector.detect(text, 0.5)
                return float(result.overall)
            except Exception:  # noqa: BLE001
                return None

    # --------------------------------------------------------------- prompts
    def _prompts(self, options: HumanizeOptions, count: int) -> list[str]:
        tone = options.tone if options.tone in TONE_HINTS else "natural"
        hint = TONE_HINTS[tone]
        strength = int(options.strength)
        # Candidate 0 is the trained prompt (most faithful). The rest push
        # voice and rhythm in different ways so the detector-ranked choice is
        # a real choice, not one draft dressed up three times.
        prompts = [BASE_SYSTEM]
        if count >= 2:
            prompts.append(PLAIN_SYSTEM + " " + hint)
        if count >= 3:
            prompts.append(VOICE_SYSTEM + " " + hint)
        if count >= 4:
            bold = BOLD_SYSTEM + " " + hint
            if strength < 35:
                bold = BASE_SYSTEM + " " + hint + " Keep the wording close to the original; only polish the rhythm and remove filler."
            prompts.append(bold)
        if count >= 5:
            prompts.append(
                "Rewrite the text the way a careful human writer would after a second draft: "
                "cut cliches and filler, vary sentence openings and lengths, keep every fact "
                "and the original order of ideas. " + hint + " Return only the rewritten text."
            )
        return prompts[:count]

    # --------------------------------------------------------------- rewrite
    def _rewrite_chunk(self, source: str, options: HumanizeOptions, progress: ProgressFn | None,
                       index: int, total: int) -> tuple[str, dict]:
        words = max(1, _word_count(source))
        candidates_n = int(os.environ.get("HUMANFORGE_OPEN4B_CANDIDATES", "4"))
        candidates_n = max(1, min(5, candidates_n))
        if total > 3:
            candidates_n = min(candidates_n, 2)  # keep long documents responsive
        temperature = _clamp(float(options.temperature or 0.9), 0.6, 1.1)
        if temperature < 0.7:
            temperature = 0.9  # this model needs sampling to move away from the source
        top_p = _clamp(float(options.top_p or 0.92), 0.7, 0.98)
        auto_max = int(words * 1.9) + 64
        max_tokens = int(options.max_new_tokens) if options.max_new_tokens else min(2048, max(160, auto_max))
        max_tokens = max(64, min(2048, max_tokens))

        source_score = self._score(source)
        base = {
            "index": index, "source_words": words, "candidates": [], "chosen": 0,
            "source_detector": source_score,
        }
        prompts = self._prompts(options, candidates_n)
        scored: list[dict] = []
        rejected_unchanged = 0
        for candidate_index, system in enumerate(prompts):
            if progress:
                progress({
                    "type": "phase", "phase": "humanizing",
                    "message": f"Section {index + 1}/{total}: candidate {candidate_index + 1}/{len(prompts)}",
                    "done": index, "total": total,
                })
            raw, finish = self._server.chat(
                system, source, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
            )
            if finish == "length" and max_tokens < 2048:
                # Never return a cut-off rewrite: retry once with a larger cap.
                raw, finish = self._server.chat(
                    system, source, temperature=temperature, top_p=top_p,
                    max_tokens=min(2048, max_tokens * 2 + 64),
                )
            text = _clean_generation(raw, words)
            if not text or _word_count(text) < max(3, int(words * 0.35)):
                continue
            if _similarity(source, text) > 0.93:
                rejected_unchanged += 1
                continue
            # Reject generations that stopped mid-sentence (token cap or model stop).
            ends_source = source.rstrip()[-1:] in ".!?\"”')]"
            ends_text = text.rstrip()[-1:] in ".!?\"”')]:;…"
            if finish == "length" or (ends_source and not ends_text):
                base["truncated"] = int(base.get("truncated", 0)) + 1
                continue
            if options.keep_structure:
                text = structural_integrity(source, text)
            text = grammar_repair(text, source)
            out_words = _word_count(text)
            ratio = out_words / max(1, words)
            fact_warnings = _fact_problems(source, text) if options.preserve_entities else []
            length_ok = 0.55 <= ratio <= 1.6
            # Don't let detector gaming pick a hollow rewrite: a candidate
            # must retain a reasonable amount of the source's content.
            meaning = float(score_meaning(source, text).score)
            meaning_ok = meaning >= 0.40
            det = self._score(text)
            candidate = {
                "index": candidate_index, "text": text, "detector": det,
                "fact_warnings": fact_warnings, "length_ratio": round(ratio, 3),
                "length_ok": length_ok, "meaning": round(meaning, 3),
                "meaning_ok": meaning_ok, "words": out_words,
            }
            scored.append(candidate)
            base["candidates"].append({
                "index": candidate_index, "detector": det, "words": out_words,
                "length_ratio": round(ratio, 3), "fact_issues": len(fact_warnings),
                "meaning": round(meaning, 3),
            })

        if not scored:
            base["note"] = "truncated" if base.get("truncated") else "unchanged"
            return source.strip(), base

        # Ranking: fact-clean, length-sane and content-retaining candidates
        # first; within that group take the lowest detector score. If the
        # detector is unavailable, prefer the most-changed viable candidate
        # (smallest word-bag overlap with the source).
        def det_key(c: dict) -> float:
            d = c["detector"]
            return 1.0 if d is None else float(d)

        if any(c["detector"] is not None for c in scored):
            ranked = sorted(
                scored,
                key=lambda c: (
                    len(c["fact_warnings"]) > 0,
                    not c["length_ok"],
                    not c["meaning_ok"],
                    det_key(c),
                    -c["meaning"],
                    -abs(1.0 - c["length_ratio"]),
                ),
            )
        else:
            ranked = sorted(
                scored,
                key=lambda c: (
                    len(c["fact_warnings"]) > 0,
                    not c["length_ok"],
                    not c["meaning_ok"],
                    _similarity(source, c["text"]),
                ),
            )
        best = ranked[0]
        base["chosen"] = best["index"]
        base["chosen_detector"] = best["detector"]
        base["chosen_fact_warnings"] = best["fact_warnings"]
        base["rejected_unchanged"] = rejected_unchanged
        if best["fact_warnings"] and options.preserve_entities:
            base["fact_warning"] = best["fact_warnings"]
        return best["text"], base

    def humanize(
        self,
        text: str,
        options: HumanizeOptions,
        *,
        feedback=None,
        round_index: int = 1,
        progress: ProgressFn | None = None,
    ) -> str:
        self.last_warnings = []
        self.last_selection = {}
        stripped = text.strip()
        if not stripped:
            return text
        # Keep each chunk comfortably inside the 4096-token context so the
        # model sees the whole section (input + output) with no truncation.
        chunks = chunk_text(stripped, max_chars=2800)
        if not chunks:
            return text
        parts: list[str] = []
        details: list[dict] = []
        total = len(chunks)
        for i, chunk in enumerate(chunks):
            body = chunk.text
            # Preserve a section's leading/trailing whitespace shape.
            leading = body[: len(body) - len(body.lstrip())]
            trailing = body[len(body.rstrip()):]
            rewritten, info = self._rewrite_chunk(body.strip(), options, progress, i, total)
            details.append(info)
            if info.get("fact_warning"):
                self.last_warnings.append(
                    f"Section {i + 1}: the rewrite changed protected details ({'; '.join(info['fact_warning'][:3])}). "
                    "Review it against the source before use."
                )
            elif info.get("note") == "truncated":
                self.last_warnings.append(
                    f"Section {i + 1}: every candidate was cut off mid-sentence, so the original wording was kept for that section. Try raising Max tokens."
                )
            elif info.get("note") == "unchanged":
                self.last_warnings.append(
                    f"Section {i + 1}: the model returned no usable rewrite; the original wording was kept for that section."
                )
            parts.append(leading + rewritten + trailing)

        # Aggregate detector movement (word-weighted across rewritten sections).
        before_vals = [d["source_detector"] for d in details if d.get("source_detector") is not None]
        after_vals = [d["chosen_detector"] for d in details if d.get("chosen_detector") is not None]
        if before_vals and after_vals and len(before_vals) == len(details) == len(after_vals):
            weights = [max(1, d["source_words"]) for d in details]
            before = sum(v * w for v, w in zip(before_vals, weights, strict=False)) / sum(weights)
            after = sum(v * w for v, w in zip(after_vals, weights, strict=False)) / sum(weights)
            self.last_selection = {
                "sections": details,
                "detector_before": round(before, 4),
                "detector_after": round(after, 4),
                "detector_note": "Local e5-small detector at sensitivity 0.50; used to rank candidates, not an external detector.",
            }
        else:
            self.last_selection = {"sections": details}
        self.used_engine = self.name
        return "\n\n".join(parts)

    @property
    def info(self) -> dict:
        return {
            "name": self.name,
            "repo": "gohumanize/gohumanize-open-humanizer",
            "file": str(self._gguf),
            "params_b": 4.0,
            "license": "Apache-2.0",
            "backend": "llama.cpp Metal",
            "method": "best-of-N style prompts ranked by local detector + fact guard",
        }
