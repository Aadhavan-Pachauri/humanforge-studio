"""Encoder-decoder (BERT family) humanizers: BART-large and T5-small.

These are seq2seq models fine-tuned on AI→Human pairs. BART-large comes from
arXiv:2604.11687 ("Please Make it Sound like Human: Encoder-Decoder vs.
Decoder-Only Transformers for AI-to-Human Text Style Transfer"). The lightweight
T5 options are danibor/flan-t5-base-humanizer (250M), textsightai/humanizer-t5-base
(250M) and textsightai/humanizer-t5-small (60M). Each option always loads its
downloaded Hugging Face weights; a local LoRA checkpoint is never substituted
silently. scripts/finetune_t5_humanizer.py is a separate training tool.

Options honored:
* strength        -> output length budget and beam count
* temperature     -> sampling vs. beam search (sampling uses 1 beam: faster)
* top_p           -> nucleus sampling
* max_new_tokens  -> explicit cap (0 = automatic from strength/text length)
* preserve_entities -> entity guard (numbers, URLs, quotes) with a greedy
                       retry and source-preserving fallback on failure
* keep_structure  -> restores headings and list markers

Limitations: style transfer models are not optimised for detector bypass;
outputs must be reviewed for factual fidelity.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from app.config import BASE_DIR
from app.core.ai_vocab import STYLE_INSTRUCTION_SUFFIX
from app.core.chunking import chunk_text
from app.core.meaning import score_meaning
from app.core.postprocess import (
    added_attributions,
    added_quotations,
    added_repetitions,
    adds_persona,
    entity_guard,
    grammar_repair,
    structural_integrity,
)
from app.engines.base import HumanizerEngine, ModelNotReady, ProgressFn
from app.models import manager
from app.schemas import HumanizeOptions

_DTYPE_NOTE = "Install torch and transformers: ./run.sh --download-models"


def _load_seq2seq(key: str):
    """Load a seq2seq model. CPU for stability; CUDA when present.

    MPS beam search with BART segfaults on some transformers/torch versions;
    CPU inference for 60M-400M models is a few seconds per chunk and stable.
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    path = _snapshot_path(key)
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    kwargs: dict = {"low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        kwargs["device_map"] = "cuda:0"
        kwargs["dtype"] = torch.float16
    else:
        kwargs["device_map"] = "cpu"
        kwargs["dtype"] = torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(str(path), **kwargs)
    model.eval()
    return model, tokenizer


def _snapshot_path(key: str):
    spec = manager.get_spec(key)
    local = spec.spec.get("local_path")
    if local:
        candidate = Path(str(local)).expanduser()
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if (
            candidate.is_dir()
            and (candidate / "config.json").is_file()
            and ((candidate / "model.safetensors").is_file() or any(candidate.glob("pytorch_model*.bin")))
        ):
            return candidate
        raise ModelNotReady(
            f"{spec.name} is not available yet ({local}).",
            "Train it with scripts/build_humanizer_sft_dataset.py and scripts/finetune_flan_t5_base_humanizer.py.",
        )
    base = manager.repo_cache_path(spec.repo) / "snapshots"
    if base.is_dir():
        for snap in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            # HF cache files are symlinks into blobs/. Skip broken symlinks.
            if (snap / "model.safetensors").exists() or list(snap.glob("pytorch_model*.bin")):
                return snap
    raise ModelNotReady(
        f"{spec.name} is not downloaded ({spec.repo}).",
        f"Download it from Models & GPUs or run: huggingface-cli download {spec.repo}",
    )


class Seq2SeqHumanizer(HumanizerEngine):
    """Encoder-decoder humanizer using BART-large or T5-small."""

    def __init__(self, key: str = "bart-humanizer"):
        self._key = key
        self._spec = manager.get_spec(key)
        self.name = self._spec.name
        self.used_engine = self.name
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()
        self._prefix = self._spec.spec.get("prompt_prefix", "humanize: ")
        self._max_length = int(self._spec.spec.get("max_length", 1024))
        # Change-conditioned models were SFT'd on rows whose input carries an
        # explicit "changing about N% of its words" instruction (10/30/50/70/100).
        self._change_conditioned = bool(self._spec.spec.get("change_conditioned", False))
        # Style-conditioned models add the human-word-choice instruction during SFT.
        self._style_conditioned = bool(self._spec.spec.get("style_conditioned", False))
        self.last_warnings: list[str] = []
        self.last_selection: dict = {}
        self._last_truncated = False
        self._detector = None
        self._detector_failed = False
        self._detector_lock = threading.Lock()

    def _ensure_loaded(self):
        with self._lock:
            if self._model is None:
                try:
                    import torch  # noqa: F401
                    import transformers  # noqa: F401
                except ImportError as exc:
                    raise ModelNotReady(
                        "torch/transformers not installed.", _DTYPE_NOTE
                    ) from exc
                # Always load the model named by the selected registry entry
                # (the downloaded HF snapshot). Never swap in another checkpoint.
                self._model, self._tokenizer = _load_seq2seq(self._key)
            return self._model, self._tokenizer

    # Minimum word change expected at each trained control bucket. Targets in
    # change_conditioned_sft_train.jsonl: bucket 10 -> median 15%, 30 -> 33%,
    # 50 -> 51%, 70 -> 66%, 100 -> 88%. Floors sit below the medians so valid
    # drafts pass, while below-target drafts never beat drafts that meet the
    # requested Edit strength.
    STRENGTH_MIN_CHANGE = {10: 0.15, 30: 0.20, 50: 0.30, 70: 0.40, 100: 0.50}

    @staticmethod
    def control_percent(strength: float) -> int:
        """Map UI Edit strength 0-100 onto the trained change-control buckets."""
        value = max(0.0, min(100.0, float(strength)))
        if value <= 20:
            return 10
        if value <= 40:
            return 30
        if value <= 60:
            return 50
        if value <= 80:
            return 70
        return 100

    def min_change_for(self, options: HumanizeOptions) -> float:
        """Word-change floor for the requested Edit strength bucket."""
        bucket = self.control_percent(options.strength)
        return self.STRENGTH_MIN_CHANGE.get(bucket, 0.15)

    def target_change_floor(self, options: HumanizeOptions) -> float:
        """Strength floor applies to change-conditioned checkpoints; others use 0.15."""
        if not self._change_conditioned:
            return 0.15
        return self.min_change_for(options)

    def _input_text(self, text: str, options: HumanizeOptions) -> str:
        body = text.strip()
        if not self._change_conditioned:
            return self._prefix + body
        percent = self.control_percent(options.strength)
        phrase = "rewrite whole sentences" if percent >= 100 else "restructure as needed"
        instruction = f"Rewrite this text changing about {percent}% of its words ({phrase}):"
        if self._style_conditioned:
            instruction += f" {STYLE_INSTRUCTION_SUFFIX}"
        return f"{instruction}\n{body}"

    def _generate(self, text: str, options: HumanizeOptions, *, greedy: bool = False) -> str:
        import torch

        model, tokenizer = self._ensure_loaded()
        input_text = self._input_text(text, options)
        inputs = tokenizer(
            input_text, return_tensors="pt", truncation=True, max_length=self._max_length
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        words = max(1, len(text.split()))
        automatic_max = int(words * (1.8 + options.strength / 100 * 1.4)) + 32
        max_new = options.max_new_tokens or min(512, max(64, automatic_max))

        temperature = max(0.0, min(1.5, float(options.temperature)))
        gen_kwargs: dict = {
            "max_new_tokens": max_new,
            "no_repeat_ngram_size": 3,
            "num_beams": 1,
        }
        if greedy or temperature <= 0.1:
            gen_kwargs.update(
                do_sample=False,
                num_beams=2,  # beam-4 was ~1.4x slower for no independent-detector gain after cadence
                early_stopping=True,
            )
        else:
            gen_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=float(max(0.1, min(1.0, options.top_p))),
            )

        with torch.inference_mode():
            output_ids = model.generate(**inputs, **gen_kwargs)
        used_max = int(gen_kwargs["max_new_tokens"])
        hit_limit = int(output_ids.shape[1]) >= used_max
        # A fresh sample that runs into the cap is likely cut off mid-sentence.
        # Retry once deterministically with a larger cap (max 512 for these models).
        if hit_limit and not greedy:
            retry_kwargs = {
                "max_new_tokens": min(512, used_max + max(64, used_max // 2)),
                "no_repeat_ngram_size": 3,
                "num_beams": 2,
                "do_sample": False,
                "early_stopping": True,
            }
            with torch.inference_mode():
                output_ids = model.generate(**inputs, **retry_kwargs)
            used_max = int(retry_kwargs["max_new_tokens"])
            hit_limit = int(output_ids.shape[1]) >= used_max
        self._last_truncated = hit_limit
        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    @staticmethod
    def _fact_safe(source: str, output: str) -> bool:
        """True when numbers, URLs and quotations from source survive intact."""
        if not output.strip():
            return False
        _, warnings = entity_guard(source, output)
        if warnings:
            return False
        source_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*(?:\s?%)?", source))
        output_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*(?:\s?%)?", output))
        return not (output_numbers - source_numbers)

    # ------------------------------------------------------- candidate scoring
    def _score_detector(self, text: str) -> float | None:
        """Calibrated local detector probability at sensitivity 0.50 (or None)."""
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
                return float(self._detector.detect(text, 0.5).overall)
            except Exception:  # noqa: BLE001
                return None

    @staticmethod
    def _ends_complete(source: str, text: str) -> bool:
        src_end = source.rstrip()[-1:]
        if src_end not in ".!?\"”')]":
            return True
        return text.rstrip()[-1:] in ".!?\"”')]:;…"

    @staticmethod
    def _trim_to_last_sentence(text: str) -> str:
        """Drop a trailing incomplete clause after the last . ! ? boundary."""
        ends = list(re.finditer(r"[.!?][\"”')]?(?=\s|$)", text))
        if not ends:
            return ""
        return text[: ends[-1].end()].strip()

    @staticmethod
    def _change_fraction(source: str, text: str) -> float:
        """Word-level change fraction (0 = identical, 1 = completely different)."""
        from difflib import SequenceMatcher

        a = re.findall(r"[A-Za-z0-9\u2019'-]+", source.lower())
        b = re.findall(r"[A-Za-z0-9\u2019'-]+", text.lower())
        if not a and not b:
            return 0.0
        return 1.0 - SequenceMatcher(None, a, b, autojunk=False).ratio()

    def _rewrite_chunk(
        self, source: str, options: HumanizeOptions, progress: ProgressFn | None,
        index: int, total: int,
    ) -> tuple[str, dict]:
        """Run one or more passes, keep the best fact-safe draft by detector score."""
        passes = max(1, min(3, int(getattr(options, "passes", 1) or 1)))
        source = source.strip()
        words = max(1, len(source.split()))
        source_score = self._score_detector(source)
        info: dict = {
            "index": index, "source_words": words, "passes": passes,
            "source_detector": source_score, "generated": 0, "valid": 0,
            "rejections": {},
        }
        pool: list[dict] = []
        seen: set[str] = set()
        current_input = source
        # Reject near-copies so a "humanize" run cannot hand back text with one
        # or two words changed. Short passages are exempt (any edit matters).
        min_change = 0.15 if words >= 12 else 0.0
        strength_floor = self.target_change_floor(options)

        def consider(candidate: str, greedy: bool, pass_no: int) -> dict | None:
            info["generated"] += 1
            text = candidate.strip()
            key = text.lower()
            if not text or key in seen or len(text.split()) < 3:
                return None
            seen.add(key)
            if self._last_truncated:
                info["rejections"]["truncated"] = info["rejections"].get("truncated", 0) + 1
                return None
            if not self._ends_complete(source, text):
                # Some checkpoints (e.g. textsightai/humanizer-t5-base) stop
                # mid-word even at EOS. Keep only the complete sentences
                # before that and let the fact/meaning guards judge them.
                trimmed = self._trim_to_last_sentence(text)
                if not trimmed:
                    info["rejections"]["truncated"] = info["rejections"].get("truncated", 0) + 1
                    return None
                text = trimmed
            if options.keep_structure:
                text = structural_integrity(source, text)
            text = grammar_repair(text, source)
            if added_repetitions(source, text):
                info["rejections"]["repetition"] = info["rejections"].get("repetition", 0) + 1
                return None
            if options.preserve_entities and (
                not self._fact_safe(source, text)
                or added_attributions(source, text)
                or added_quotations(source, text)
                or adds_persona(source, text)
            ):
                info["rejections"]["facts"] = info["rejections"].get("facts", 0) + 1
                return None
            if min_change and self._change_fraction(source, text) < min_change:
                info["rejections"]["too_close"] = info["rejections"].get("too_close", 0) + 1
                return None
            meaning = float(score_meaning(source, text).score)
            if meaning < 0.60 or len(text.split()) < max(3, int(words * 0.35)):
                info["rejections"]["meaning"] = info["rejections"].get("meaning", 0) + 1
                return None
            det = self._score_detector(text)
            changed = self._change_fraction(source, text)
            chosen = {
                "text": text, "detector": det, "meaning": round(meaning, 3),
                "pass": pass_no, "greedy": greedy,
                "changed": round(changed, 3),
                "meets_strength": changed + 1e-9 >= strength_floor,
            }
            pool.append(chosen)
            return chosen

        def pick(cands: list[dict]) -> dict:
            """Prefer drafts meeting the strength floor (lowest detector, then
            meaning). If none meet it, return the draft closest to the target
            (highest word change), so a high Edit strength never silently
            returns a near-copy just because it scored lower on the detector."""
            preferred = [c for c in cands if c.get("meets_strength")]
            if preferred:
                return min(
                    preferred,
                    key=lambda c: (
                        1.0 if c["detector"] is None else c["detector"],
                        -c["meaning"],
                    ),
                )
            return min(
                cands,
                key=lambda c: (
                    -c["changed"],
                    1.0 if c["detector"] is None else c["detector"],
                    -c["meaning"],
                ),
            )

        for pass_index in range(passes):
            if progress:
                progress({
                    "type": "phase", "phase": "humanizing",
                    "message": f"Section {index + 1}/{total}: pass {pass_index + 1}/{passes} with {self.name}",
                    "done": index, "total": total,
                })
            # Pass 0 generates a sampled and a deterministic draft from the
            # source. Later passes rewrite the best draft so far (the "double
            # run"), trying both a sampled and a deterministic variant.
            same_mode = float(options.temperature) <= 0.1
            if same_mode:
                modes = (True,)
            elif pass_index == 0:
                modes = (False, True)
            else:
                modes = (True, False)
            for greedy in modes:
                consider(self._generate(current_input, options, greedy=greedy), greedy, pass_index + 1)
            if not pool:
                break
            # Next pass rewrites the best draft (strength floor, then detector, then meaning).
            best_so_far = pick(pool)
            current_input = best_so_far["text"]

        # If the only drafts were near-copies (typical of one pass with the
        # lightly-trained base checkpoint), push harder with two extra samples
        # at a slightly higher temperature before giving up.
        if not pool and info["rejections"].get("too_close"):
            hotter = options.model_copy(update={
                "temperature": min(1.15, max(0.95, float(options.temperature) + 0.1)),
                "top_p": min(0.98, max(0.92, float(options.top_p))),
            })
            for attempt in range(2):
                if progress:
                    progress({
                        "type": "phase", "phase": "humanizing",
                        "message": f"Section {index + 1}/{total}: stronger retry {attempt + 1}/2 with {self.name}",
                        "done": index, "total": total,
                    })
                consider(self._generate(source, hotter, greedy=False), False, 1)
                if pool:
                    break

        # Strength-target retries: for change-conditioned checkpoints, if no
        # draft reached the requested change floor (e.g. strength 100 demands
        # >=50% word change), try two hotter samples from the source before
        # settling for a below-target draft.
        if pool and strength_floor > 0.15 and not any(c.get("meets_strength") for c in pool):
            hotter = options.model_copy(update={
                "temperature": min(1.15, max(0.95, float(options.temperature) + 0.15)),
                "top_p": min(0.98, max(0.92, float(options.top_p))),
            })
            for attempt in range(2):
                if progress:
                    progress({
                        "type": "phase", "phase": "humanizing",
                        "message": (
                            f"Section {index + 1}/{total}: strength retry {attempt + 1}/2 "
                            f"(target {int(round(strength_floor * 100))}% change)"
                        ),
                        "done": index, "total": total,
                    })
                consider(self._generate(source, hotter, greedy=False), False, passes)
                if any(c.get("meets_strength") for c in pool):
                    break

        if not pool:
            reasons = info["rejections"]
            if reasons.get("truncated"):
                info["note"] = "truncated"
            elif reasons.get("facts"):
                info["note"] = "facts"
            elif reasons.get("meaning"):
                info["note"] = "meaning"
            elif reasons.get("repetition"):
                info["note"] = "repetition"
            elif reasons.get("too_close"):
                info["note"] = "too_close"
            else:
                info["note"] = "empty"
            return source, info

        info["valid"] = len(pool)
        best = pick(pool)
        info["strength_floor"] = strength_floor
        info["chosen_detector"] = best["detector"]
        info["chosen_pass"] = best["pass"]
        info["chosen_meaning"] = best["meaning"]
        info["chosen_changed"] = best["changed"]
        info["chosen_meets_strength"] = bool(best.get("meets_strength"))
        if not best.get("meets_strength"):
            info["note"] = "below_strength"
        info["candidates"] = [
            {"detector": c["detector"], "pass": c["pass"], "greedy": c["greedy"], "meaning": c["meaning"],
             "changed": c["changed"], "meets_strength": bool(c.get("meets_strength"))}
            for c in pool
        ]
        return best["text"], info

    def humanize(
        self,
        text: str,
        options: HumanizeOptions,
        *,
        feedback: list[dict] | None = None,
        round_index: int = 1,
        progress: ProgressFn | None = None,
    ) -> str:
        """Rewrite text chunk by chunk, honoring options and guarding facts."""
        self.last_warnings = []
        self.last_selection = {}
        stripped = text.strip()
        if not stripped:
            return text
        # Leave room for the task prefix and special tokens; ~3 chars per token.
        reserved = 64 if self._change_conditioned else 24
        max_chars = max(200, int((self._max_length - reserved) * 3))
        chunks = chunk_text(stripped, max_chars=max_chars)
        if not chunks:
            return text
        parts: list[str] = []
        details: list[dict] = []
        total = len(chunks)
        passes = max(1, min(3, int(getattr(options, "passes", 1) or 1)))
        for i, chunk in enumerate(chunks):
            leading = chunk.text[: len(chunk.text) - len(chunk.text.lstrip())]
            trailing = chunk.text[len(chunk.text.rstrip()):]
            candidate, info = self._rewrite_chunk(
                chunk.text.strip(), options, progress, i, total,
            )
            details.append(info)
            if info.get("note") == "truncated":
                self.last_warnings.append(
                    f"Section {i + 1}: every draft was cut off mid-sentence; the original wording was kept. Try raising Max tokens or lowering the text length."
                )
            elif info.get("note") == "facts":
                self.last_warnings.append(
                    f"Section {i + 1}: drafts changed numbers, URLs or quotations, so the original wording was kept."
                )
            elif info.get("note") == "meaning":
                self.last_warnings.append(
                    f"Section {i + 1}: drafts dropped or altered too much of the meaning, so the original wording was kept."
                )
            elif info.get("note") == "repetition":
                self.last_warnings.append(
                    f"Section {i + 1}: drafts repeated words or phrases, so the original wording was kept."
                )
            elif info.get("note") == "too_close":
                self.last_warnings.append(
                    f"Section {i + 1}: every draft was almost identical to the original, so it was kept. Try Passes=2 or a higher edit strength."
                )
            elif info.get("note") == "empty":
                self.last_warnings.append(
                    f"Section {i + 1}: the model returned no usable rewrite; the original wording was kept."
                )
            else:
                parts.append(leading + candidate + trailing)
                if info.get("note") == "below_strength":
                    floor_pct = int(round(100 * float(info.get("strength_floor") or 0.15)))
                    changed_pct = int(round(100 * float(info.get("chosen_changed") or 0.0)))
                    self.last_warnings.append(
                        f"Section {i + 1}: no draft reached the {floor_pct}% change target for this Edit strength; "
                        f"used the best valid draft ({changed_pct}% changed)."
                    )
                continue
            parts.append(chunk.text)
        self.last_selection = self._selection_summary(details, passes)
        self.used_engine = self.name
        return "\n\n".join(parts)

    def _selection_summary(self, details: list[dict], passes: int) -> dict:
        before_vals = [d["source_detector"] for d in details if d.get("source_detector") is not None]
        after_vals = [d["chosen_detector"] for d in details if d.get("chosen_detector") is not None]
        summary: dict = {
            "sections": details,
            "method_note": (
                f"{self.name}: {passes} pass{'es' if passes != 1 else ''} per section, "
                "several drafts generated and the lowest-scoring fact-safe draft kept by this local detector."
            ),
        }
        if before_vals and after_vals:
            weights = [max(1, d["source_words"]) for d in details]
            weighted_before = [
                (d.get("source_detector") if d.get("source_detector") is not None else d.get("chosen_detector"))
                for d in details
            ]
            weighted_after = [
                (d.get("chosen_detector") if d.get("chosen_detector") is not None else d.get("source_detector"))
                for d in details
            ]
            total_w = sum(weights)
            summary["detector_before"] = round(
                sum(v * w for v, w in zip(weighted_before, weights, strict=False)) / total_w, 4
            )
            summary["detector_after"] = round(
                sum(v * w for v, w in zip(weighted_after, weights, strict=False)) / total_w, 4
            )
        return summary

    @property
    def info(self) -> dict:
        return {
            "name": self.name,
            "repo": self._spec.repo,
            "params": self._spec.spec.get("params_b"),
            "size_gb": self._spec.spec.get("size_gb"),
            "license": self._spec.spec.get("license"),
            "max_length": self._max_length,
            "paper": self._spec.spec.get("arxiv"),
            "role": "style transfer (not detector bypass)",
        }
