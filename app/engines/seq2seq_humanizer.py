"""Encoder-decoder (BERT family) humanizers: BART-large and T5-small.

These are seq2seq models fine-tuned on AI→Human pairs. BART-large comes from
arXiv:2604.11687 ("Please Make it Sound like Human: Encoder-Decoder vs.
Decoder-Only Transformers for AI-to-Human Text Style Transfer"). T5-small
(textsightai/humanizer-t5-small, 60M) can be LoRA fine-tuned with
scripts/finetune_t5_humanizer.py and is loaded from data/finetuned/t5-humanizer
when present.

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

from app.core.chunking import chunk_text
from app.core.postprocess import entity_guard, structural_integrity
from app.engines.base import HumanizerEngine, ModelNotReady, ProgressFn
from app.models import manager
from app.schemas import HumanizeOptions

_DTYPE_NOTE = "Install torch and transformers: ./run.sh --download-models"
_FINETUNED_DIR = Path("data/finetuned/t5-humanizer")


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
        self.last_warnings: list[str] = []
        self._finetuned_loaded = False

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
                # Prefer a local fine-tuned T5 adapter/model when present.
                if self._key == "t5-humanizer" and (_FINETUNED_DIR / "model.safetensors").exists():
                    try:
                        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                        self._tokenizer = AutoTokenizer.from_pretrained(str(_FINETUNED_DIR))
                        model = AutoModelForSeq2SeqLM.from_pretrained(str(_FINETUNED_DIR))
                        model.eval()
                        self._model = model
                        self._finetuned_loaded = True
                        self.name = self._spec.name + " (fine-tuned)"
                        self.used_engine = self.name
                        return self._model, self._tokenizer
                    except Exception:
                        self._finetuned_loaded = False
                self._model, self._tokenizer = _load_seq2seq(self._key)
            return self._model, self._tokenizer

    def _generate(self, text: str, options: HumanizeOptions, *, greedy: bool = False) -> str:
        import torch

        model, tokenizer = self._ensure_loaded()
        input_text = self._prefix + text.strip()
        inputs = tokenizer(
            input_text, return_tensors="pt", truncation=True, max_length=self._max_length
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        words = max(1, len(text.split()))
        automatic_max = int(words * (1.8 + options.strength / 100 * 1.4)) + 24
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
                num_beams=2 if options.strength < 50 else 4,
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
        # Leave room for the task prefix and special tokens; ~3 chars per token.
        max_chars = max(200, int((self._max_length - 24) * 3))
        chunks = chunk_text(text, max_chars=max_chars)
        if not chunks:
            return text
        parts: list[str] = []
        total = len(chunks)
        for i, chunk in enumerate(chunks):
            if progress:
                progress({
                    "type": "phase", "phase": "humanizing",
                    "message": f"Rewriting section {i + 1}/{total} with {self.name}",
                    "done": i, "total": total,
                })
            candidate = self._generate(chunk.text, options)
            if options.preserve_entities and not self._fact_safe(chunk.text, candidate):
                # One deterministic retry; if still unsafe, keep the original
                # chunk rather than introduce an invented number/quote.
                retry = self._generate(chunk.text, options, greedy=True)
                if self._fact_safe(chunk.text, retry):
                    candidate = retry
                else:
                    self.last_warnings.append(
                        "A section could not be rewritten without changing numbers, URLs or quotations; "
                        "the original text was kept for that section."
                    )
                    candidate = chunk.text.strip()
            if options.keep_structure:
                candidate = structural_integrity(chunk.text, candidate)
            if candidate and len(candidate.split()) >= 3:
                parts.append(candidate)
            else:
                parts.append(chunk.text.strip())
        return "\n\n".join(parts)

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
