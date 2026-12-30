"""Encoder-decoder (BERT family) humanizers: BART-large and Flan-T5-base.

These are seq2seq models fine-tuned on AI→Human pairs. They produce text
that is similar to human reference writing (BERTScore 0.924 for BART-large)
but are NOT specifically trained for detector bypass. The 12B humanizer
(jialinyyzz/humanizer-GGUF) is the detector-bypass option.

Paper: arXiv:2604.11687 — "Please Make it Sound like Human: Encoder-Decoder
vs. Decoder-Only Transformers for AI-to-Human Text Style Transfer"

Key finding: BART-large (406M) outperforms 17× larger Mistral-7B QLoRA on
BERTScore, ROUGE-L, and chrF++ because BART's denoising pretraining provides
a structural advantage for constrained rewriting.
"""

from __future__ import annotations

import threading

from app.core.chunking import chunk_text
from app.engines.base import HumanizerEngine, ModelNotReady, ProgressFn
from app.models import manager
from app.schemas import HumanizeOptions

_DTYPE_NOTE = "Install torch and transformers: ./run.sh --download-models"


def _load_seq2seq(key: str):
    """Load a seq2seq model on the best available device."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    path = _snapshot_path(key)
    manager.get_spec(key)
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    kwargs = {"low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        kwargs["device_map"] = "cuda:0"
        kwargs["torch_dtype"] = torch.float16
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        kwargs["device_map"] = "mps"
        kwargs["torch_dtype"] = torch.float16
    else:
        kwargs["device_map"] = "cpu"
        kwargs["torch_dtype"] = torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(str(path), **kwargs)
    model.eval()
    return model, tokenizer


def _snapshot_path(key: str):
    spec = manager.get_spec(key)
    base = manager.repo_cache_path(spec.repo) / "snapshots"
    if base.is_dir():
        for snap in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if any(snap.glob("model.safetensors")) or any(snap.glob("pytorch_model*.bin")):
                return snap
    raise ModelNotReady(
        f"{spec.name} is not downloaded ({spec.repo}).",
        f"Download it from Models & GPUs or run: huggingface-cli download {spec.repo}",
    )


class Seq2SeqHumanizer(HumanizerEngine):
    """Encoder-decoder humanizer using BART-large or Flan-T5-base."""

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
                self._model, self._tokenizer = _load_seq2seq(self._key)
            return self._model, self._tokenizer

    def _rewrite_chunk(self, text: str, options: HumanizeOptions) -> str:
        """Run one seq2seq generation pass."""
        import torch

        model, tokenizer = self._ensure_loaded()
        input_text = self._prefix + text.strip()

        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_length,
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": min(512, max(64, len(text.split()) * 2)),
            "num_beams": 4,
            "early_stopping": True,
            "no_repeat_ngram_size": 3,
            "do_sample": options.temperature > 0.1,
            "temperature": max(0.1, min(1.0, options.temperature)),
        }

        with torch.inference_mode():
            output_ids = model.generate(**inputs, **gen_kwargs)

        output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return output.strip()

    def humanize(
        self,
        text: str,
        options: HumanizeOptions,
        *,
        feedback: list[dict] | None = None,
        round_index: int = 1,
        progress: ProgressFn | None = None,
    ) -> str:
        """Rewrite text using the encoder-decoder model, chunk by chunk."""
        chunks = chunk_text(text, max_chars=self._max_length - len(self._prefix) - 64)
        if not chunks:
            return text
        parts = []
        total = len(chunks)
        for i, chunk in enumerate(chunks):
            if progress:
                progress({
                    "type": "phase",
                    "phase": "humanizing",
                    "message": f"Rewriting section {i + 1}/{total} with {self.name}",
                    "done": i,
                    "total": total,
                })
            try:
                rewritten = self._rewrite_chunk(chunk.text, options)
                if rewritten and len(rewritten.split()) >= 3:
                    parts.append(rewritten)
                else:
                    parts.append(chunk.text)
            except ModelNotReady:
                raise
            except Exception:
                parts.append(chunk.text)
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
