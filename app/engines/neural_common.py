"""Shared lazy-loading utilities for the neural engines.

Nothing in this module is imported at process start: torch/transformers are
only touched when a real model is actually requested.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import settings
from app.core import settings_store
from app.models import manager

from .base import ModelNotReady

_DTYPE_NOTE = "Install the neural runtime with ./run.sh --download-models"


def require_torch():
    try:
        import torch  # noqa: F401

        return torch
    except Exception as exc:  # noqa: BLE001
        raise ModelNotReady(
            "PyTorch is not installed in this environment.", _DTYPE_NOTE
        ) from exc


def snapshot_path(key: str) -> Path:
    spec = manager.get_spec(key)
    base = manager.repo_cache_path(spec.repo) / "snapshots"
    if base.is_dir():
        candidates = sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in candidates:
            if (snap / "config.json").exists():
                return snap
    raise ModelNotReady(
        f"{spec.name} is not downloaded yet ({spec.repo}).",
        "Run ./run.sh --download-models, or open the Models page.",
    )


def gpu_mode() -> str:
    return os.environ.get("HUMANFORGE_GPU_MODE") or str(
        settings_store.get_value("models.gpu_mode", "dedicated")
    )


def pick_device(gpu_index: int = 0) -> str:
    torch = require_torch()
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        return f"cuda:{min(gpu_index, count - 1)}"
    if os.environ.get("HUMANFORGE_REQUIRE_CUDA") == "1":
        raise ModelNotReady("This Kaggle Python runtime cannot use CUDA.", "Check the accelerator and CUDA-enabled PyTorch installation. CPU inference was not used.")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def quantization_config():
    """4-bit NF4 with double quantisation, only on CUDA."""
    torch = require_torch()
    if not torch.cuda.is_available():
        return None
    try:
        from transformers import BitsAndBytesConfig
    except Exception:
        return None
    try:
        import bitsandbytes  # noqa: F401
    except Exception:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_dtype():
    torch = require_torch()
    if torch.cuda.is_available():
        return torch.float16  # T4 has no native bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.float16
    return torch.float32


@dataclass
class CausalLMHandle:
    model: Any
    tokenizer: Any
    device: str
    repo: str

    @property
    def name(self) -> str:
        return self.repo.split("/")[-1]


def load_causal_lm(key: str = "humanizer", gpu_index: int = 0) -> CausalLMHandle:
    torch = require_torch()
    if os.environ.get("HUMANFORGE_REQUIRE_CUDA") == "1" and not torch.cuda.is_available():
        raise ModelNotReady("PyTorch cannot access CUDA in this Kaggle session.", "Enable T4 x2 and use a CUDA-enabled PyTorch install. No CPU model fallback was used.")
    path = snapshot_path(key)
    spec = manager.get_spec(key)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # noqa: BLE001
        raise ModelNotReady("transformers is not installed.", _DTYPE_NOTE) from exc

    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=bool(spec.spec.get("trust_remote_code")))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {
        "torch_dtype": load_dtype(),
        "low_cpu_mem_usage": True,
        "trust_remote_code": bool(spec.spec.get("trust_remote_code")),
    }
    quant = quantization_config()
    if spec.spec.get("quantization") == "nf4" and quant is None:
        raise ModelNotReady("NF4 runtime is unavailable.", "Install CUDA-enabled torch, transformers, accelerate and bitsandbytes. The full precision model will not be loaded as a substitute.")
    if quant is not None:
        kwargs["quantization_config"] = quant
        kwargs.pop("torch_dtype", None)

    if torch.cuda.is_available():
        offload_dir = settings.data_dir / "offload"
        offload_dir.mkdir(parents=True, exist_ok=True)
        kwargs["offload_folder"] = str(offload_dir)
        if gpu_mode() == "split":
            count = torch.cuda.device_count()
            if count >= 2:
                kwargs["device_map"] = "auto"
                kwargs["max_memory"] = {0: "14GiB", 1: "14GiB", "cpu": "24GiB"}
            else:
                kwargs["device_map"] = "cuda:0"
                kwargs["max_memory"] = {0: "14GiB", "cpu": "24GiB"}
        else:
            kwargs["device_map"] = pick_device(gpu_index)
            kwargs["max_memory"] = {gpu_index: "14GiB", "cpu": "24GiB"}
    else:
        kwargs["device_map"] = pick_device(0) if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(str(path), **kwargs)
    model.eval()
    device = str(model.device) if not hasattr(model, "hf_device_map") else str(pick_device(gpu_index))
    return CausalLMHandle(model=model, tokenizer=tokenizer, device=device, repo=spec.repo)


def input_device(model: Any) -> Any:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return getattr(model, "device", "cpu")


def generate_chat(
    handle: CausalLMHandle,
    messages: list[dict],
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.08,
) -> str:
    torch = require_torch()
    tok, model = handle.tokenizer, handle.model
    if getattr(tok, "chat_template", None):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\n\nASSISTANT:"
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=24576)
    inputs = {k: v.to(input_device(model)) for k, v in inputs.items()}
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "temperature": max(0.01, temperature),
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tok.pad_token_id or tok.eos_token_id,
    }
    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[-1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def load_seq2seq(key: str, gpu_index: int = 0):
    """Load a small seq2seq model (grammar/summarizer/writer) with offloading."""
    torch = require_torch()
    path = snapshot_path(key)
    spec = manager.get_spec(key)
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except Exception as exc:  # noqa: BLE001
        raise ModelNotReady("transformers is not installed.", _DTYPE_NOTE) from exc
    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=bool(spec.spec.get("trust_remote_code")))
    kwargs: dict[str, Any] = {
        "torch_dtype": load_dtype(),
        "low_cpu_mem_usage": True,
        "trust_remote_code": bool(spec.spec.get("trust_remote_code")),
    }
    if torch.cuda.is_available():
        offload_dir = settings.data_dir / "offload"
        offload_dir.mkdir(parents=True, exist_ok=True)
        kwargs["offload_folder"] = str(offload_dir)
        kwargs["device_map"] = pick_device(gpu_index)
        kwargs["max_memory"] = {gpu_index: "14GiB", "cpu": "24GiB"}
    model = AutoModelForSeq2SeqLM.from_pretrained(str(path), **kwargs)
    model.eval()
    return CausalLMHandle(model=model, tokenizer=tokenizer, device=str(pick_device(gpu_index)), repo=spec.repo)


def generate_seq2seq(handle: CausalLMHandle, text: str, *, max_new_tokens: int = 512, min_new_tokens: int = 0) -> str:
    torch = require_torch()
    tok, model = handle.tokenizer, handle.model
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(input_device(model)) for k, v in inputs.items()}
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "early_stopping": True,
        "pad_token_id": tok.pad_token_id or tok.eos_token_id,
    }
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    return tok.decode(out[0], skip_special_tokens=True).strip()


def memory_plan() -> dict:
    """Declarative VRAM/RAM budget for the dual-T4 deployment (no torch needed)."""
    mode = gpu_mode()
    return {
        "gpu_mode": mode,
        "offload_folder": str(settings.data_dir / "offload"),
        "allocations": (
            [
                {"gpu": 0, "model": "humanizer (12B Q4)", "budget_gib": 14, "role": "generator shard"},
                {"gpu": 1, "model": "humanizer (12B Q4) + detector", "budget_gib": 14, "role": "generator shard + discriminator"},
            ]
            if mode == "split"
            else [
                {"gpu": 0, "model": "humanizer 12B (Q4) or Bonsai 8B (ternary GGUF)", "budget_gib": 14, "role": "generator"},
                {"gpu": 1, "model": "detector / LLM judge + Bonsai 8B service", "budget_gib": 14, "role": "discriminator + tools"},
            ]
        ),
        "cpu_ram_cap_gib": 24,
        "notes": [
            "12B loads in NF4 with fp16 compute (T4 has no bf16); excess layers offload to data/offload on NVMe.",
            "Bonsai 8B ternary weights are ~1.2 GB; llama.cpp runs it with Q4_0 KV cache (cache-type-k/v q4_0), so a 32k-128k context fits alongside the detector.",
            "Grammar, Summarizer and Writer use separate Bonsai checkpoints; each can be pinned to its own llama-server endpoint and KV cache budget.",
        ],
    }


def free_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
