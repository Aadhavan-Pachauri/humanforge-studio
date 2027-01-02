#!/usr/bin/env python3
"""Reconstruct the current style LoRA from merged weights and expand it.

Earlier SFT runs used LoRA (r=32, alpha=64, target modules q,k,v,o,wo) on top
of data/finetuned/change-humanizer-t5-base and saved only the merged
checkpoint data/finetuned/style-humanizer-t5-base (no adapter files). The
delta W_style - W_change is therefore exactly the trained LoRA update: SVD of
each changed weight matrix shows numerical rank <= 32 (33rd singular value
~4e-6 relative).

This script:
  1. computes dW = W_style_v1 - W_change for every adapted module and factors
     it with SVD (rank <= 32);
  2. creates a PEFT LoRA adapter with the requested larger rank (default 64)
     and expanded target coverage (q,k,v,o,wo,wi_0,wi_1 — note T5 uses wi_0
     and wi_1 for its gated FFN, which the old "wi" target never matched);
  3. places the exact old update in the first 32 ranks (scaled by sqrt(r/alpha)
     so alpha/r scaling reproduces dW) and keeps fresh PEFT-initialised random
     A + zero B in the new ranks so the new capacity actually receives
     gradients; brand-new modules (wi_0/wi_1) keep standard PEFT init;
  4. verifies that base + expanded adapter reproduces the style-v1 forward
     pass (max abs logit difference) before saving the adapter.

Usage:
    .venv/bin/python scripts/expand_lora_from_merged.py \
        --base data/finetuned/change-humanizer-t5-base \
        --target data/finetuned/style-humanizer-t5-base \
        --output data/finetuned/style-lora-r64 --rank 64 --alpha 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODULES = ["q", "k", "v", "o", "wo", "wi_0", "wi_1"]
DIFF_SUFFIXES = (
    "SelfAttention.q.weight", "SelfAttention.k.weight", "SelfAttention.v.weight", "SelfAttention.o.weight",
    "EncDecAttention.q.weight", "EncDecAttention.k.weight", "EncDecAttention.v.weight", "EncDecAttention.o.weight",
    "DenseReluDense.wo.weight",
)


def _adapter_key(weight_key: str, which: str) -> str:
    # e.g. encoder.block.0.layer.0.SelfAttention.q.weight
    #   -> base_model.model.encoder.block.0.layer.0.SelfAttention.q.lora_A.weight
    return weight_key[: -len(".weight")] + f".lora_{which}.default.weight"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/finetuned/change-humanizer-t5-base")
    ap.add_argument("--target", default="data/finetuned/style-humanizer-t5-base")
    ap.add_argument("--output", default="data/finetuned/style-lora-r64")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--modules", nargs="+", default=DEFAULT_MODULES)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    base_dir = ROOT / args.base
    target_dir = ROOT / args.target
    out_dir = ROOT / args.output
    torch.set_num_threads(4)
    torch.manual_seed(7)

    base_sd = load_file(str(base_dir / "model.safetensors"))
    target_sd = load_file(str(target_dir / "model.safetensors"))
    if set(base_sd) != set(target_sd):
        raise SystemExit("Base and target checkpoints have different keys; cannot reconstruct LoRA delta.")

    delta_keys = []
    for key in base_sd:
        if not key.endswith(tuple(DIFF_SUFFIXES)):
            continue
        if not torch.equal(base_sd[key], target_sd[key]):
            delta_keys.append(key)
    print(f"adapted modules found in delta: {len(delta_keys)} (rank -> {args.rank}, alpha -> {args.alpha})", flush=True)

    # Build PEFT model on the base checkpoint to get correct config + fresh init.
    print("loading base model + PEFT wrapper (CPU)...", flush=True)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(str(base_dir))
    lora_cfg = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM, target_modules=args.modules,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.print_trainable_parameters()

    # PEFT module names use "base_model.model." prefix.
    state = peft_model.state_dict()
    scale = float(args.alpha) / float(args.rank)
    # PEFT adds scale * (B @ A); we need B @ A = dW / scale.
    shrink = scale ** -0.5

    for index, key in enumerate(delta_keys, start=1):
        delta = (target_sd[key].float() - base_sd[key].float())
        out_features, in_features = delta.shape
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        k = min(32, args.rank, int(s.numel()))
        a_key = "base_model.model." + _adapter_key(key, "A")
        b_key = "base_model.model." + _adapter_key(key, "B")
        if a_key not in state or b_key not in state:
            raise SystemExit(f"Adapter keys missing for {key}: {a_key} / {b_key}")
        a_new = state[a_key].clone()  # (r, in) fresh random
        b_new = state[b_key].clone()  # (out, r) zeros
        root_s = torch.sqrt(torch.clamp(s[:k], min=0.0))
        a_new[:k, :] = (root_s[:, None] * vh[:k, :]) * shrink
        b_new[:, :k] = (u[:, :k] * root_s[None, :]) * shrink
        # Extra ranks keep fresh random A and zero B, so they train after step 1.
        state[a_key] = a_new.to(state[a_key].dtype)
        state[b_key] = b_new.to(state[b_key].dtype)
        if index % 24 == 0:
            print(f"  factored {index}/{len(delta_keys)} modules", flush=True)

    missing_keys, unexpected_keys = peft_model.load_state_dict(state, strict=False)
    if missing_keys or unexpected_keys:
        print("load_state_dict notes:", len(missing_keys), len(unexpected_keys), flush=True)
    peft_model.eval()

    # Verification: base + expanded adapter must reproduce style-v1 logits.
    if not args.skip_verify:
        tokenizer = AutoTokenizer.from_pretrained(str(target_dir))
        prompt = (
            'Rewrite this text changing about 100% of its words (rewrite whole sentences): '
            'Use plain, everyday human word choices; avoid AI-sounding words such as "delve", '
            '"leverage", "tapestry" and "furthermore".\n'
            "Artificial intelligence is rapidly becoming a fundamental technology to transform modern global infrastructure."
        )
        enc = tokenizer(prompt, return_tensors="pt")
        labels = enc["input_ids"].clone()
        with torch.inference_mode():
            logits_base = peft_model(**enc, labels=labels).logits.float()
            ref_model = AutoModelForSeq2SeqLM.from_pretrained(str(target_dir)).eval()
            logits_ref = ref_model(**enc, labels=labels).logits.float()
        max_diff = float((logits_base - logits_ref).abs().max())
        mean_diff = float((logits_base - logits_ref).abs().mean())
        print(f"verification vs {target_dir.name}: max|dlogit|={max_diff:.6f} mean|dlogit|={mean_diff:.8f}", flush=True)
        if max_diff > 5e-3:
            raise SystemExit("Expanded adapter does not reproduce the current model; aborting.")
        del ref_model

    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir))
    nb = peft_model.get_nb_trainable_parameters()
    metadata = {
        "base_checkpoint": str(base_dir),
        "target_checkpoint": str(target_dir),
        "rank": args.rank, "alpha": args.alpha, "target_modules": args.modules,
        "reconstructed_rank": 32, "adapted_modules": len(delta_keys),
        "trainable_parameters": int(nb[0]), "total_parameters": int(nb[1]),
        "method": "SVD factorisation of delta W_target - W_base; old update in ranks 0..31, fresh capacity in ranks 32..r-1; wi_0/wi_1 newly adapted.",
    }
    (out_dir / "expansion.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Saved expanded adapter:", out_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
