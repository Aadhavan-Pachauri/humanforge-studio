#!/usr/bin/env python3
"""Expand a saved PEFT LoRA adapter to a larger rank (e.g. r=64 -> r=128).

The trained r=64 adapter weights are copied verbatim into the first 64 ranks
of a fresh r=128 adapter (alpha doubled to keep scale alpha/r = 2.0). Extra
ranks 64..127 keep PEFT's fresh random A and zero B so they receive gradients
after the first step. Base + expanded adapter reproduces the old model before
training (verified by logit difference).

Usage:
  .venv/bin/python scripts/expand_saved_lora.py \
      --base data/finetuned/change-humanizer-t5-base \
      --adapter data/finetuned/style-lora-r64-stack2-v2 \
      --target-checkpoint data/finetuned/stack2-humanizer-t5-base \
      --output data/finetuned/stack2-lora-r128 --rank 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/finetuned/change-humanizer-t5-base")
    ap.add_argument("--adapter", default="data/finetuned/style-lora-r64-stack2-v2")
    ap.add_argument("--target-checkpoint", default="data/finetuned/stack2-humanizer-t5-base")
    ap.add_argument("--output", default="data/finetuned/stack2-lora-r128")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--alpha", type=int, default=256)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    base_dir = ROOT / args.base
    adapter_dir = ROOT / args.adapter
    target_dir = ROOT / args.target_checkpoint
    out_dir = ROOT / args.output
    torch.set_num_threads(4)
    torch.manual_seed(7)

    old_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    old_rank = int(old_cfg["r"])
    old_alpha = int(old_cfg["lora_alpha"])
    old_modules = old_cfg.get("target_modules") or ["q", "k", "v", "o", "wo", "wi_0", "wi_1"]
    if args.rank < old_rank:
        raise SystemExit("new rank must be >= old rank")
    if abs((args.alpha / args.rank) - (old_alpha / old_rank)) > 1e-6:
        raise SystemExit("keep alpha/rank equal to the old adapter so copied weights need no rescaling")
    old_sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    print(f"old adapter r={old_rank} alpha={old_alpha} -> new r={args.rank} alpha={args.alpha}; modules={len(old_modules)}", flush=True)

    base_model = AutoModelForSeq2SeqLM.from_pretrained(str(base_dir))
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM, target_modules=list(old_modules),
    )
    model = get_peft_model(base_model, lora)
    state = model.state_dict()
    copied_a = copied_b = 0
    for key, tensor in old_sd.items():
        if ".lora_A.weight" in key:
            new_key = key.replace(".lora_A.weight", ".lora_A.default.weight")
            state[new_key][:old_rank, :] = tensor.to(state[new_key].dtype)
            copied_a += 1
        elif ".lora_B.weight" in key:
            new_key = key.replace(".lora_B.weight", ".lora_B.default.weight")
            state[new_key][:, :old_rank] = tensor.to(state[new_key].dtype)
            copied_b += 1
        else:
            print("skip non-LoRA key", key)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"copied A={copied_a} B={copied_b}; missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if copied_a == 0 or copied_a != copied_b:
        raise SystemExit("adapter key mapping failed")
    model.eval()

    if not args.skip_verify:
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
        prompt = (
            'Rewrite this text changing about 100% of its words (rewrite whole sentences): '
            'Use plain, everyday human word choices; avoid AI-sounding words such as "delve", '
            '"leverage", "tapestry" and "furthermore".\n'
            "Artificial intelligence is rapidly becoming a fundamental technology to transform modern global infrastructure."
        )
        enc = tokenizer(prompt, return_tensors="pt")
        labels = enc["input_ids"].clone()
        with torch.inference_mode():
            logits_new = model(**enc, labels=labels).logits.float()
            ref_model = AutoModelForSeq2SeqLM.from_pretrained(str(target_dir)).eval()
            logits_ref = ref_model(**enc, labels=labels).logits.float()
        max_diff = float((logits_new - logits_ref).abs().max())
        print(f"verification vs {target_dir.name}: max|dlogit|={max_diff:.6f}", flush=True)
        if max_diff > 5e-3:
            raise SystemExit("expanded adapter does not reproduce the current checkpoint")
        del ref_model

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    nb = model.get_nb_trainable_parameters()
    metadata = {
        "base_checkpoint": str(base_dir), "from_adapter": str(adapter_dir),
        "old_rank": old_rank, "new_rank": args.rank, "new_alpha": args.alpha,
        "target_modules": list(old_modules), "copied_A": copied_a, "copied_B": copied_b,
        "trainable_parameters": int(nb[0]), "total_parameters": int(nb[1]),
        "method": "copy old r=64 weights into ranks 0..63; fresh PEFT-init capacity in ranks 64..127; identical alpha/r scale",
    }
    (out_dir / "expansion.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Saved expanded adapter:", out_dir, "trainable", f"{nb[0]:,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
