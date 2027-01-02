#!/usr/bin/env python3
"""Custom SFT: LoRA fine-tune a copy of danibor/flan-t5-base-humanizer.

Dataset: built by scripts/build_humanizer_sft_dataset.py from authentic human
originals (goHumanize open dataset + jialinyyzz/humanizer-data redistributable
tier). The cached HF base weights are never modified; output goes to
``data/finetuned/flan-t5-base-humanizer`` and is selectable in the UI.

Architecture note: flan-t5-base is already an encoder-decoder seq2seq
transformer (not a decoder-only LLM). Humanizers of this family are the same
T5/BART architecture; what changes behaviour is the supervised data, the
trained weights and decoding. Here LoRA r=32/alpha=64 is applied to every
attention and FFN projection (q,k,v,o,wi,wo), embeddings stay frozen, and the
adapter is merged into a normal T5 checkpoint after each epoch.

Safety on an 8 GB Mac: whole pairs only (no truncation), token-budget batches,
gradient checkpointing, RSS budget, MPS watermark caps, checkpoint per epoch.

Usage:
    .venv/bin/python scripts/finetune_flan_t5_base_humanizer.py --smoke
    .venv/bin/python scripts/finetune_flan_t5_base_humanizer.py --epochs 1
    .venv/bin/python scripts/finetune_flan_t5_base_humanizer.py --epochs 1 \\
        --init-from data/finetuned/flan-t5-base-humanizer
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import resource
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Bound Metal allocations before torch is imported (both ratios must be set).
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.75")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE_MODEL = "danibor/flan-t5-base-humanizer"
DEFAULT_TRAIN = "data/training_data/humanizer_sft_train.jsonl"
DEFAULT_VAL = "data/training_data/humanizer_sft_val.jsonl"
DEFAULT_OUTPUT = "data/finetuned/flan-t5-base-humanizer"


def rss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val / (1024 * 1024) if sys.platform == "darwin" else val / 1024


def resolve_base(init_from: str | None) -> Path:
    if init_from:
        p = Path(init_from).expanduser()
        if not p.is_absolute():
            p = ROOT / p
        if not (p / "config.json").is_file():
            raise FileNotFoundError(f"--init-from checkpoint not found: {p}")
        return p
    snaps = sorted(glob.glob(str(ROOT / "data/models/models--danibor--flan-t5-base-humanizer/snapshots/*")))
    for snap in reversed(snaps):
        if (Path(snap) / "model.safetensors").is_file():
            return Path(snap)
    # Cloud fallback: download the public base checkpoint from Hugging Face.
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(BASE_MODEL, cache_dir=str(ROOT / "data/models"))
    )


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def encode_rows(rows: list[dict], tokenizer, max_in: int, max_out: int):
    """Encode whole pairs; skip anything over the limits (never truncate)."""
    out: list[EncodedExample] = []
    skipped = 0
    for row in rows:
        # Support both the original {input, output} rows and the change-conditioned
        # {training_input, training_output, ai_input, human_output} rows.
        src = str(row.get("training_input") or row.get("input", "")).strip()
        tgt = str(row.get("training_output") or row.get("output", "")).strip()
        if not src or not tgt:
            continue
        src_ids = tokenizer(src, add_special_tokens=True)["input_ids"]
        tgt_ids = tokenizer(tgt, add_special_tokens=True)["input_ids"]
        if len(src_ids) > max_in or len(tgt_ids) > max_out:
            skipped += 1
            continue
        out.append(EncodedExample(src_ids, [1] * len(src_ids), tgt_ids, max(len(src_ids), len(tgt_ids))))
    return out, skipped


@dataclass
class EncodedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    length: int


def length_bucketed_batches(examples: list[EncodedExample], token_budget: int, max_batch: int, rng: random.Random):
    order = sorted(range(len(examples)), key=lambda i: examples[i].length)
    batches: list[list[int]] = []
    bucket: list[int] = []
    bucket_max = 0
    for idx in order:
        n = len(bucket) + 1
        new_max = max(bucket_max, examples[idx].length)
        if bucket and (n > max_batch or n * new_max > token_budget):
            batches.append(bucket)
            bucket, bucket_max = [], 0
        bucket.append(idx)
        bucket_max = max(bucket_max, examples[idx].length)
    if bucket:
        batches.append(bucket)
    rng.shuffle(batches)
    return batches


def collate_indices(indices, examples, pad_id, device):
    import torch

    max_in = max(len(examples[i].input_ids) for i in indices)
    max_out = max(len(examples[i].labels) for i in indices)
    input_ids, attn, labels = [], [], []
    for i in indices:
        ex = examples[i]
        input_ids.append(ex.input_ids + [pad_id] * (max_in - len(ex.input_ids)))
        attn.append(ex.attention_mask + [0] * (max_in - len(ex.attention_mask)))
        labels.append(ex.labels + [-100] * (max_out - len(ex.labels)))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attn, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def evaluate(model, tokenizer, rows: list[dict], device, max_examples: int = 16) -> dict:
    import torch

    was_training = model.training
    model.eval()
    changed = exact = total = 0
    samples = []
    for row in rows[:max_examples]:
        src = str(row.get("training_input") or row["input"]).strip()
        ref = str(row.get("training_output") or row["output"]).strip()
        enc = tokenizer(src, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            gen = model.generate(
                **enc, max_new_tokens=256, num_beams=2, no_repeat_ngram_size=3, early_stopping=True,
            )
        pred = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        total += 1
        changed += int(pred != src)
        exact += int(pred == ref)
        if len(samples) < 4:
            samples.append({"source": src[:260], "prediction": pred[:360], "reference": ref[:260]})
    if was_training:
        model.train()
    return {"evaluated": total, "changed": changed, "exact_ref": exact, "samples": samples}


def make_model(base_path: Path, tokenizer, device, lora_r: int, lora_alpha: int, checkpointing: bool,
               adapter_dir: Path | None = None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForSeq2SeqLM

    model = AutoModelForSeq2SeqLM.from_pretrained(str(base_path))
    model.config.use_cache = False
    try:
        model.shared.weight.requires_grad_(False)
        model.encoder.embed_tokens.weight.requires_grad_(False)
        model.decoder.embed_tokens.weight.requires_grad_(False)
    except Exception:  # noqa: BLE001
        pass
    if checkpointing:
        try:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception:  # noqa: BLE001
            pass
    if adapter_dir is not None:
        # Continue training an existing (possibly expanded) LoRA adapter.
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
        if checkpointing:
            try:
                model.base_model.model.enable_input_require_grads()
            except Exception:  # noqa: BLE001
                pass
        model.to(device)
        return model, None
    lora = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
        task_type="SEQ_2_SEQ_LM",
        target_modules=["q", "v", "k", "o", "wi_0", "wi_1", "wo"],
    )
    model = get_peft_model(model, lora)
    model.to(device)
    return model, lora


def main() -> int:
    ap = argparse.ArgumentParser(description="Custom SFT for a T5-base humanizer copy")
    ap.add_argument("--train-file", default=DEFAULT_TRAIN)
    ap.add_argument("--val-file", default=DEFAULT_VAL)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--token-budget", type=int, default=1024, help="max sum of max-side tokens per microbatch")
    ap.add_argument("--max-batch", type=int, default=2, help="2 keeps MPS activation memory under the 8 GB cap")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-in", type=int, default=320)
    ap.add_argument("--max-out", type=int, default=320)
    ap.add_argument("--memory-budget-mb", type=int, default=3500)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--init-from", default="", help="Continue from a saved merged checkpoint")
    ap.add_argument("--lora-adapter", default="", help="Train an existing PEFT LoRA adapter on --init-from (uses adapter rank/config)")
    ap.add_argument("--save-adapter", default="", help="Save the trained LoRA adapter (before merging) to this directory")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--min-examples", type=int, default=16, help="Abort if fewer usable examples remain after encoding")
    ap.add_argument("--max-steps", type=int, default=0, help="Stop after this many optimizer steps per epoch (0 = full epoch)")
    ap.add_argument("--no-checkpointing", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")

    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    torch.set_num_threads(4)
    random.seed(42)
    torch.manual_seed(42)

    init_from = args.init_from.strip() or None
    base_path = resolve_base(init_from)
    tokenizer_path = base_path if init_from else resolve_base(None)
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    print(f"Device: {device} | Weights from: {base_path} | Budget: {args.memory_budget_mb} MB | Start RSS: {rss_mb():.0f} MB", flush=True)

    train_path = Path(args.train_file)
    val_path = Path(args.val_file)
    if not train_path.is_absolute():
        train_path = ROOT / train_path
    if not val_path.is_absolute():
        val_path = ROOT / val_path
    if not train_path.is_file():
        print(f"Training file missing: {train_path}. Run scripts/build_humanizer_sft_dataset.py first.", file=sys.stderr)
        return 1
    train_rows = load_rows(train_path)
    val_rows = load_rows(val_path) if val_path.is_file() else []
    if args.smoke:
        train_rows, val_rows, args.epochs = train_rows[:96], val_rows[:8], 1
    if args.max_examples:
        train_rows = train_rows[: args.max_examples]

    train_ex, skipped = encode_rows(train_rows, tokenizer, args.max_in, args.max_out)
    print(f"Train pairs: {len(train_rows)} -> whole-sequence examples: {len(train_ex)} (skipped: {skipped})", flush=True)
    if len(train_ex) < max(1, args.min_examples):
        print(f"Not enough examples after encoding ({len(train_ex)} < {args.min_examples}).", file=sys.stderr)
        return 1
    val_ok = [
        r for r in val_rows
        if len(tokenizer(str(r.get("training_input") or r["input"]), add_special_tokens=True)["input_ids"]) <= args.max_in
    ]

    adapter_path = None
    if args.lora_adapter.strip():
        adapter_path = Path(args.lora_adapter).expanduser()
        if not adapter_path.is_absolute():
            adapter_path = ROOT / adapter_path
        if not (adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(f"--lora-adapter not found: {adapter_path}")
        if not init_from:
            raise SystemExit("--lora-adapter needs --init-from pointing at the base checkpoint it was built on.")
    model, lora = make_model(
        base_path, tokenizer, device, args.lora_r, args.lora_alpha, not args.no_checkpointing,
        adapter_dir=adapter_path,
    )
    model.print_trainable_parameters()
    if adapter_path is not None:
        print(f"LoRA adapter: {adapter_path} (rank/config from adapter_config.json)", flush=True)
    if rss_mb() > args.memory_budget_mb:
        print(f"RSS {rss_mb():.0f} MB already over budget; aborting.", file=sys.stderr)
        return 1

    pad_id = int(tokenizer.pad_token_id or 0)
    rng = random.Random(42)
    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    history: list[dict] = []

    for epoch in range(args.epochs):
        model.train()
        batches = length_bucketed_batches(train_ex, args.token_budget, args.max_batch, rng)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
        steps_per_epoch = max(1, math.ceil(len(batches) / max(1, args.grad_accum)))
        if args.max_steps:
            steps_per_epoch = min(steps_per_epoch, args.max_steps)
        sched = get_linear_schedule_with_warmup(
            opt, num_warmup_steps=max(1, steps_per_epoch // 20), num_training_steps=steps_per_epoch,
        )
        running, seen, micro, step = 0.0, 0, 0, 0
        for idxs in batches:
            batch = collate_indices(idxs, train_ex, pad_id, device)
            out = model(**batch)
            (out.loss / max(1, args.grad_accum)).backward()
            running += float(out.loss.detach())
            seen += 1
            micro += 1
            if micro % max(1, args.grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    if device.type == "mps":
                        torch.mps.empty_cache()
                    elapsed = time.time() - started
                    rate = elapsed / max(1, step)
                    mps_note = ""
                    if device.type == "mps":
                        mps_note = f" MPS {torch.mps.current_allocated_memory() / 1e9:.2f}GB"
                    print(
                        f"epoch {epoch+1} step {step}/{steps_per_epoch} loss {running/max(1,seen):.4f} "
                        f"RSS {rss_mb():.0f} MB{mps_note} {elapsed:.0f}s (~{rate:.2f}s/step, eta {(steps_per_epoch-step)*rate:.0f}s)",
                        flush=True,
                    )
                    if rss_mb() > args.memory_budget_mb:
                        print(f"ABORT: RSS {rss_mb():.0f} MB exceeded budget {args.memory_budget_mb} MB", file=sys.stderr)
                        return 1
                if args.max_steps and step >= args.max_steps:
                    break
            if args.max_steps and step >= args.max_steps:
                break
        if micro % max(1, args.grad_accum) != 0:
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if device.type == "mps":
            torch.mps.empty_cache()
        train_loss = running / max(1, seen)
        eval_metrics = evaluate(model, tokenizer, val_ok, device)
        if device.type == "mps":
            torch.mps.empty_cache()
        history.append({
            "epoch": epoch + 1, "loss": round(train_loss, 4),
            "held_out": {k: v for k, v in eval_metrics.items() if k != "samples"},
        })
        print(
            f"Epoch {epoch+1} loss {train_loss:.4f} | held-out changed {eval_metrics['changed']}/{eval_metrics['evaluated']} "
            f"| RSS {rss_mb():.0f} MB | elapsed {(time.time()-started)/60:.1f} min",
            flush=True,
        )
        for s in eval_metrics["samples"]:
            print("  HELD-OUT SOURCE:", s["source"].replace("\n", " ")[:200], flush=True)
            print("  HELD-OUT PRED  :", s["prediction"].replace("\n", " ")[:300], flush=True)
        # Optionally persist the trained LoRA adapter so future runs can
        # continue/expand it without factorising merged weights.
        saved_adapter = ""
        if args.save_adapter.strip():
            adapter_out = Path(args.save_adapter).expanduser()
            if not adapter_out.is_absolute():
                adapter_out = ROOT / adapter_out
            adapter_out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(adapter_out))
            saved_adapter = str(adapter_out)
            print(f"Saved LoRA adapter: {adapter_out}", flush=True)
        # Merge LoRA and save a normal T5 checkpoint atomically.
        model.config.use_cache = True
        merged = model.merge_and_unload()
        tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        merged.save_pretrained(str(tmp_dir))
        tokenizer.save_pretrained(str(tmp_dir))
        for old in out_dir.iterdir():
            if old.is_file():
                old.unlink()
        for new in tmp_dir.iterdir():
            new.replace(out_dir / new.name)
        tmp_dir.rmdir()
        report = {
            "base_model": BASE_MODEL, "init_from": init_from, "train_file": args.train_file,
            "val_file": args.val_file, "examples": len(train_ex), "epochs": args.epochs,
            "max_in": args.max_in, "max_out": args.max_out, "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha, "lr": args.lr, "grad_accum": args.grad_accum,
            "lora_adapter": str(adapter_path) if adapter_path is not None else "",
            "saved_adapter": saved_adapter,
            "device": str(device), "history": history, "held_out_samples": eval_metrics["samples"],
            "peak_rss_mb": round(rss_mb()), "elapsed_min": round((time.time() - started) / 60, 1),
            "note": "Custom SFT, whole-sequence LoRA on a copy; merged checkpoint; targets never truncated.",
        }
        (out_dir / "finetune-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if epoch + 1 < args.epochs:
            model, lora = make_model(out_dir, tokenizer, device, args.lora_r, args.lora_alpha, not args.no_checkpointing)

    print(f"Done in {(time.time()-started)/60:.1f} min. Model: {out_dir} (peak RSS {rss_mb():.0f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
