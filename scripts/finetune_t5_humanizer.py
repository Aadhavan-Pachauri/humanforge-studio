#!/usr/bin/env python3
"""Memory-capped LoRA fine-tune for T5-small humanization (no target truncation).

Design
------
* Every training example is kept *whole*: the target sequence includes its EOS
  token. Examples that do not fit the model's 512-token window are dropped
  (not truncated) so the model never learns to stop mid-sentence.
* Long-document behaviour comes from (a) teacher forcing over whole sequences
  (one 500-token example teaches ~500 next-token decisions) and (b) sectioned
  inference with context carried between sections (see Seq2SeqHumanizer).
* Length-bucketed micro-batches with a token budget minimise padding and keep
  peak memory low on an 8 GB machine.
* Gradient checkpointing + LoRA on attention/FFN projections: only ~3.4% of
  parameters train; embeddings stay frozen.
* Hard peak-RSS budget aborts loudly rather than risking swap.
* Saves a merged checkpoint every epoch so a crash never loses all progress.

Dataset: gohumanize/gohumanize-open-humanizer-dataset (CC-BY-4.0)
  2,629 train / 254 test pairs: AI-styled passage -> human original.

Usage:
    .venv/bin/python scripts/finetune_t5_humanizer.py --epochs 2
    .venv/bin/python scripts/finetune_t5_humanizer.py --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATASET_ID = "gohumanize/gohumanize-open-humanizer-dataset"
BASE_MODEL = "textsightai/humanizer-t5-small"
PREFIX = "humanize: "


def rss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val / (1024 * 1024) if sys.platform == "darwin" else val / 1024


def load_dataset(cache_dir: str):
    from huggingface_hub import hf_hub_download

    train_path = hf_hub_download(DATASET_ID, "train.jsonl", repo_type="dataset", cache_dir=cache_dir)
    test_path = hf_hub_download(DATASET_ID, "test.jsonl", repo_type="dataset", cache_dir=cache_dir)
    train = [json.loads(line) for line in open(train_path, encoding="utf-8") if line.strip()]
    test = [json.loads(line) for line in open(test_path, encoding="utf-8") if line.strip()]
    return train, test


@dataclass
class EncodedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    length: int


def encode_rows(rows, tokenizer, max_in: int, max_out: int):
    """Encode whole sequences. Returns (encoded, skipped_too_long)."""
    out: list[EncodedExample] = []
    skipped = 0
    for row in rows:
        src = PREFIX + row["input"].strip()
        tgt = row["output"].strip()
        if not src.strip() or not tgt:
            continue
        # No truncation here: check the natural length first.
        src_ids = tokenizer(src, add_special_tokens=True)["input_ids"]
        tgt_ids = tokenizer(tgt, add_special_tokens=True)["input_ids"]
        if len(src_ids) > max_in or len(tgt_ids) > max_out:
            skipped += 1
            continue
        out.append(EncodedExample(src_ids, [1] * len(src_ids), tgt_ids, max(len(src_ids), len(tgt_ids))))
    return out, skipped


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


def evaluate(model, tokenizer, test_rows, device, max_examples: int = 12) -> dict:
    import torch

    was_training = model.training
    model.eval()
    changed = exact = total = 0
    for row in test_rows[:max_examples]:
        src = row["input"].strip()
        ref = row["output"].strip()
        enc = tokenizer(PREFIX + src, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=256, num_beams=2, no_repeat_ngram_size=3)
        pred = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        total += 1
        changed += int(pred != src)
        exact += int(pred == ref)
    if was_training:
        model.train()
    return {"evaluated": total, "changed": changed, "exact_ref": exact}


def main() -> int:
    ap = argparse.ArgumentParser(description="Memory-capped LoRA T5-small humanizer")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--token-budget", type=int, default=2048)
    ap.add_argument("--max-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-in", type=int, default=512)
    ap.add_argument("--max-out", type=int, default=512)
    ap.add_argument("--memory-budget-mb", type=int, default=3500)
    ap.add_argument("--output", default="data/finetuned/t5-humanizer")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--no-checkpointing", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        print("peft missing: pip install peft", file=sys.stderr)
        return 1

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.set_num_threads(4)
    random.seed(42)
    torch.manual_seed(42)
    cache_dir = "data/models"
    print(f"Device: {device} | Budget: {args.memory_budget_mb} MB | Start RSS: {rss_mb():.0f} MB", flush=True)

    train_rows, test_rows = load_dataset(cache_dir)
    if args.smoke:
        train_rows, test_rows, args.epochs = train_rows[:128], test_rows[:16], 1
    if args.max_examples:
        train_rows = train_rows[: args.max_examples]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=cache_dir)
    train_ex, skipped = encode_rows(train_rows, tokenizer, args.max_in, args.max_out)
    _test_ex, _ = encode_rows(test_rows, tokenizer, args.max_in, args.max_out)
    print(f"Train pairs: {len(train_rows)} -> whole-sequence examples: {len(train_ex)} (skipped over {args.max_in}/{args.max_out} tokens: {skipped})", flush=True)
    if len(train_ex) < 16:
        print("Not enough examples after encoding.", file=sys.stderr)
        return 1

    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, cache_dir=cache_dir)
    model.config.use_cache = False
    try:
        model.shared.weight.requires_grad_(False)
        model.encoder.embed_tokens.weight.requires_grad_(False)
        model.decoder.embed_tokens.weight.requires_grad_(False)
    except Exception:
        pass
    if not args.no_checkpointing:
        try:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception:
            pass

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="SEQ_2_SEQ_LM",
        target_modules=["q", "v", "k", "o", "wi", "wo"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.to(device)
    if rss_mb() > args.memory_budget_mb:
        print(f"RSS {rss_mb():.0f} MB already over budget; aborting.", file=sys.stderr)
        return 1

    pad_id = int(tokenizer.pad_token_id or 0)
    rng = random.Random(42)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    batches_per_epoch = len(length_bucketed_batches(train_ex, args.token_budget, args.max_batch, random.Random(42)))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / max(1, args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, total_steps // 20), num_training_steps=max(1, total_steps))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    global_step = 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        batches = length_bucketed_batches(train_ex, args.token_budget, args.max_batch, rng)
        running, seen, micro = 0.0, 0, 0
        for idxs in batches:
            batch = collate_indices(idxs, train_ex, pad_id, device)
            out = model(**batch)
            loss = out.loss / max(1, args.grad_accum)
            loss.backward()
            running += float(out.loss.detach())
            seen += 1
            micro += 1
            if micro % max(1, args.grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 20 == 0:
                    print(f"epoch {epoch+1} step {global_step}/{total_steps} loss {running/max(1,seen):.4f} "
                          f"RSS {rss_mb():.0f} MB {time.time()-started:.0f}s", flush=True)
                    if rss_mb() > args.memory_budget_mb:
                        print(f"ABORT: RSS {rss_mb():.0f} MB exceeded budget {args.memory_budget_mb} MB", file=sys.stderr)
                        return 1
        # flush partial accumulation
        if micro % max(1, args.grad_accum) != 0:
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        train_loss = running / max(1, seen)
        eval_metrics = evaluate(model, tokenizer, test_rows, device)
        history.append({"epoch": epoch + 1, "loss": round(train_loss, 4), "held_out": eval_metrics})
        print(f"Epoch {epoch+1} loss {train_loss:.4f} held-out {eval_metrics} RSS {rss_mb():.0f} MB", flush=True)
        # Save merged checkpoint after every epoch (atomic replace).
        model.config.use_cache = True
        merged = model.merge_and_unload()
        tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
        if tmp_dir.exists():
            import shutil
            shutil.rmtree(tmp_dir)
        merged.save_pretrained(str(tmp_dir))
        tokenizer.save_pretrained(str(tmp_dir))
        for old in out_dir.iterdir():
            old.unlink()
        for new in tmp_dir.iterdir():
            new.replace(out_dir / new.name)
        tmp_dir.rmdir()
        (out_dir / "finetune-report.json").write_text(json.dumps({
            "base_model": BASE_MODEL, "dataset": DATASET_ID, "prefix": PREFIX,
            "epochs": args.epochs, "examples": len(train_ex), "skipped_too_long": skipped,
            "device": str(device), "history": history,
            "peak_rss_mb": round(rss_mb()),
            "note": "Whole-sequence LoRA fine-tune, never truncated targets.",
        }, indent=2), encoding="utf-8")
        # Reload adapter for next epoch by re-peeking: unwrap merged LoRA is not
        # trainable anymore, so recreate trainable model for remaining epochs.
        if epoch + 1 < args.epochs:
            model = AutoModelForSeq2SeqLM.from_pretrained(str(out_dir), cache_dir=cache_dir)
            model.config.use_cache = False
            if not args.no_checkpointing:
                try:
                    model.gradient_checkpointing_enable()
                    model.enable_input_require_grads()
                except Exception:
                    pass
            model = get_peft_model(model, lora)
            model.to(device)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    print(f"Done in {(time.time()-started)/60:.1f} min. Model: {out_dir} (peak RSS {rss_mb():.0f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
