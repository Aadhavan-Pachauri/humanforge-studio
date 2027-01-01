#!/usr/bin/env python3
"""SFT the RNN refinement block added on top of the custom T5 humanizer.

The T5 checkpoint (our phase-2 SFT copy) is frozen; only the BiGRU refiner and
its voice/strength/temperature control embeddings are trained, so this is a
small, memory-safe SFT that teaches the new module to rewrite encoder memory.

Data: data/training_data/humanizer_phase3_train.jsonl (diverse: goHumanize
modern/fiction/nonfiction + jialinyyzz formal + cleaned cive202 academic/technical).

Usage:
    .venv/bin/python scripts/train_rnn_refiner.py --smoke
    .venv/bin/python scripts/train_rnn_refiner.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.75")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.models.rnn_refiner import (  # noqa: E402
    VOICE_ID,
    RNNHumanizerModel,
    RNNRefiner,
    save_refiner,
    strength_bucket,
)

DEFAULT_BASE = "data/finetuned/flan-t5-base-humanizer"
DEFAULT_TRAIN = "data/training_data/humanizer_phase3_train.jsonl"
DEFAULT_OUTPUT = "data/finetuned/rnn-humanizer-t5-base"


def rss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val / (1024 * 1024) if sys.platform == "darwin" else val / 1024


def change_fraction(a: str, b: str) -> float:
    wa = [w for w in a.lower().split() if w.isalnum()]
    wb = [w for w in b.lower().split() if w.isalnum()]
    return 1.0 - SequenceMatcher(None, wa, wb, autojunk=False).ratio()


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for row in rows:
        src, tgt = str(row.get("input", "")).strip(), str(row.get("output", "")).strip()
        if not src or not tgt:
            continue
        voice = str(row.get("voice", "natural")).lower()
        out.append({
            "input": src,
            "output": tgt,
            "voice": voice if voice in VOICE_ID else "natural",
            "strength": strength_bucket(change_fraction(src, tgt) * 100),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--train", default=DEFAULT_TRAIN)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-in", type=int, default=320)
    ap.add_argument("--max-out", type=int, default=320)
    ap.add_argument("--memory-budget-mb", type=int, default=3500)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    random.seed(7)
    torch.manual_seed(7)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    base_dir = ROOT / args.base
    out_dir = ROOT / args.output
    train_path = ROOT / args.train
    if not (base_dir / "config.json").is_file():
        print(f"Base SFT checkpoint missing: {base_dir}", file=sys.stderr)
        return 1
    if not train_path.is_file():
        print(f"Training file missing: {train_path}", file=sys.stderr)
        return 1

    rows = load_rows(train_path)
    if args.smoke:
        rows = rows[:48]
    random.shuffle(rows)
    print(f"Device {device} | rows {len(rows)} | start RSS {rss_mb():.0f} MB", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    t5 = AutoModelForSeq2SeqLM.from_pretrained(str(base_dir), low_cpu_mem_usage=True)
    for param in t5.parameters():
        param.requires_grad_(False)
    # Frozen weights still need activations for gradients to reach the refiner
    # through cross-attention; checkpoint decoder segments to stay under 8 GB.
    t5.config.use_cache = False
    try:
        t5.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        t5.gradient_checkpointing_enable()
    t5.to(device).eval()

    refiner = RNNRefiner(d_model=int(t5.config.d_model)).to(device)
    model = RNNHumanizerModel(t5, refiner)
    trainable = sum(p.numel() for p in refiner.parameters() if p.requires_grad)
    print(f"RNN refiner trainable params: {trainable:,}", flush=True)

    def encode(text: str, max_len: int):
        ids = tokenizer(text, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
        return ids

    pad_id = int(tokenizer.pad_token_id or 0)
    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=0.01)
    started = time.time()
    micro = 0
    step = 0
    running = 0.0
    history = []

    for epoch in range(args.epochs):
        random.shuffle(rows)
        for start in range(0, len(rows), args.batch):
            batch_rows = rows[start:start + args.batch]
            src_ids = [encode(r["input"], args.max_in) for r in batch_rows]
            tgt_ids = [encode(r["output"], args.max_out) for r in batch_rows]
            max_s = max(len(x) for x in src_ids)
            max_t = max(len(x) for x in tgt_ids)
            input_ids = torch.tensor([x + [pad_id] * (max_s - len(x)) for x in src_ids], device=device)
            attn = torch.tensor([[1] * len(x) + [0] * (max_s - len(x)) for x in src_ids], device=device)
            labels = torch.tensor([x + [-100] * (max_t - len(x)) for x in tgt_ids], device=device)
            voice = torch.tensor([VOICE_ID[r["voice"]] for r in batch_rows], device=device)
            strength = torch.tensor([r["strength"] for r in batch_rows], device=device)
            temperature = torch.empty(len(batch_rows), device=device).uniform_(0.6, 1.1)

            out = model(
                input_ids=input_ids, attention_mask=attn, labels=labels,
                voice_id=voice, strength_bucket_id=strength, temperature=temperature,
            )
            loss = out.loss / max(1, args.grad_accum)
            loss.backward()
            running += float(out.loss.detach())
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    avg = running / (args.grad_accum * 10)
                    running = 0.0
                    elapsed = time.time() - started
                    memory_note = ""
                    if device.type == "mps":
                        memory_note = f" MPS {torch.mps.current_allocated_memory()/1e9:.2f}GB"
                    elif device.type == "cuda":
                        memory_note = f" CUDA {torch.cuda.memory_allocated()/1e9:.2f}GB"
                    print(
                        f"epoch {epoch+1} step {step} loss {avg:.4f} RSS {rss_mb():.0f} MB "
                        f"{memory_note} {elapsed:.0f}s",
                        flush=True,
                    )
                    if rss_mb() > args.memory_budget_mb:
                        print(f"ABORT RSS {rss_mb():.0f} MB", file=sys.stderr)
                        return 1
        history.append({"epoch": epoch + 1, "optimizer_steps": step})

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_dir))
    meta = {
        "t5_dir": os.path.relpath(base_dir, ROOT),
        "train_file": os.path.relpath(train_path, ROOT),
        "rows": len(rows),
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "history": history,
        "peak_rss_mb": round(rss_mb()),
        "elapsed_min": round((time.time() - started) / 60, 1),
        "note": "Frozen phase-2 SFT T5 + trained BiGRU control refiner.",
    }
    save_refiner(out_dir, refiner, meta)
    (out_dir / "train-report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved refiner to {out_dir} in {(time.time()-started)/60:.1f} min (peak RSS {rss_mb():.0f} MB)", flush=True)

    # Tiny generation sanity check.
    try:
        model.eval()
        sample = rows[0]
        enc = tokenizer(sample["input"], return_tensors="pt", truncation=True, max_length=320).to(device)
        voice = torch.tensor([VOICE_ID[sample["voice"]]], device=device)
        strength = torch.tensor([sample["strength"]], device=device)
        temp = torch.tensor([0.9], device=device)
        with torch.inference_mode():
            ids = model.generate(
                enc.input_ids, enc.attention_mask, voice, strength, temp,
                max_new_tokens=200, num_beams=2, no_repeat_ngram_size=3,
            )
        print("SANITY SOURCE:", sample["input"][:200], flush=True)
        print("SANITY OUTPUT:", tokenizer.decode(ids[0], skip_special_tokens=True)[:300], flush=True)
    except Exception as exc:  # noqa: BLE001
        print("Sanity generation failed:", type(exc).__name__, str(exc)[:300], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
