#!/usr/bin/env python3
"""LoRA fine-tune the local e5-small AI detector on RAID + curated data.

Base: MayZhou/e5-small-lora-ai-generated-detector (cached under data/models).
Train data: data/training_data/detector_sft_train.jsonl (RAID train + goHumanize
+ jialinyyzz + SciDet human/AI; 2,964 rows).
Eval data:  data/training_data/detector_eval.jsonl (RAID holdout + goHumanize
test + jialinyyzz validation + SciDet held-out; 696 rows, balanced).

Saves a merged BertForSequenceClassification + tokenizer + Platt calibration
to data/finetuned/detector-e5-raid and writes detector-report.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.8")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.65")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data/training_data"
BASE_REPO = "MayZhou/e5-small-lora-ai-generated-detector"
DEFAULT_TRAIN = DATA / "detector_sft_train.jsonl"
DEFAULT_EVAL = DATA / "detector_eval.jsonl"
DEFAULT_OUT = ROOT / "data/finetuned/detector-e5-raid"


def base_snapshot() -> Path:
    snaps = sorted(glob.glob(str(ROOT / "data/models/models--MayZhou--e5-small-lora-ai-generated-detector/snapshots/*")))
    for snap in reversed(snaps):
        if (Path(snap) / "config.json").is_file():
            return Path(snap)
    return Path(BASE_REPO)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def auroc(labels: list[int], scores: list[float]) -> float:
    import numpy as np

    y = np.asarray(labels)
    s = np.asarray(scores)
    h, a = s[y == 0], s[y == 1]
    if len(h) == 0 or len(a) == 0:
        return 0.0
    return float(np.mean([np.mean(a > x) + 0.5 * np.mean(a == x) for x in h]))


def threshold_at_fpr(labels: list[int], scores: list[float], fpr: float = 0.05) -> tuple[float, float]:
    import numpy as np

    y = np.asarray(labels)
    s = np.asarray(scores)
    h, a = s[y == 0], s[y == 1]
    thr = float(np.quantile(h, 1.0 - fpr))
    return thr, float(np.mean(a >= thr))


def fit_platt(scores: list[float], labels: list[int]) -> tuple[float, float]:
    import numpy as np

    x = np.clip(np.asarray(scores, dtype=float), 1e-5, 1 - 1e-5)
    z = np.log(x / (1 - x))
    y = np.asarray(labels, dtype=float)
    a, b = 1.0, 0.0
    for _ in range(25000):
        p = 1.0 / (1.0 + np.exp(-(a * z + b)))
        a -= 0.2 * float(np.mean((p - y) * z))
        b -= 0.2 * float(np.mean(p - y))
    return float(a), float(b)


def evaluate_model(model, tokenizer, rows: list[dict], device, batch_size: int = 16, max_len: int = 384) -> dict:
    import torch

    model.eval()
    probs: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            enc = tokenizer([r["text"] for r in batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.float()
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
            probs.extend(p)
    labels = [int(r["label"]) for r in rows]
    thr, tpr = threshold_at_fpr(labels, probs, 0.05)
    result = {
        "auroc": round(auroc(labels, probs), 4),
        "tpr_at_fpr5": round(tpr, 4),
        "threshold_fpr5": round(thr, 4),
        "human_mean": round(sum(p for p, label in zip(probs, labels, strict=False) if label == 0) / max(1, labels.count(0)), 4),
        "ai_mean": round(sum(p for p, label in zip(probs, labels, strict=False) if label == 1) / max(1, labels.count(1)), 4),
        "n": len(labels),
    }
    by_source: dict[str, dict] = {}
    for src in sorted({r["source"].split("/")[0] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["source"].startswith(src)]
        sub_labels = [labels[i] for i in idx]
        sub_scores = [probs[i] for i in idx]
        if len(set(sub_labels)) == 2:
            s_thr, s_tpr = threshold_at_fpr(sub_labels, sub_scores, 0.05)
            by_source[src] = {"auroc": round(auroc(sub_labels, sub_scores), 4), "tpr_at_fpr5": round(s_tpr, 4), "n": len(idx)}
        else:
            by_source[src] = {"n": len(idx), "mean": round(sum(sub_scores) / len(sub_scores), 4)}
    result["by_source"] = by_source
    return {"summary": result, "probs": probs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default=str(DEFAULT_TRAIN))
    ap.add_argument("--eval-file", default=str(DEFAULT_EVAL))
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--init-from", default="", help="Continue from a saved local detector checkpoint")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)
    print(f"Device: {device}", flush=True)
    random.seed(42)
    torch.manual_seed(42)

    train_rows = load_jsonl(Path(args.train_file))
    eval_rows = load_jsonl(Path(args.eval_file))
    if args.smoke:
        train_rows = train_rows[:160]
        eval_rows = eval_rows[:120]
        args.epochs = 1

    base = Path(args.init_from) if args.init_from else base_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(str(base), use_fast=True)
    # Fresh 2-class head with clear labels; LoRA keeps the e5 backbone nearly intact.
    id2label = {0: "human", 1: "ai"}
    label2id = {"human": 0, "ai": 1}
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base), num_labels=2, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True,
    ).to(device)

    base_eval = evaluate_model(model, tokenizer, eval_rows, device, max_len=args.max_len)
    print("BASE eval:", json.dumps(base_eval["summary"], indent=2), flush=True)

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
        target_modules=["query", "key", "value"],
        modules_to_save=["classifier"],
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(model, lora)
    try:
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    except Exception as exc:  # noqa: BLE001
        print("gradient checkpointing unavailable:", str(exc)[:120], flush=True)
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_rows) / args.batch))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(2, total_steps // 10)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * step / warmup
        return args.lr * max(0.05, 1 - (step - warmup) / max(1, total_steps - warmup))

    started = time.time()
    step = 0
    model.train()
    for epoch in range(args.epochs):
        random.shuffle(train_rows)
        for start in range(0, len(train_rows), args.batch):
            batch = train_rows[start:start + args.batch]
            enc = tokenizer([r["text"] for r in batch], padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = torch.tensor([int(r["label"]) for r in batch], dtype=torch.long, device=device)
            out = model(**enc, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                acc = (out.logits.argmax(-1) == labels).float().mean().item()
                print(f"epoch {epoch+1} step {step}/{total_steps} loss {out.loss.item():.4f} acc {acc:.2f} {time.time()-started:.0f}s", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break
    if device.type == "mps":
        torch.mps.empty_cache()

    tuned_eval = evaluate_model(model, tokenizer, eval_rows, device, max_len=args.max_len)
    print("TUNED eval:", json.dumps(tuned_eval["summary"], indent=2), flush=True)

    # Platt calibration on held-out eval scores.
    a, b = fit_platt(tuned_eval["probs"], [int(r["label"]) for r in eval_rows])
    calibrated = [
        1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, a * math.log(max(1e-5, min(1 - 1e-5, p)) / (1 - max(1e-5, min(1 - 1e-5, p)))) + b))))
        for p in tuned_eval["probs"]
    ]
    cal_labels = [int(r["label"]) for r in eval_rows]
    cal_thr, cal_tpr = threshold_at_fpr(cal_labels, calibrated, 0.05)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    calibration = {
        "method": "platt",
        "a": round(a, 6),
        "b": round(b, 6),
        "model": "local:detector-e5-raid",
        "base_model": str(base),
        "source": "fine-tuned on RAID train + goHumanize + jialinyyzz + SciDet (2,964 rows); calibrated on 696 held-out rows",
        "documents": len(eval_rows),
        "note": "LoRA r=8 on query/key/value + classifier head, merged; Platt scaling in logit space.",
    }
    (out_dir / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    report = {
        "base_eval": base_eval["summary"],
        "tuned_eval": tuned_eval["summary"],
        "calibrated_eval": {
            "auroc": round(auroc(cal_labels, calibrated), 4),
            "tpr_at_fpr5": round(cal_tpr, 4),
            "threshold_fpr5": round(cal_thr, 4),
        },
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "steps": step,
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "elapsed_sec": round(time.time() - started, 1),
        "calibration": calibration,
    }
    (out_dir / "detector-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", out_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
