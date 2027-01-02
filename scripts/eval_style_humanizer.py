#!/usr/bin/env python3
"""Held-out evaluation of the style/change-conditioned T5 humanizers.

Splits: rows from data/training_data/style_sft_val.jsonl (never seen in
training) with control 100% (whole-sentence rewrite) and 70%. Each checkpoint
is prompted with its own trained instruction format. Metrics per row:
word change vs input, meaning similarity, calibrated detector score before and
after, AI-typical word count before/after (app/core/ai_vocab.py), complete
ending, length ratio, and whether the change reaches the Humanizer Stack
strength floor (100% -> 50%, 70% -> 40%).

Usage:
    .venv/bin/python scripts/eval_style_humanizer.py --limit-per-bucket 14
Saves: data/finetuned/style-eval-report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.ai_vocab import find_ai_words, style_prompt_prefix  # noqa: E402
from app.core.meaning import score_meaning  # noqa: E402

DATA = ROOT / "data/training_data"
STRENGTH_CHANGE_FLOOR = {100: 0.50, 70: 0.40}
DEFAULT_MODELS = {
    "cc": ROOT / "data/finetuned/change-humanizer-t5-base",
    "style": ROOT / "data/finetuned/style-humanizer-t5-base",
}


def word_change(source: str, output: str) -> float:
    return 1.0 - SequenceMatcher(None, source.split(), output.split(), autojunk=False).ratio()


def cc_prompt_prefix(control: int) -> str:
    phrase = "rewrite whole sentences" if control >= 100 else "restructure as needed"
    return f"Rewrite this text changing about {control}% of its words ({phrase}):\n"


def load_detector():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    d = ROOT / "data/finetuned/detector-e5-raid"
    tok = AutoTokenizer.from_pretrained(str(d))
    model = AutoModelForSequenceClassification.from_pretrained(str(d)).eval()
    cal = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
    return tok, model, cal, torch


def score_texts(tok, model, cal, torch, texts: list[str], batch_size: int = 8) -> list[float]:
    raw: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=384, return_tensors="pt")
            logits = model(**enc).logits.float()
            raw.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    out = []
    for p in raw:
        p = max(1e-5, min(1 - 1e-5, p))
        z = float(cal["a"]) * math.log(p / (1 - p)) + float(cal["b"])
        out.append(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))
    return out


def generate_one(tokenizer, model, prompt: str, control: int, style: bool, max_new: int) -> str:
    import torch

    prefix = style_prompt_prefix(control) if style else cc_prompt_prefix(control)
    enc = tokenizer(prefix + prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        ids = model.generate(
            **enc, do_sample=False, num_beams=4, max_new_tokens=max_new,
            no_repeat_ngram_size=3, early_stopping=True,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()


def eval_rows(rows: list[dict], det, out_path: Path | None = None) -> dict:
    import torch

    tok, model = load_generator(out_path)
    dtok, dmodel, dcal, _ = det
    src_scores = score_texts(dtok, dmodel, dcal, torch, [r["ai_input"] for r in rows])
    records = []
    for i, row in enumerate(rows):
        src = row["ai_input"]
        control = int(row["control_percent"])
        words = len(src.split())
        max_new = min(512, int(words * (1.8 + control / 100 * 1.4)) + 32)
        t0 = time.time()
        style_model = "style" in out_path.name or "gan" in out_path.name
        out = generate_one(tok, model, src, control, style_model, max_new)
        elapsed = time.time() - t0
        det_after = score_texts(dtok, dmodel, dcal, torch, [out])[0]
        changed = word_change(src, out)
        meaning = float(score_meaning(src, out).score)
        records.append({
            "control": control, "source": row.get("source", ""), "words": words,
            "ai_input": src, "human_target": row.get("human_output", ""),
            "changed": round(changed, 3), "meaning": round(meaning, 3),
            "detector_before": round(src_scores[i], 4), "detector_after": round(det_after, 4),
            "detector_delta": round(det_after - src_scores[i], 4),
            "ai_words_before": len(find_ai_words(src)), "ai_words_after": len(find_ai_words(out)),
            "complete": bool(out and out[-1] in '.!?"\''),
            "length_ratio": round(len(out.split()) / max(1, words), 2),
            "floor_hit": changed >= STRENGTH_CHANGE_FLOOR.get(control, 0.15),
            "elapsed_sec": round(elapsed, 1),
            "output": out,
        })
    del model
    summary: dict = {}
    for control in sorted({r["control"] for r in records}):
        sub = [r for r in records if r["control"] == control]
        n = len(sub)
        summary[str(control)] = {
            "n": n,
            "mean_changed": round(sum(r["changed"] for r in sub) / n, 3),
            "median_changed": round(sorted(r["changed"] for r in sub)[n // 2], 3),
            "mean_meaning": round(sum(r["meaning"] for r in sub) / n, 3),
            "detector_before": round(sum(r["detector_before"] for r in sub) / n, 3),
            "detector_after": round(sum(r["detector_after"] for r in sub) / n, 3),
            "mean_detector_delta": round(sum(r["detector_delta"] for r in sub) / n, 3),
            "better_detector_fraction": round(sum(r["detector_delta"] < 0 for r in sub) / n, 3),
            "floor_hit_fraction": round(sum(r["floor_hit"] for r in sub) / n, 3),
            "mean_ai_words_before": round(sum(r["ai_words_before"] for r in sub) / n, 2),
            "mean_ai_words_after": round(sum(r["ai_words_after"] for r in sub) / n, 2),
            "complete_fraction": round(sum(r["complete"] for r in sub) / n, 3),
            "mean_elapsed_sec": round(sum(r["elapsed_sec"] for r in sub) / n, 1),
        }
    return {"summary": summary, "records": records}


def load_generator(model_dir: Path):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).eval()
    return tok, model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-per-bucket", type=int, default=14)
    ap.add_argument("--out", default=str(ROOT / "data/finetuned/style-eval-report.json"))
    ap.add_argument("--models", nargs="*", default=[], help="Optional name=path pairs (overrides defaults)")
    ap.add_argument("--rows-file", default="", help="Evaluate rows from this JSONL instead of style_sft_val.jsonl")
    ap.add_argument("--controls", default="100,70", help="Comma-separated control buckets to evaluate")
    args = ap.parse_args()
    models: dict[str, Path] = {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        models[name] = Path(path) if Path(path).is_absolute() else ROOT / path
    if not models:
        models = dict(DEFAULT_MODELS)

    rows_path = Path(args.rows_file) if args.rows_file else DATA / "style_sft_val.jsonl"
    if not rows_path.is_absolute():
        rows_path = ROOT / rows_path
    all_rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    controls = [int(x) for x in args.controls.split(",") if x.strip()]
    min_words, max_words = (16, 170) if args.rows_file else (25, 150)
    rows: list[dict] = []
    for control in controls:
        fits = [r for r in all_rows if int(r["control_percent"]) == control and min_words <= len(r["ai_input"].split()) <= max_words]
        rows.extend(fits[: args.limit_per_bucket])
    print(f"eval rows: {len(rows)} from {rows_path.name} (" + ", ".join(f"control {c}: {sum(int(r['control_percent']) == c for r in rows)}" for c in controls) + ")", flush=True)

    det = load_detector()
    report: dict = {"eval_rows": len(rows), "models": {}}
    for name, path in models.items():
        if not (path / "model.safetensors").is_file():
            print(f"skip {name}: {path} missing", flush=True)
            continue
        print(f"\n=== {name}: {path.name} ===", flush=True)
        t0 = time.time()
        result = eval_rows(rows, det, path)
        result["elapsed_sec"] = round(time.time() - t0, 1)
        report["models"][name] = result
        for control, s in result["summary"].items():
            print(f"  control {control}%: n={s['n']} changed={s['mean_changed']} (median {s['median_changed']}) floor_hit={s['floor_hit_fraction']} "
                  f"meaning={s['mean_meaning']} detector {s['detector_before']}->{s['detector_after']} "
                  f"(delta {s['mean_detector_delta']:+.3f}, better {s['better_detector_fraction']}) "
                  f"AI-words {s['mean_ai_words_before']}->{s['mean_ai_words_after']} complete={s['complete_fraction']} "
                  f"avg {s['mean_elapsed_sec']}s", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
