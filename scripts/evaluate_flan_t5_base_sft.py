#!/usr/bin/env python3
"""Compare danibor/flan-t5-base-humanizer with our custom SFT copy.

For each held-out (AI passage -> human reference) row this reports:
  * local e5-small detector score at sensitivity 0.50 (source vs output)
  * content/meaning score vs the AI source (app.core.meaning)
  * output length, change rate and whether the output ends as a complete sentence

It also saves the per-example generations so outputs can be reviewed by hand.

Usage:
    .venv/bin/python scripts/evaluate_flan_t5_base_sft.py --limit 12
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.meaning import score_meaning  # noqa: E402
from app.engines.detector import ClassifierDetector  # noqa: E402


def resolve_models() -> tuple[Path, Path]:
    snaps = sorted(glob.glob(str(ROOT / "data/models/models--danibor--flan-t5-base-humanizer/snapshots/*")))
    base = next((Path(s) for s in reversed(snaps) if (Path(s) / "model.safetensors").is_file()), None)
    if base is None:
        raise FileNotFoundError("base flan-t5-base-humanizer snapshot not found")
    ft = ROOT / "data/finetuned/flan-t5-base-humanizer"
    if not (ft / "model.safetensors").is_file():
        raise FileNotFoundError(f"fine-tuned checkpoint not found at {ft}; train it first")
    return base, ft


def generate_all(model_dir: Path, rows: list[dict]) -> list[dict]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), low_cpu_mem_usage=True).eval()
    out = []
    for row in rows:
        enc = tok(row["input"], return_tensors="pt", truncation=True, max_length=512)
        t0 = time.time()
        with torch.inference_mode():
            ids = model.generate(
                **enc, max_new_tokens=256, num_beams=2, no_repeat_ngram_size=3, early_stopping=True,
            )
        text = tok.decode(ids[0], skip_special_tokens=True).strip()
        out.append({"text": text, "seconds": round(time.time() - t0, 2)})
    del model
    gc.collect()
    return out


def summarize(name: str, outputs: list[dict], det: ClassifierDetector, rows: list[dict]) -> dict:
    src_scores = [det.detect(r["input"], 0.5).overall for r in rows]
    out_scores = [det.detect(o["text"], 0.5).overall for o in outputs]
    meanings = [score_meaning(r["input"], o["text"]).score for r, o in zip(rows, outputs, strict=False)]
    words = [len(o["text"].split()) for o in outputs]
    complete = sum(1 for o in outputs if o["text"].rstrip()[-1:] in ".!?\"”')]")
    changed = sum(1 for r, o in zip(rows, outputs, strict=False) if r["input"].strip() != o["text"].strip())
    summary = {
        "model": name,
        "examples": len(rows),
        "source_detector_mean": round(sum(src_scores) / len(src_scores), 4),
        "output_detector_mean": round(sum(out_scores) / len(out_scores), 4),
        "detector_drop_mean": round(sum(s - o for s, o in zip(src_scores, out_scores, strict=False)) / len(rows), 4),
        "output_detector_median": round(sorted(out_scores)[len(out_scores) // 2], 4),
        "meaning_mean": round(sum(meanings) / len(meanings), 4),
        "words_mean": round(sum(words) / len(words), 1),
        "complete_endings": complete,
        "changed": changed,
        "seconds_mean": round(sum(o["seconds"] for o in outputs) / len(outputs), 2),
    }
    print(f"\n=== {name} ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-file", default="data/training_data/humanizer_sft_val.jsonl")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--max-in", type=int, default=320)
    ap.add_argument("--out", default="data/finetuned/flan-t5-base-humanizer/eval-report.json")
    args = ap.parse_args()

    base_dir, ft_dir = resolve_models()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    raw = [json.loads(line) for line in open(ROOT / args.val_file, encoding="utf-8") if line.strip()]
    rows = [r for r in raw if len(tok(r["input"], add_special_tokens=True)["input_ids"]) <= args.max_in][: args.limit]
    print(f"Evaluating {len(rows)} held-out rows: base={base_dir.name}, ft={ft_dir}")

    base_out = generate_all(base_dir, rows)
    ft_out = generate_all(ft_dir, rows)
    det = ClassifierDetector()
    base_summary = summarize("base danibor/flan-t5-base-humanizer", base_out, det, rows)
    ft_summary = summarize("custom SFT flan-t5-base-humanizer", ft_out, det, rows)

    print("\n=== Per-example (source score | base score | SFT score | SFT meaning | SFT text) ===")
    examples = []
    for i, (row, bo, fo) in enumerate(zip(rows, base_out, ft_out, strict=False)):
        ss = det.detect(row["input"], 0.5).overall
        bs = det.detect(bo["text"], 0.5).overall
        fs = det.detect(fo["text"], 0.5).overall
        fm = score_meaning(row["input"], fo["text"]).score
        bm = score_meaning(row["input"], bo["text"]).score
        examples.append({
            "index": i, "source": row["input"], "reference": row["output"],
            "source_detector": round(ss, 4), "base": bo["text"], "base_detector": round(bs, 4),
            "base_meaning": round(bm, 4), "sft": fo["text"], "sft_detector": round(fs, 4),
            "sft_meaning": round(fm, 4), "sft_seconds": fo["seconds"],
        })
        print(f"\n[{i + 1}] src {ss:.3f} | base {bs:.3f} (m {bm:.2f}) | SFT {fs:.3f} (m {fm:.2f})")
        print("  SRC :", row["input"].replace("\n", " ")[:230])
        print("  BASE:", bo["text"].replace("\n", " ")[:300])
        print("  SFT :", fo["text"].replace("\n", " ")[:300])

    report = {"base": base_summary, "sft": ft_summary, "examples": examples}
    out_path = ROOT / args.out
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
