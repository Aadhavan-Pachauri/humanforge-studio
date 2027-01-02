#!/usr/bin/env python3
"""Compare the original HF e5-small detector with the RAID fine-tune.

Evaluates both on:
  * data/training_data/detector_eval.jsonl held-out rows, split by source
    (RAID holdout 96, goHumanize test 240, jialinyyzz validation 160,
    SciDet held-out 200)
  * data/calibration/raid_samples.jsonl (480 RAID docs; in-sample for the
    fine-tune because 384 of them were used for training — flagged as such)

Reports AUROC, TPR at 5% FPR, raw and Platt-calibrated human/AI means, and
balanced accuracy at 0.5. Saves data/finetuned/detector-e5-raid/compare-report.json.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data/training_data"
BASE_REPO = "MayZhou/e5-small-lora-ai-generated-detector"
TUNED = ROOT / "data/finetuned/detector-e5-raid"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def base_snapshot() -> Path:
    snaps = sorted(glob.glob(str(ROOT / "data/models/models--MayZhou--e5-small-lora-ai-generated-detector/snapshots/*")))
    for snap in reversed(snaps):
        if (Path(snap) / "config.json").is_file():
            return Path(snap)
    raise FileNotFoundError("Base detector snapshot not found")


def score_rows(model_dir: Path, texts: list[str], batch_size: int = 16, max_len: int = 384) -> list[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval()
    probs: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            logits = model(**enc).logits.float()
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return probs


def platt(p: float, a: float, b: float) -> float:
    x = max(1e-5, min(1 - 1e-5, float(p)))
    z = a * math.log(x / (1 - x)) + b
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


def auroc(labels: list[int], scores: list[float]) -> float:
    import numpy as np

    y = np.asarray(labels)
    s = np.asarray(scores)
    h, a = s[y == 0], s[y == 1]
    if len(h) == 0 or len(a) == 0:
        return float("nan")
    return float(np.mean([np.mean(a > x) + 0.5 * np.mean(a == x) for x in h]))


def tpr_at_fpr(labels: list[int], scores: list[float], fpr: float = 0.05) -> tuple[float, float]:
    import numpy as np

    y = np.asarray(labels)
    s = np.asarray(scores)
    h, a = s[y == 0], s[y == 1]
    if len(h) == 0 or len(a) == 0:
        return float("nan"), float("nan")
    thr = float(np.quantile(h, 1.0 - fpr))
    return thr, float(np.mean(a >= thr))


def summarize(labels: list[int], raw: list[float], calibrated: list[float]) -> dict:
    def mean(vals, lab):
        xs = [v for v, y in zip(vals, labels, strict=False) if y == lab]
        return round(sum(xs) / len(xs), 4) if xs else None

    tpr5, _ = tpr_at_fpr(labels, calibrated, 0.05)
    thr5, tpr5_at = tpr_at_fpr(labels, calibrated, 0.05)
    h = [c for c, y in zip(calibrated, labels, strict=False) if y == 0]
    a = [c for c, y in zip(calibrated, labels, strict=False) if y == 1]
    bacc = 0.5 * (sum(x < 0.5 for x in h) / max(1, len(h)) + sum(x >= 0.5 for x in a) / max(1, len(a)))
    return {
        "n": len(labels),
        "human_n": len(h),
        "ai_n": len(a),
        "auroc_raw": round(auroc(labels, raw), 4),
        "auroc_calibrated": round(auroc(labels, calibrated), 4),
        "tpr_at_fpr5": round(tpr5_at, 4) if tpr5_at == tpr5_at else None,
        "threshold_fpr5": round(thr5, 4) if thr5 == thr5 else None,
        "human_mean_cal": mean(calibrated, 0),
        "ai_mean_cal": mean(calibrated, 1),
        "human_mean_raw": mean(raw, 0),
        "ai_mean_raw": mean(raw, 1),
        "balanced_acc_at_0.5": round(bacc, 4),
    }


def main() -> int:
    base = base_snapshot()
    tuned = TUNED
    if not (tuned / "model.safetensors").is_file():
        raise SystemExit(f"Tuned detector not found at {tuned}")
    old_cal = json.loads((ROOT / "config/detector_calibration.json").read_text(encoding="utf-8"))
    new_cal = json.loads((tuned / "calibration.json").read_text(encoding="utf-8"))

    evals = load_jsonl(DATA / "detector_eval.jsonl")
    raid_all = load_jsonl(ROOT / "data/calibration/raid_samples.jsonl")

    groups: dict[str, list[dict]] = {}
    for src in ("raid", "gohumanize", "jialinyyzz", "scidet"):
        groups[f"eval/{src}"] = [r for r in evals if r["source"].startswith(src)]
    groups["eval/all"] = evals
    groups["raid480_in_sample"] = [
        {"text": r["text"], "label": int(r["label"]), "source": "raid_calibration"} for r in raid_all
    ]

    report: dict = {"base": str(base), "tuned": str(tuned)}
    for name, rows in groups.items():
        texts = [r["text"] for r in rows]
        labels = [int(r["label"]) for r in rows]
        base_raw = score_rows(base, texts)
        tuned_raw = score_rows(tuned, texts)
        base_cal = [platt(p, old_cal["a"], old_cal["b"]) for p in base_raw]
        tuned_cal = [platt(p, new_cal["a"], new_cal["b"]) for p in tuned_raw]
        report[name] = {
            "base_old_calibration": summarize(labels, base_raw, base_cal),
            "base_raw": summarize(labels, base_raw, base_raw),
            "tuned_new_calibration": summarize(labels, tuned_raw, tuned_cal),
            "tuned_raw": summarize(labels, tuned_raw, tuned_raw),
        }
        print(f"\n== {name} (n={len(rows)}) ==")
        for k in ("base_old_calibration", "tuned_new_calibration", "base_raw", "tuned_raw"):
            m = report[name][k]
            print(
                f"  {k:24s} AUROC {m['auroc_calibrated']:.4f}  TPR@FPR5 {m['tpr_at_fpr5']}  "
                f"human {m['human_mean_cal']}  ai {m['ai_mean_cal']}  bacc@0.5 {m['balanced_acc_at_0.5']}"
            )

    out = tuned / "compare-report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
