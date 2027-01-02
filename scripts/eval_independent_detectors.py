#!/usr/bin/env python3
"""Score humanizer outputs with independent open detectors (no training on them).

Models:
  * Hello-SimpleAI/chatgpt-detector-roberta (labels: 0 Human, 1 ChatGPT)
  * openai-community/roberta-base-openai-detector (labels: 0 Fake, 1 Real)

Inputs are existing eval reports (records with ai_input + output) and/or a
history run id. Reports are never used to train anything; this is an
independent sanity check alongside the local e5-small RAID detector.

Usage:
  .venv/bin/python scripts/eval_independent_detectors.py \
      --reports style=data/finetuned/style-eval-report.json \
                focus2=data/finetuned/focus2-eval-report.json \
                reversed=data/finetuned/reversed-eval-report.json \
                stack2v2=data/finetuned/style-stack2-v2-eval-report.json \
      --history-id 1251
"""

from __future__ import annotations

import argparse
import glob
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DETECTORS = {
    "simpleai_chatgpt_roberta": ("Hello-SimpleAI/chatgpt-detector-roberta", "ChatGPT"),
}


def snapshot(repo: str) -> Path:
    folder = repo.replace("/", "--")
    snaps = sorted(glob.glob(str(ROOT / "data/models" / f"models--{folder}" / "snapshots" / "*")))
    for snap in reversed(snaps):
        p = Path(snap)
        if (p / "config.json").is_file() and ((p / "model.safetensors").is_file() or (p / "pytorch_model.bin").is_file()):
            return p
    raise FileNotFoundError(f"Detector snapshot missing for {repo}")


class IndependentDetector:
    def __init__(self, repo: str, ai_label: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.path = snapshot(repo)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.path)).eval()
        id2label = {int(k): str(v) for k, v in (self.model.config.id2label or {}).items()}
        ai_idx = next((idx for idx, label in id2label.items() if ai_label.lower() in label.lower()), None)
        if ai_idx is None:
            raise RuntimeError(f"AI label {ai_label!r} not found in {id2label}")
        self.ai_idx = ai_idx
        self.labels = id2label

    def score(self, texts: list[str], batch_size: int = 8, max_len: int = 512) -> list[float]:
        out: list[float] = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                logits = self.model(**enc).logits.float()
                probs = self.torch.softmax(logits, dim=-1)[:, self.ai_idx]
                out.extend(probs.tolist())
        return out


def auroc(labels: list[int], scores: list[float]) -> float:
    import numpy as np

    y = np.asarray(labels)
    s = np.asarray(scores)
    h, a = s[y == 0], s[y == 1]
    if len(h) == 0 or len(a) == 0:
        return float("nan")
    return float(np.mean([np.mean(a > x) + 0.5 * np.mean(a == x) for x in h]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="*", default=[], help="name=path pairs to eval reports")
    ap.add_argument("--history-id", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/finetuned/independent-detector-eval.json"))
    args = ap.parse_args()

    detectors = {name: IndependentDetector(repo, label) for name, (repo, label) in DETECTORS.items()}
    report: dict = {"detectors": {k: {"path": str(v.path), "labels": v.labels} for k, v in detectors.items()}, "reports": {}}
    style_val = [json.loads(line) for line in (DATA / "training_data/style_sft_val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    style_sources: list[str] = []
    for control in (100, 70):
        fits = [r for r in style_val if int(r["control_percent"]) == control and 25 <= len(r["ai_input"].split()) <= 150]
        style_sources.extend(r["ai_input"] for r in fits[:10])

    for spec in args.reports:
        name, _, path_text = spec.partition("=")
        path = Path(path_text) if Path(path_text).is_absolute() else ROOT / path_text
        if not path.is_file():
            print(f"skip {name}: {path} missing")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        model_blocks = data.get("models", {})
        for model_name, block in model_blocks.items():
            records = block.get("records", [])
            if not records:
                continue
            if "ai_input" in records[0]:
                sources = [r["ai_input"] for r in records]
            elif len(records) == len(style_sources) and all(
                int(r["control"]) == int(style_val_control) for r, style_val_control in zip(
                    records,
                    [100] * 10 + [70] * 10,
                    strict=False,
                )
            ):
                sources = list(style_sources)
            else:
                print(f"skip {name}:{model_name}: cannot map sources ({len(records)} records)")
                continue
            outputs = [r["output"] for r in records]
            entry: dict = {"report": str(path), "model": model_name, "n": len(records), "by_control": {}}
            for det_name, det in detectors.items():
                src_scores = det.score(sources)
                out_scores = det.score(outputs)
                for ctrl in sorted({int(r["control"]) for r in records}):
                    idx = [i for i, r in enumerate(records) if int(r["control"]) == ctrl]
                    sb = [src_scores[i] for i in idx]
                    sa = [out_scores[i] for i in idx]
                    delta = [a - b for a, b in zip(sa, sb, strict=False)]
                    key = str(ctrl)
                    bucket = entry["by_control"].setdefault(key, {"n": len(idx)})
                    bucket[det_name] = {
                        "before_mean": round(sum(sb) / len(sb), 4),
                        "after_mean": round(sum(sa) / len(sa), 4),
                        "delta_mean": round(sum(delta) / len(delta), 4),
                        "better_fraction": round(sum(d < 0 for d in delta) / len(delta), 3),
                        "labels": [int(r["control"] == ctrl) for r in records for _ in [0]],
                    }
                    # AUROC of detector separating source (AI) vs output (claimed human) is not meaningful here;
                    # report probability shifts instead.
                    bucket[det_name].pop("labels", None)
            report["reports"][f"{name}:{model_name}"] = entry

    if args.history_id:
        con = sqlite3.connect(str(DATA / "history.db"))
        con.row_factory = sqlite3.Row
        row = con.execute("select * from runs where id=?", (args.history_id,)).fetchone()
        if row:
            d = dict(row)
            src, out = d.get("input_text") or "", d.get("output_text") or ""
            h: dict = {"id": args.history_id, "engine": d.get("meta", "")}
            for det_name, det in detectors.items():
                sb, sa = det.score([src, out])
                h[det_name] = {"input": round(sb, 4), "output": round(sa, 4), "delta": round(sa - sb, 4)}
            report["history"] = h

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
