#!/usr/bin/env python3
"""Compare local detectors on human vs AI text from two labelled sources.

Sources (both cached under data/models):
  * gohumanize test split: modern AI-styled passages vs the human originals
    (news / speeches / web text). Hard, realistic false-positive probe.
  * RAID sample: 240 human + 240 AI documents (abstracts, books, news).

Usage:
    .venv/bin/python scripts/eval_detectors.py --models e5,tropa,desklib
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def auroc(human: list[float], ai: list[float]) -> float:
    import numpy as np

    h = np.asarray(human)
    a = np.asarray(ai)
    return float(np.mean([np.mean(a > x) + 0.5 * np.mean(a == x) for x in h]))


def tpr_at_fpr(human: list[float], ai: list[float], fpr: float) -> tuple[float, float]:
    import numpy as np

    thr = float(np.quantile(human, 1.0 - fpr))
    return thr, float(np.mean(np.asarray(ai) >= thr))


def load_rows(limit_per_class: int):
    p = glob.glob("data/models/datasets--gohumanize--gohumanize-open-humanizer-dataset/snapshots/*/test.jsonl")[0]
    rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
    modern = [r for r in rows if r.get("category") == "modern"][:limit_per_class]
    go = {"ai": [r["input"] for r in modern], "human": [r["output"] for r in modern]}
    raid = [json.loads(line) for line in open("data/calibration/raid_samples.jsonl", encoding="utf-8") if line.strip()]
    raid_h = [r["text"] for r in raid if r["label"] == 0][:limit_per_class]
    raid_a = [r["text"] for r in raid if r["label"] == 1][:limit_per_class]
    return go, {"human": raid_h, "ai": raid_a}


class Scorer:
    def __init__(self, name: str):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.name = name
        if name == "e5":
            from transformers import AutoModelForSequenceClassification

            repo = "MayZhou/e5-small-lora-ai-generated-detector"
            self.tok = AutoTokenizer.from_pretrained(repo, cache_dir="data/models")
            self.model = AutoModelForSequenceClassification.from_pretrained(repo, cache_dir="data/models").eval()
            self.mode = "softmax2"
            self.ai_idx = 1
        elif name in {"tropa", "desklib"}:
            import torch.nn as nn
            from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

            class AIDetectionModel(PreTrainedModel):
                config_class = AutoConfig
                _tied_weights_keys: list[str] = []

                @property
                def all_tied_weights_keys(self):
                    return {}

                def __init__(self, config):
                    super().__init__(config)
                    self.model = AutoModel.from_config(config)
                    n = getattr(config, "detector_num_labels", 1)
                    self.classifier = nn.Linear(config.hidden_size, n)

                def forward(self, input_ids=None, attention_mask=None, **kwargs):
                    out = self.model(input_ids, attention_mask=attention_mask)
                    h = out[0]
                    mask = attention_mask.unsqueeze(-1).float()
                    pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                    return self.classifier(pooled)

            repo = {
                "tropa": "wasitaigeneratedcom/tropa-mini-ai-text-detector",
                "desklib": "desklib/ai-text-detector-v1.01",
            }[name]
            self.tok = AutoTokenizer.from_pretrained(repo, cache_dir="data/models")
            self.model = AIDetectionModel.from_pretrained(repo, cache_dir="data/models").eval()
            self.mode = "softmax4" if name == "tropa" else "sigmoid"
        else:
            raise ValueError(name)

    def score(self, text: str) -> float:
        torch = self.torch
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            logits = self.model(**enc)
            logits = logits.logits if hasattr(logits, "logits") else logits
            if self.mode == "sigmoid":
                return float(torch.sigmoid(logits.view(-1).float())[0])
            probs = torch.softmax(logits.float(), dim=-1)[0]
            if self.mode == "softmax4":
                return float(1.0 - probs[0])
            return float(probs[self.ai_idx])


def summarize(label: str, human: list[float], ai: list[float], corpus: str) -> None:
    auc = auroc(human, ai)
    line = (
        f"  [{corpus:9s}] AUROC {auc:.4f} | human median {statistics.median(human):.3f} "
        f"(q90 {sorted(human)[int(0.9 * (len(human) - 1))]:.3f}) | ai median {statistics.median(ai):.3f}"
    )
    for fpr in (0.05, 0.10):
        thr, tpr = tpr_at_fpr(human, ai, fpr)
        line += f" | @FPR {int(fpr * 100)}% thr {thr:.3f} TPR {tpr:.2f}"
    print(line, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="e5,tropa,desklib")
    ap.add_argument("--limit", type=int, default=30, help="pairs/docs per class per corpus")
    ap.add_argument("--max-chars", type=int, default=0, help="truncate input to this many chars (0 = tokenizer truncation)")
    args = ap.parse_args()

    go, raid = load_rows(args.limit)
    for name in args.models.split(","):
        t0 = time.time()
        print(f"\n=== {name} (loading...) ===", flush=True)
        scorer = Scorer(name)
        print(f"  loaded in {time.time() - t0:.1f}s", flush=True)
        for corpus, data in (("gohumanize", go), ("RAID", raid)):
            t1 = time.time()
            scores = {}
            for key in ("human", "ai"):
                vals = []
                for text in data[key][: args.limit]:
                    if args.max_chars:
                        text = text[: args.max_chars]
                    vals.append(scorer.score(text))
                scores[key] = vals
            summarize(name, scores["human"], scores["ai"], corpus)
            print(f"  ({corpus}: {time.time() - t1:.1f}s for {len(scores['human']) + len(scores['ai'])} docs)", flush=True)
        del scorer
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
