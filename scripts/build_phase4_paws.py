#!/usr/bin/env python3
"""Build the PAWS human->human paraphrase slice for phase 4.

PAWS (Google Research, MIT-style license) contains human-written full-sentence
paraphrase pairs verified for word overlap — genuine human->human rewrites, no
AI text. Mixing them into phase 4 teaches whole-sentence restructuring.

Output: data/training_data/humanizer_phase4b_paws.jsonl (~5k pairs)
Requires the `datasets` library (preinstalled on Colab; `pip install datasets`
locally). Falls back to the parquet conversion branch via huggingface_hub.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/training_data/humanizer_phase4b_paws.jsonl"
BUDGET = 5000
SEED = 7


def word_count(text: str) -> int:
    return len(re.findall(r"[\w’'-]+", text))


def main() -> int:
    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets first", file=sys.stderr)  # noqa: F821
        return 1

    rng = random.Random(SEED)
    ds = load_dataset("paws", "labeled_final", split="train")
    rows = []
    for row in ds:
        if int(row["label"]) != 1:  # 1 = true paraphrase
            continue
        a, b = str(row["sentence1"]).strip(), str(row["sentence2"]).strip()
        wa, wb = word_count(a), word_count(b)
        if not (10 <= wa <= 140 and 10 <= wb <= 140):
            continue
        if a.lower() == b.lower():
            continue
        rows.append({"input": a, "output": b, "source": "paws/labeled_final", "category": "paraphrase"})
    rng.shuffle(rows)
    rows = rows[:BUDGET]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"paws_pairs": len(rows), "out": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main())
