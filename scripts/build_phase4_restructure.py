#!/usr/bin/env python3
"""Build the restructuring SFT set from SciDet-Bench (SpeedAI-Lab, MIT).

SciDet-Bench chains human paragraph -> AI generation -> humanizer rewrite for
six humanizer systems. Training on (AI generation -> rewrite) pairs teaches the
model whole-sentence restructuring rather than light synonym swaps.

Output: data/training_data/humanizer_phase4_restructure.jsonl
  ~3,200 filtered (ai -> rewrite) pairs balanced across attacker systems
  + ~800 human-original pairs from the existing SFT mix for stability.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ATTACK = ROOT / "data/training_data/scidet_ai_attack.parquet"
AI = ROOT / "data/training_data/scidet_ai.parquet"

for _p in (ATTACK, AI):
    if not _p.is_file():
        # Cloud fallback: download from Hugging Face.
        from huggingface_hub import hf_hub_download

        name = "ai-attack" if "attack" in _p.name else "ai"
        hf_hub_download("SpeedAI-Lab/SciDet-Bench", f"data/{name}.parquet", repo_type="dataset", local_dir=str(ROOT / "data/training_data"))
        shutil.copyfile(ROOT / "data/training_data/data" / f"{name}.parquet", _p)
OUT = ROOT / "data/training_data/humanizer_phase4_restructure.jsonl"
SEED = 7
BUDGET = 3200
STABILITY_SLICE = 800


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def jaccard(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 1.0
    return 1.0 - len(wa & wb) / len(wa | wb)


def word_count(text: str) -> int:
    return len(re.findall(r"[\w’'-]+", text))


def ascii_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ord(c) < 128) / len(letters)


def main() -> int:
    rng = random.Random(SEED)
    attacks = pd.read_parquet(ATTACK)
    ai = pd.read_parquet(AI)
    ai_by_id = ai.set_index("id")["text"].to_dict()
    print(f"attacks: {len(attacks):,} | ai generations: {len(ai):,}")

    per_attacker_budget = BUDGET // max(1, attacks["attacker"].nunique())
    kept: list[dict] = []
    per_ai = defaultdict(int)
    per_attacker: Counter[str] = Counter()
    order = list(attacks.index)
    rng.shuffle(order)
    for idx in order:
        row = attacks.loc[idx]
        attacker = str(row.get("attacker", "unknown"))
        if per_attacker[attacker] >= per_attacker_budget:
            continue
        src = str(ai_by_id.get(row.get("ai_id"), "")).strip()
        tgt = str(row.get("text", "")).strip()
        if not src or not tgt:
            continue
        wa, wb = word_count(src), word_count(tgt)
        if not (40 <= wa <= 320 and 40 <= wb <= 360):
            continue
        if ascii_ratio(src) < 0.97 or ascii_ratio(tgt) < 0.97:
            continue
        if jaccard(src, tgt) < 0.45:  # require substantial restructuring
            continue
        key = str(row.get("ai_id"))
        if per_ai[key] >= 2:
            continue
        kept.append({
            "input": src,
            "output": tgt,
            "source": f"scidet-bench/{attacker}",
            "category": str(row.get("task", "")),
        })
        per_ai[key] += 1
        per_attacker[attacker] += 1

    rng.shuffle(kept)

    # Stability slice: human originals from the existing mix.
    mix_path = ROOT / "data/training_data/humanizer_sft_train.jsonl"
    stability: list[dict] = []
    if mix_path.is_file():
        mix = [json.loads(line) for line in mix_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng.shuffle(mix)
        for row in mix[:STABILITY_SLICE]:
            stability.append({
                "input": row["input"], "output": row["output"],
                "source": row.get("source", "mix"), "category": "stability",
            })

    out_rows = kept + stability
    rng.shuffle(out_rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    lens = [word_count(r["output"]) for r in kept]
    stats = {
        "restructure_pairs": len(kept),
        "stability_pairs": len(stability),
        "total": len(out_rows),
        "by_attacker": dict(per_attacker),
        "output_words_median": statistics.median(lens),
        "note": "SciDet-Bench (MIT): ai generation -> humanizer rewrite; filtered for heavy restructuring.",
    }
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
