#!/usr/bin/env python3
"""Human-written whole-sentence paraphrase/simplification SFT pairs from ASSET.

Source: facebook/asset (ASSET — Alva-Manchego et al., ACL 2020, "ASSET:
A Dataset for Tuning and Evaluation of Sentence Simplification with Multiple
References", CC BY-SA 4.0). Every example is one complex English sentence plus
ten human-written simplifications that restructure the whole sentence in
plainer, more common words. That matches the two behaviours the humanizer is
trained for: rewriting whole sentences and preferring human-common vocabulary.

Rows are emitted in the same format as build_style_sft_dataset.py, using the
style-conditioned prompt prefix (app.core.ai_vocab.style_prompt_prefix).
The ASSET validation split becomes train data (1,500 filtered pairs) and the
ASSET test split becomes held-out validation data (200 pairs).

Usage:
    .venv/bin/python scripts/build_paraphrase_sft_dataset.py
Outputs:
    data/training_data/asset_style_train.jsonl
    data/training_data/asset_style_val.jsonl
    data/training_data/asset_style_stats.json
(and build_style_sft_dataset.py imports build_asset_rows() to include them in
style_sft_train.jsonl / style_sft_val.jsonl)
"""

from __future__ import annotations

import collections
import json
import random
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.ai_vocab import find_ai_words, style_prompt_prefix  # noqa: E402
from app.core.meaning import score_meaning  # noqa: E402

DATA = ROOT / "data/training_data"
SEED = 7
MAX_TRAIN = 1500
MAX_VAL = 200
MIN_MEANING = 0.62
MIN_CHANGE = 0.20
MAX_CHANGE = 0.92
CONTROL_BUCKETS = (10, 30, 50, 70, 100)


def word_change(source: str, output: str) -> float:
    return 1.0 - SequenceMatcher(None, source.split(), output.split(), autojunk=False).ratio()


def control_for_change(changed: float) -> int:
    if changed <= 0.20:
        return 10
    if changed <= 0.40:
        return 30
    if changed <= 0.60:
        return 50
    if changed <= 0.80:
        return 70
    return 100


def _select(rows, label: str, limit: int, rng: random.Random, stats: collections.Counter) -> list[dict]:
    out: list[dict] = []
    order = list(range(len(rows)))
    rng.shuffle(order)
    for idx in order:
        if len(out) >= limit:
            break
        row = rows[idx]
        original = str(row["original"]).strip()
        simplifications = [str(s).strip() for s in row["simplifications"] if str(s).strip()]
        src_words = len(original.split())
        if not (8 <= src_words <= 60):
            stats["skip_original_length"] += 1
            continue
        rng.shuffle(simplifications)
        kept_here = 0
        for candidate in simplifications:
            if kept_here >= 2:
                break
            if candidate.lower() == original.lower():
                stats["skip_identical"] += 1
                continue
            if candidate[-1] not in ".!?" or not candidate[:1].isupper():
                stats["skip_punctuation"] += 1
                continue
            dst_words = len(candidate.split())
            if not (6 <= dst_words <= 70):
                stats["skip_target_length"] += 1
                continue
            ratio = dst_words / max(1, src_words)
            if not (0.45 <= ratio <= 1.5):
                stats["skip_length_ratio"] += 1
                continue
            changed = word_change(original, candidate)
            if not (MIN_CHANGE <= changed <= MAX_CHANGE):
                stats["skip_change_range"] += 1
                continue
            meaning = float(score_meaning(original, candidate).score)
            if meaning < MIN_MEANING:
                stats["skip_meaning"] += 1
                continue
            control = control_for_change(changed)
            out.append({
                "ai_input": original,
                "human_output": candidate,
                "change_percent": round(changed * 100, 1),
                "changed_fraction": round(changed, 4),
                "control_percent": control,
                "source": "asset/human_simplification",
                "category": "paraphrase/simplification",
                "dataset": "facebook/asset",
                "split": label,
                "style_tags": ["whole_sentence_paraphrase", "human_word_choice"],
                "ai_words_in_input": find_ai_words(original)[:8],
                "meaning": round(meaning, 3),
                "training_input": style_prompt_prefix(control) + original,
                "training_output": candidate,
            })
            kept_here += 1
            stats[f"kept_{label}"] += 1
            if len(out) >= limit:
                break
    return out


def build_asset_rows() -> tuple[list[dict], list[dict], dict]:
    from datasets import load_dataset

    ds = load_dataset("facebook/asset", "simplification")
    rng = random.Random(SEED)
    stats: collections.Counter = collections.Counter()
    train = _select(ds["validation"], "train", MAX_TRAIN, rng, stats)
    val = _select(ds["test"], "val", MAX_VAL, rng, stats)
    summary = {
        "dataset": "facebook/asset",
        "license": "CC BY-SA 4.0 (ASSET, Alva-Manchego et al., ACL 2020)",
        "train_rows": len(train),
        "val_rows": len(val),
        "train_control_counts": dict(collections.Counter(r["control_percent"] for r in train)),
        "val_control_counts": dict(collections.Counter(r["control_percent"] for r in val)),
        "filters": {
            "original_words": "8..60", "target_words": "6..70", "length_ratio": "0.45..1.5",
            "word_change": f"{MIN_CHANGE}..{MAX_CHANGE}", "meaning_floor": MIN_MEANING,
        },
        "counts": dict(stats),
    }
    return train, val, summary


def main() -> int:
    train, val, summary = build_asset_rows()
    with open(DATA / "asset_style_train.jsonl", "w", encoding="utf-8") as fh:
        for row in train:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(DATA / "asset_style_val.jsonl", "w", encoding="utf-8") as fh:
        for row in val:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (DATA / "asset_style_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
