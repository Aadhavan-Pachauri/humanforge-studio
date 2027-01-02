#!/usr/bin/env python3
"""Build the word-choice + whole-sentence-restructure SFT dataset.

Inputs: data/training_data/change_conditioned_sft_{train,val}.jsonl (AI input,
authentic human original, exact UI change-percent, control bucket).

Keeps:
  * whole-sentence restructuring rows: control_percent 70 and 100
  * vocabulary-cleanup rows: AI input contains AI-typical words (research
    lexicon in app/core/ai_vocab.py) that the human original does not use

Training prefix (same control tokens as the change-conditioned model, plus a
word-choice hint):
  Rewrite this text changing about {pct}% of its words ({phrase}). Use plain,
  everyday human word choices; avoid AI-sounding words such as "delve",
  "leverage", "tapestry" and "furthermore".
  <ai_input>

Outputs: style_sft_train.jsonl / style_sft_val.jsonl / style_sft_stats.json
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.ai_vocab import find_ai_words, style_prompt_prefix  # noqa: E402

DATA = ROOT / "data/training_data"



def build(rows: list[dict]) -> tuple[list[dict], collections.Counter]:
    out: list[dict] = []
    stats: collections.Counter = collections.Counter()
    seen: set[str] = set()
    for row in rows:
        ai_text = row["ai_input"]
        human = row["human_output"]
        control = int(row.get("control_percent", 50))
        ai_words_in = find_ai_words(ai_text)
        ai_words_out = find_ai_words(human)
        tags: list[str] = []
        if control >= 70:
            tags.append("whole_sentence_restructure")
        if ai_words_in and len(ai_words_in) > len(ai_words_out):
            tags.append("human_word_choice")
        if not tags:
            stats["skipped_not_target"] += 1
            continue
        key = (ai_text[:200] + "|" + str(control))
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        out.append({
            "ai_input": ai_text,
            "human_output": human,
            "change_percent": row.get("change_percent"),
            "changed_fraction": row.get("changed_fraction"),
            "control_percent": control,
            "source": row.get("source", ""),
            "category": row.get("category", ""),
            "style_tags": tags,
            "ai_words_in_input": ai_words_in[:8],
            "training_input": style_prompt_prefix(control) + ai_text,
            "training_output": human,
        })
        stats["kept"] += 1
        for tag in tags:
            stats[f"tag_{tag}"] += 1
    return out, stats


def main() -> int:
    train_in = [json.loads(line) for line in (DATA / "change_conditioned_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    val_in = [json.loads(line) for line in (DATA / "change_conditioned_sft_val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train, train_stats = build(train_in)
    val, val_stats = build(val_in)

    # Oversample strength-100 rows x6 so whole-sentence rewriting is ~30% of
    # the training mix; other buckets stay single-copy. Validation stays unique.
    oversampled: list[dict] = []
    for row in train:
        factor = 6 if row["control_percent"] >= 100 else 1
        for _ in range(factor):
            oversampled.append(row)
    train = oversampled

    # Human-written whole-sentence paraphrase/simplification pairs (ASSET).
    asset_train, asset_val, asset_stats = [], [], {}
    try:
        from build_paraphrase_sft_dataset import build_asset_rows
    except Exception as exc:  # noqa: BLE001
        print("ASSET paraphrase rows unavailable:", exc)
    else:
        asset_train, asset_val, asset_stats = build_asset_rows()
        train = train + asset_train
        val = val + asset_val

    # LLM-generated, hard-filtered whole-sentence paraphrase pairs for short
    # inputs (humarin/chatgpt-paraphrases; see build_paraphrase_humarin.py).
    humarin_train, humarin_val, humarin_stats = [], [], {}
    try:
        from build_paraphrase_humarin import build_humarin_rows
    except Exception as exc:  # noqa: BLE001
        print("humarin paraphrase rows unavailable:", exc)
    else:
        humarin_train, humarin_val, humarin_stats = build_humarin_rows()
        train = train + humarin_train
        val = val + humarin_val

    def write(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    write(DATA / "style_sft_train.jsonl", train)
    write(DATA / "style_sft_val.jsonl", val)
    changes = [r["change_percent"] for r in train if r.get("change_percent") is not None and r.get("source") != "asset/human_simplification"]
    stats = {
        "train_rows": len(train),
        "val_rows": len(val),
        "control_percent_counts": dict(collections.Counter(r["control_percent"] for r in train)),
        "by_source": dict(collections.Counter(r["source"] for r in train)),
        "tag_counts": {k: v for k, v in train_stats.items() if k.startswith("tag_")},
        "asset_paraphrase_stats": asset_stats,
        "humarin_paraphrase_stats": humarin_stats,
        "change_percent_median": round(statistics.median(changes), 1) if changes else None,
        "note": "Whole-sentence restructure (control 70/100), AI-typical-word cleanup rows and ASSET human simplifications; targets are authentic human originals.",
    }
    (DATA / "style_sft_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
