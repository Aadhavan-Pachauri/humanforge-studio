#!/usr/bin/env python3
"""Build the RAID + curated detector SFT dataset (text, label: 0 human, 1 AI).

Sources:
  * RAID sample (data/calibration/raid_samples.jsonl) — the real RAID dataset,
    480 labelled documents (240 human / 240 AI). 80% -> train, 20% -> eval
    (stratified by label).
  * goHumanize pairs: human original -> label 0, AI-styled input -> label 1.
  * jialinyyzz rewrite_sft/redistributable paragraph pairs: human original -> 0,
    AI draft -> 1.
  * SciDet-Bench: human reference paragraphs -> 0, AI generations -> 1.

Outputs:
  data/training_data/detector_sft_train.jsonl
  data/training_data/detector_eval.jsonl
  data/training_data/detector_sft_stats.json
"""

from __future__ import annotations

import collections
import glob
import json
import random
import re
import statistics
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/training_data"
SEED = 7
MAX_TOKENS_FILTER = 384


def resolve_tokenizer():
    from transformers import AutoTokenizer

    snaps = sorted(glob.glob(str(ROOT / "data/models/models--MayZhou--e5-small-lora-ai-generated-detector/snapshots/*")))
    for snap in reversed(snaps):
        if (Path(snap) / "config.json").is_file():
            return AutoTokenizer.from_pretrained(snap)
    return AutoTokenizer.from_pretrained("MayZhou/e5-small-lora-ai-generated-detector", cache_dir=str(ROOT / "data/models"))


def content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def jaccard(a: str, b: str) -> float:
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def main() -> int:
    rng = random.Random(SEED)
    tok = resolve_tokenizer()

    def fits(text: str, cap: int = MAX_TOKENS_FILTER) -> bool:
        return 12 <= len(tok(text, add_special_tokens=True, truncation=False)["input_ids"]) <= cap

    train: list[dict] = []
    evals: list[dict] = []
    stats: collections.Counter = collections.Counter()

    # ------------------------------------------------------------------ RAID
    raid_rows = [json.loads(line) for line in open(ROOT / "data/calibration/raid_samples.jsonl", encoding="utf-8") if line.strip()]
    by_label = collections.defaultdict(list)
    for row in raid_rows:
        by_label[int(row["label"])].append(row)
    for label, items in by_label.items():
        rng.shuffle(items)
        cut = int(len(items) * 0.8)
        for row in items[:cut]:
            train.append({"text": str(row["text"]).strip(), "label": label, "source": f"raid/{row.get('domain', '')}"})
            stats["raid_train"] += 1
        for row in items[cut:]:
            evals.append({"text": str(row["text"]).strip(), "label": label, "source": f"raid/{row.get('domain', '')}"})
            stats["raid_eval"] += 1

    # -------------------------------------------------------------- goHumanize
    go_files = sorted(glob.glob(str(ROOT / "data/models/datasets--gohumanize--gohumanize-open-humanizer-dataset/snapshots/*/*.jsonl")))
    for path in go_files:
        is_eval = path.endswith("test.jsonl")
        count = 0
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            ai, human = str(row.get("input", "")).strip(), str(row.get("output", "")).strip()
            if not ai or not human or not fits(ai) or not fits(human):
                continue
            if is_eval and count >= 120:
                break
            if not is_eval and count >= 450:
                break
            target = evals if is_eval else train
            target.append({"text": human, "label": 0, "source": f"gohumanize/{'eval' if is_eval else 'train'}"})
            target.append({"text": ai, "label": 1, "source": f"gohumanize/{'eval' if is_eval else 'train'}"})
            count += 1
            stats[f"gohumanize_{'eval' if is_eval else 'train'}_pairs"] += 1

    # ------------------------------------------------------------- jialinyyzz
    jl_path = DATA / "humanizer_data_rewrite_sft_redistributable.jsonl"
    if jl_path.is_file():
        jl_rows = [json.loads(line) for line in jl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng.shuffle(jl_rows)
        n_train = n_eval = 0
        for row in jl_rows:
            if row.get("lang", "en") != "en":
                continue
            dp, op = paragraphs(str(row.get("draft", ""))), paragraphs(str(row.get("original", "")))
            if not dp or len(dp) != len(op):
                continue
            sims = [jaccard(a, b) for a, b in zip(dp, op, strict=False)]
            if statistics.mean(sims) <= 0.25:
                continue
            is_val = row.get("split") == "validation"
            for a, b, sim in zip(dp, op, sims, strict=False):
                if not (0.25 < sim < 0.92):
                    continue
                a, b = re.sub(r"[ \t]+", " ", a).strip(), re.sub(r"[ \t]+", " ", b).strip()
                if not fits(a) or not fits(b):
                    continue
                if is_val and n_eval < 80:
                    evals.append({"text": b, "label": 0, "source": "jialinyyzz/eval"})
                    evals.append({"text": a, "label": 1, "source": "jialinyyzz/eval"})
                    n_eval += 1
                elif not is_val and n_train < 400:
                    train.append({"text": b, "label": 0, "source": "jialinyyzz/train"})
                    train.append({"text": a, "label": 1, "source": "jialinyyzz/train"})
                    n_train += 1
            if n_train >= 400 and n_eval >= 80:
                break
        stats["jialinyyzz_train_pairs"] += n_train
        stats["jialinyyzz_eval_pairs"] += n_eval

    # --------------------------------------------------------------- SciDet
    ai_path, human_path = DATA / "scidet_ai.parquet", DATA / "scidet_human.parquet"
    if ai_path.is_file() and human_path.is_file():
        ai_df = pd.read_parquet(ai_path)
        hu_df = pd.read_parquet(human_path)
        human_texts = [re.sub(r"\s+", " ", str(t)).strip() for t in hu_df["text"].tolist()]
        human_texts = [t for t in human_texts if fits(t)]
        rng.shuffle(human_texts)
        ai_texts = []
        for t in ai_df["text"].tolist():
            s = re.sub(r"\s+", " ", str(t)).strip()
            if fits(s):
                ai_texts.append(s)
            if len(ai_texts) >= 2400:
                break
        rng.shuffle(ai_texts)
        for t in human_texts[:240]:
            train.append({"text": t, "label": 0, "source": "scidet/human"})
            stats["scidet_human_train"] += 1
        for t in ai_texts[:640]:
            train.append({"text": t, "label": 1, "source": "scidet/ai"})
            stats["scidet_ai_train"] += 1
        for t in human_texts[240:340]:
            evals.append({"text": t, "label": 0, "source": "scidet/human_eval"})
        for t in ai_texts[640:740]:
            evals.append({"text": t, "label": 1, "source": "scidet/ai_eval"})
        stats["scidet_eval_rows"] += 200

    rng.shuffle(train)
    rng.shuffle(evals)

    def write(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    write(DATA / "detector_sft_train.jsonl", train)
    write(DATA / "detector_eval.jsonl", evals)
    summary = {
        "train_rows": len(train),
        "eval_rows": len(evals),
        "train_by_label": dict(collections.Counter(r["label"] for r in train)),
        "eval_by_label": dict(collections.Counter(r["label"] for r in evals)),
        "train_by_source": dict(collections.Counter(r["source"].split("/")[0] for r in train)),
        "eval_by_source": dict(collections.Counter(r["source"].split("/")[0] for r in evals)),
        "stats": dict(stats),
    }
    (DATA / "detector_sft_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
