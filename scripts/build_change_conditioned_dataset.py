#!/usr/bin/env python3
"""Build the change-conditioned humanization dataset requested by the user.

Each row has exactly the three concepts asked for:
  * ai_input          - the AI-generated text
  * human_output      - the authentic HUMAN-written original (never AI/humanizer text)
  * changed_fraction  - how much the text changed, using the SAME formula as the UI:
                        1 - SequenceMatcher(ai_input.split(), human_output.split()).ratio()
  * change_percent    - changed_fraction * 100 (e.g. 42.0)

Sources (all targets are human originals, all openly licensed):
  1. gohumanize/open-humanizer-dataset (CC-BY-4.0)      train + test
  2. jialinyyzz/humanizer-data rewrite_sft/redistributable  paragraph pairs
  3. SpeedAI-Lab/SciDet-Bench (MIT)                     ai.parquet -> human_id -> human.parquet
     (only the ai->human-reference pairs; the humanizer 'ai-attack' rewrites are excluded)

Rows are kept whole and limited to --max-tokens per side (default 320) so the
T5 custom humanizer can train on every row without truncation.

Outputs:
  data/training_data/change_conditioned_sft_train.jsonl
  data/training_data/change_conditioned_sft_val.jsonl
  data/training_data/change_conditioned_sft_stats.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
import statistics
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/training_data"


def resolve_tokenizer():
    from transformers import AutoTokenizer

    snaps = sorted(glob.glob(str(ROOT / "data/models/models--danibor--flan-t5-base-humanizer/snapshots/*")))
    for snap in reversed(snaps):
        if (Path(snap) / "model.safetensors").is_file():
            return AutoTokenizer.from_pretrained(snap)
    return AutoTokenizer.from_pretrained("danibor/flan-t5-base-humanizer")


def ui_changed_fraction(source: str, output: str) -> float:
    """Exact same computation as app/main.py humanize endpoint."""
    return float(1.0 - SequenceMatcher(None, source.split(), output.split(), autojunk=False).ratio())


def content_jaccard(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z0-9']+", a.lower()))
    wb = set(re.findall(r"[a-z0-9']+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = resolve_tokenizer()

    def ntok(text: str) -> int:
        return len(tok(text, add_special_tokens=True)["input_ids"])

    def fits(a: str, b: str) -> bool:
        if not a or not b:
            return False
        return 12 <= ntok(a) <= args.max_tokens and 12 <= ntok(b) <= args.max_tokens

    def make_row(ai_text: str, human_text: str, source: str, category: str, split_fit: bool = True) -> dict:
        frac = ui_changed_fraction(ai_text, human_text)
        return {
            "ai_input": ai_text,
            "human_output": human_text,
            "changed_fraction": round(frac, 4),
            "change_percent": round(frac * 100, 1),
            "source": source,
            "category": category,
            **({"fit": split_fit} if not split_fit else {}),
        }

    rows: list[dict] = []
    skipped: collections.Counter = collections.Counter()

    # ---------------------------------------------------------------- 1. goHumanize
    go_files = sorted(glob.glob(str(ROOT / "data/models/datasets--gohumanize--gohumanize-open-humanizer-dataset/snapshots/*/*.jsonl")))
    for path in go_files:
        split = "val" if path.endswith("test.jsonl") else "train"
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            a, h = str(r.get("input", "")).strip(), str(r.get("output", "")).strip()
            if not fits(a, h):
                skipped[f"gohumanize_{split}_too_long_or_short"] += 1
                continue
            row = make_row(a, h, f"gohumanize/{split}", str(r.get("category", "")))
            rows.append(row)
            skipped["_val"] += 0  # placeholder

    # ------------------------------------------------------- 2. jialinyyzz humanizer-data
    jl_path = DATA / "humanizer_data_rewrite_sft_redistributable.jsonl"
    if jl_path.is_file():
        jl_rows = [json.loads(line) for line in jl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in jl_rows:
            if r.get("lang", "en") != "en":
                continue
            split = "val" if r.get("split") == "validation" else "train"
            dp, op = paragraphs(str(r.get("draft", ""))), paragraphs(str(r.get("original", "")))
            if not dp or len(dp) != len(op):
                skipped[f"jialinyyzz_{split}_unequal_paragraphs"] += 1
                continue
            sims = [content_jaccard(a, b) for a, b in zip(dp, op, strict=False)]
            if statistics.mean(sims) <= 0.25:
                skipped[f"jialinyyzz_{split}_misaligned_doc"] += 1
                continue
            for a, b, sim in zip(dp, op, sims, strict=False):
                if not (0.25 < sim < 0.92):
                    continue
                a, b = re.sub(r"[ \t]+", " ", a).strip(), re.sub(r"[ \t]+", " ", b).strip()
                if not fits(a, b):
                    skipped[f"jialinyyzz_{split}_paragraph_not_fit"] += 1
                    continue
                rows.append(make_row(a, b, f"jialinyyzz/{split}", str(r.get("genre", ""))))

    # --------------------------------------------------------------- 3. SciDet-Bench
    ai_path, human_path = DATA / "scidet_ai.parquet", DATA / "scidet_human.parquet"
    if ai_path.is_file() and human_path.is_file():
        ai = pd.read_parquet(ai_path)
        human = pd.read_parquet(human_path)
        by_id = human.set_index("id")["text"].to_dict()
        gen_counts: collections.Counter = collections.Counter()
        kept = 0
        # Cap per human source so one paper cannot dominate.
        per_human: collections.Counter = collections.Counter()
        for _, r in ai.iterrows():
            hid = r.get("human_id")
            if hid not in by_id:
                skipped["scidet_missing_human"] += 1
                continue
            if per_human[hid] >= 8:
                skipped["scidet_per_human_cap"] += 1
                continue
            a, h = str(r.get("text", "")).strip(), str(by_id[hid]).strip()
            if not fits(a, h):
                skipped["scidet_not_fit"] += 1
                continue
            rows.append(make_row(a, h, "scidet/ai->human_reference", f"{r.get('generator', '')}/{r.get('task', '')}"))
            gen_counts[str(r.get("task", ""))] += 1
            per_human[hid] += 1
            kept += 1
        skipped["_scidet_kept"] += kept

    # ---------------------------------------------------------------- dedupe + split
    def key(r: dict) -> str:
        return re.sub(r"\s+", " ", r["ai_input"].lower()).strip()[:400]

    seen: set[str] = set()
    clean: list[dict] = []
    for r in rows:
        k = key(r)
        if k in seen:
            skipped["duplicate_ai_input"] += 1
            continue
        seen.add(k)
        clean.append(r)

    val = [r for r in clean if r["source"].endswith("/val")]
    train = [r for r in clean if not r["source"].endswith("/val")]
    rng.shuffle(train)
    rng.shuffle(val)
    # Also hold out a small random slice from SciDet for validation.
    sci_rows = [r for r in train if r["source"].startswith("scidet")]
    rng.shuffle(sci_rows)
    sci_hold = sci_rows[: max(1, min(200, len(sci_rows) // 10))]
    hold_ids = {id(r) for r in sci_hold}
    train = [r for r in train if id(r) not in hold_ids]
    val.extend(sci_hold)
    rng.shuffle(val)

    # Change buckets + change-conditioned training format:
    #   control_percent is the requested edit strength (10/30/50/70/100);
    #   training_input carries it as text so the T5 SFT can learn the control;
    #   training_output is always the authentic human original.
    BUCKETS = [(20, 10), (40, 30), (60, 50), (80, 70), (101, 100)]

    def enrich(row: dict) -> dict:
        pct = float(row["change_percent"])
        for upper, target in BUCKETS:
            if pct < upper:
                row["change_bucket"] = f"{target}%" if target == 100 else f"{target}%"
                row["control_percent"] = target
                break
        row["training_input"] = (
            f"Rewrite this text changing about {row['control_percent']}% of its words "
            f"({'rewrite whole sentences' if row['control_percent'] >= 100 else 'restructure as needed'}):\n"
            + row["ai_input"]
        )
        row["training_output"] = row["human_output"]
        return row

    train = [enrich(r) for r in train]
    val = [enrich(r) for r in val]

    # The 80-100% bucket is tiny (~4%); oversample it 4x so "100%" gets learned.
    high = [r for r in train if r["control_percent"] == 100]
    print(f"high-change oversample: {len(high)} rows x4 -> {len(high) * 4}")
    train = train + high + high + high
    rng.shuffle(train)

    def write(path: Path, items: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for row in items:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_path, val_path = DATA / "change_conditioned_sft_train.jsonl", DATA / "change_conditioned_sft_val.jsonl"
    write(train_path, train)
    write(val_path, val)

    def pct_stats(items: list[dict]) -> dict:
        vals = sorted(r["change_percent"] for r in items)
        if not vals:
            return {}
        return {
            "n": len(vals),
            "min": round(vals[0], 1),
            "q25": round(vals[int(0.25 * (len(vals) - 1))], 1),
            "median": round(vals[len(vals) // 2], 1),
            "q75": round(vals[int(0.75 * (len(vals) - 1))], 1),
            "max": round(vals[-1], 1),
            "mean": round(sum(vals) / len(vals), 1),
        }

    by_source = collections.defaultdict(list)
    for r in train:
        by_source[r["source"]].append(r)
    by_source_val = collections.defaultdict(list)
    for r in val:
        by_source_val[r["source"]].append(r)
    stats = {
        "schema": ["ai_input", "human_output", "changed_fraction", "change_percent", "source", "category"],
        "change_formula": "changed_fraction = 1 - SequenceMatcher(None, ai_input.split(), human_output.split(), autojunk=False).ratio(); change_percent = 100 * changed_fraction",
        "max_tokens_per_side": args.max_tokens,
        "train_rows": len(train),
        "val_rows": len(val),
        "control_percent_counts_train": dict(collections.Counter(r["control_percent"] for r in train)),
        "high_change_note": "80-100% change rows are oversampled 4x to teach whole-sentence rewriting at control 100%.",
        "train_by_source": {k: len(v) for k, v in sorted(by_source.items())},
        "val_by_source": {k: len(v) for k, v in sorted(by_source_val.items())},
        "change_percent_stats": {k: pct_stats(v) for k, v in sorted(by_source.items())},
        "change_percent_stats_val": {k: pct_stats(v) for k, v in sorted(by_source_val.items())},
        "change_percent_stats_all_train": pct_stats(train),
        "skipped": dict(skipped),
    }
    (DATA / "change_conditioned_sft_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {train_path} and {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
