#!/usr/bin/env python3
"""Build the custom humanizer SFT dataset from openly licensed AI->human pairs.

Sources (both real human originals, not humanizer outputs):
  1. gohumanize/gohumanize-open-humanizer-dataset (CC-BY-4.0): AI-styled web /
     nonfiction / fiction passages paired with the human original.
  2. jialinyyzz/humanizer-data rewrite_sft/redistributable (tier A: public
     domain / CC-BY / ODC-BY): AI drafts paired with human originals from
     Congressional Research Service reports, eLife peer reviews, PeerRead and
     peS2o. Long documents are split into paragraph pairs only when both sides
     have the same paragraph count and each paired paragraph keeps the same
     content (content-word Jaccard 0.25-0.92); anything else is skipped.

Rows are whole pairs no longer than --max-tokens per side (default 320), so
training never truncates and matches the app's ~1,464-char inference chunks.

Outputs:
  data/training_data/humanizer_sft_train.jsonl
  data/training_data/humanizer_sft_val.jsonl
  data/training_data/humanizer_sft_stats.json

Usage:
    .venv/bin/python scripts/build_humanizer_sft_dataset.py
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
import shutil
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STOP = set(
    "the a an and or of to in for on with that this is are was were be been as by at from it its "
    "their they we you i not but have has had will would can could also more than which who whom "
    "whose into over under about after before between during while such other some many most all "
    "any no nor only own same so than too very s t just don should now".split()
)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP and len(w) > 2}


def jaccard(a: str, b: str) -> float:
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def resolve_tokenizer():
    from transformers import AutoTokenizer

    snaps = sorted(glob.glob(str(ROOT / "data/models/models--danibor--flan-t5-base-humanizer/snapshots/*")))
    for snap in reversed(snaps):
        if (Path(snap) / "model.safetensors").is_file():
            return AutoTokenizer.from_pretrained(snap)
    # Cloud fallback: download from Hugging Face (public repo).
    return AutoTokenizer.from_pretrained("danibor/flan-t5-base-humanizer")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build custom humanizer SFT dataset")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--max-crs", type=int, default=1200, help="cap for Congressional Research Service pairs")
    ap.add_argument("--max-elife", type=int, default=900, help="cap for eLife peer-review pairs")
    ap.add_argument("--max-gohumanize", type=int, default=0, help="0 = keep every fitting gohumanize pair")
    ap.add_argument("--val-per-source", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data/training_data")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = resolve_tokenizer()

    def ntok(text: str) -> int:
        return len(tok(text, add_special_tokens=True)["input_ids"])

    def fits(src: str, tgt: str) -> bool:
        if not src or not tgt:
            return False
        a, b = ntok(src), ntok(tgt)
        return 12 <= a <= args.max_tokens and 12 <= b <= args.max_tokens

    train: list[dict] = []
    val: list[dict] = []
    skipped: collections.Counter = collections.Counter()

    # ------------------------------------------------------------------ 1. goHumanize
    go_files = sorted(glob.glob(str(ROOT / "data/models/datasets--gohumanize--gohumanize-open-humanizer-dataset/snapshots/*/*.jsonl")))
    go_train_path = next((p for p in go_files if p.endswith("train.jsonl")), None)
    go_test_path = next((p for p in go_files if p.endswith("test.jsonl")), None)
    if not go_train_path:
        # Cloud fallback: download the public goHumanize dataset split files.
        try:
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                "gohumanize/gohumanize-open-humanizer-dataset",
                "train.jsonl", repo_type="dataset", local_dir=str(ROOT / "data/training_data/gohumanize"),
            )
            hf_hub_download(
                "gohumanize/gohumanize-open-humanizer-dataset",
                "test.jsonl", repo_type="dataset", local_dir=str(ROOT / "data/training_data/gohumanize"),
            )
            go_train_path = str(ROOT / "data/training_data/gohumanize/train.jsonl")
            go_test_path = str(ROOT / "data/training_data/gohumanize/test.jsonl")
        except Exception as exc:  # noqa: BLE001
            raise FileNotFoundError(
                "goHumanize dataset not found locally and the HF download failed; run scripts/fetch_raid_samples.py first"
            ) from exc

    def load_jsonl(path: str) -> list[dict]:
        return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]

    go_train = load_jsonl(go_train_path)
    go_rows = []
    for row in go_train:
        src, tgt = clean_text(row.get("input", "")), clean_text(row.get("output", ""))
        if not fits(src, tgt):
            skipped["gohumanize_too_long_or_empty"] += 1
            continue
        overlap = jaccard(src, tgt)
        if overlap >= 0.95:
            skipped["gohumanize_near_identical"] += 1
            continue
        go_rows.append({
            "input": src, "output": tgt, "source": "gohumanize/open-humanizer-dataset",
            "category": str(row.get("category", "")), "overlap": round(overlap, 3),
        })
    rng.shuffle(go_rows)
    if args.max_gohumanize:
        go_rows = go_rows[: args.max_gohumanize]
    train.extend(go_rows)

    if go_test_path:
        held = []
        for row in load_jsonl(go_test_path):
            src, tgt = clean_text(row.get("input", "")), clean_text(row.get("output", ""))
            if fits(src, tgt):
                held.append({
                    "input": src, "output": tgt, "source": "gohumanize/open-humanizer-dataset",
                    "category": str(row.get("category", "")),
                })
            if len(held) >= args.val_per_source:
                break
        val.extend(held)

    # ------------------------------------------------------- 2. jialinyyzz humanizer-data
    jl_path = ROOT / "data/training_data/humanizer_data_rewrite_sft_redistributable.jsonl"
    if not jl_path.is_file():
        # Cloud fallback: download the redistributable split straight from HF.
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                "jialinyyzz/humanizer-data",
                "rewrite_sft/redistributable.jsonl",
                repo_type="dataset",
                local_dir=str(ROOT / "data/training_data"),
            )
            # hf_hub_download keeps the repo's sub-path under local_dir.
            downloaded = Path(downloaded)
            candidates = [
                downloaded,
                ROOT / "data/training_data/rewrite_sft/redistributable.jsonl",
                jl_path,
            ]
            source_path = next((c for c in candidates if c.is_file()), None)
            if source_path is not None and source_path != jl_path:
                shutil.copyfile(source_path, jl_path)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: could not fetch jialinyyzz/humanizer-data ({exc}); training on goHumanize only")
    if jl_path.is_file():
        jl_rows = [r for r in load_jsonl(str(jl_path)) if r.get("lang", "en") == "en"]

        def collect(split: str, cap_by_origin: dict[str, int] | None) -> list[dict]:
            by_origin: dict[str, list[dict]] = collections.defaultdict(list)
            for row in jl_rows:
                if row.get("split") != split:
                    continue
                dp, op = paragraphs(row.get("draft", "")), paragraphs(row.get("original", ""))
                if not dp or len(dp) != len(op):
                    skipped[f"jialinyyzz_{split}_unequal_paragraphs"] += 1
                    continue
                sims = [jaccard(a, b) for a, b in zip(dp, op, strict=False)]
                if statistics.mean(sims) <= 0.25:
                    skipped[f"jialinyyzz_{split}_misaligned_doc"] += 1
                    continue
                origin = str(row.get("source", ""))
                for a, b, sim in zip(dp, op, sims, strict=False):
                    if not (0.25 < sim < 0.92):
                        skipped[f"jialinyyzz_{split}_paragraph_overlap"] += 1
                        continue
                    src, tgt = clean_text(a), clean_text(b)
                    if not fits(src, tgt):
                        skipped[f"jialinyyzz_{split}_paragraph_too_long_or_short"] += 1
                        continue
                    by_origin[origin].append({
                        "input": src, "output": tgt, "source": "jialinyyzz/humanizer-data",
                        "category": str(row.get("genre", "")), "origin": origin,
                        "overlap": round(sim, 3),
                    })
            out: list[dict] = []
            for origin, items in sorted(by_origin.items()):
                rng.shuffle(items)
                cap = (cap_by_origin or {}).get(origin)
                if cap is not None:
                    skipped[f"jialinyyzz_{split}_capped_{origin}"] += max(0, len(items) - cap)
                    items = items[:cap]
                out.extend(items)
            return out

        caps = {
            "Congressional Research Service reports": args.max_crs,
            "eLife peer reviews and decision letters": args.max_elife,
        }
        jl_train = collect("train", caps)
        train.extend(jl_train)

        jl_val = collect("validation", None)
        rng.shuffle(jl_val)
        val.extend(jl_val[: max(args.val_per_source, 40)])
    else:
        print(f"WARNING: {jl_path} missing; training only on goHumanize")

    # Dedupe train/val by normalised input and keep splits disjoint.
    def key(row: dict) -> str:
        return re.sub(r"\s+", " ", row["input"].lower()).strip()

    seen = set()
    val_keys = {key(r) for r in val}
    clean_train = []
    for row in train:
        k = key(row)
        if k in seen or k in val_keys:
            skipped["duplicate_or_in_val"] += 1
            continue
        seen.add(k)
        clean_train.append(row)
    val_seen = set()
    clean_val = []
    for row in val:
        k = key(row)
        if k in val_keys and k not in val_seen:
            val_seen.add(k)
            clean_val.append(row)
    rng.shuffle(clean_train)

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_path, val_path = out_dir / "humanizer_sft_train.jsonl", out_dir / "humanizer_sft_val.jsonl"
    write_jsonl(train_path, clean_train)
    write_jsonl(val_path, clean_val)

    len_in = [ntok(r["input"]) for r in clean_train]
    len_out = [ntok(r["output"]) for r in clean_train]
    stats = {
        "max_tokens": args.max_tokens,
        "train_rows": len(clean_train),
        "val_rows": len(clean_val),
        "train_by_source": dict(collections.Counter(r["source"] for r in clean_train)),
        "train_by_origin": dict(collections.Counter(r.get("origin", r.get("category", "")) for r in clean_train)),
        "input_tokens_median": statistics.median(len_in),
        "output_tokens_median": statistics.median(len_out),
        "input_tokens_max": max(len_in),
        "output_tokens_max": max(len_out),
        "skipped": dict(skipped),
        "note": "Only openly licensed human originals; no truncation; no synthetic humanizer outputs.",
    }
    (out_dir / "humanizer_sft_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {train_path} and {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
