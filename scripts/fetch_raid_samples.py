#!/usr/bin/env python3
"""Fetch a small labelled RAID sample for detector calibration/evaluation.

Uses the Hugging Face datasets-server filter endpoint, so we only download a
few hundred examples instead of the 8.7 GB RAID dataset. Output is JSONL with
text/label/domain/model. Label 0 = human, 1 = AI.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path


def fetch(where: str, length: int, offset: int, tries: int = 4) -> list[dict]:
    params = {"dataset": "liamdugan/raid", "config": "raid", "split": "train",
              "where": where, "length": length, "offset": offset}
    url = "https://datasets-server.huggingface.co/filter?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                data = json.load(response)
            return [row["row"] for row in data.get("rows", [])]
        except Exception as exc:  # noqa: BLE001
            if attempt == tries - 1:
                print(f"  failed offset {offset}: {exc}", flush=True)
                return []
            time.sleep(3)
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="data/calibration/raid_samples.jsonl")
    ap.add_argument("--human", type=int, default=240)
    ap.add_argument("--ai", type=int, default=240)
    args = ap.parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen: set[str] = set()
    per_call = 20
    human_offsets = list(range(0, 67000, 4000))[: max(1, args.human // per_call)]
    for offset in human_offsets:
        for row in fetch("\"model\"='human'", per_call, offset):
            text = (row.get("generation") or "").strip()
            if len(text) < 80 or row.get("id") in seen:
                continue
            seen.add(row.get("id"))
            rows.append({"text": text, "label": 0, "domain": row.get("domain", ""), "model": "human"})
            if sum(r["label"] == 0 for r in rows) >= args.human:
                break
        if sum(r["label"] == 0 for r in rows) >= args.human:
            break
    ai_models = ["chatgpt", "gpt2", "llama-chat"]
    ai_offsets = list(range(0, 120000, 5000))
    for model in ai_models:
        for offset in ai_offsets:
            if sum(r["label"] == 1 for r in rows) >= args.ai:
                break
            for row in fetch(f"\"model\"='{model}'", per_call, offset):
                text = (row.get("generation") or "").strip()
                if len(text) < 80 or row.get("id") in seen:
                    continue
                seen.add(row.get("id"))
                rows.append({"text": text, "label": 1, "domain": row.get("domain", ""), "model": model})
                if sum(r["label"] == 1 for r in rows) >= args.ai:
                    break
        if sum(r["label"] == 1 for r in rows) >= args.ai:
            break
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    human_n = sum(r["label"] == 0 for r in rows)
    ai_n = sum(r["label"] == 1 for r in rows)
    domains = sorted({r["domain"] for r in rows})
    print(f"Saved {len(rows)} samples ({human_n} human, {ai_n} AI) to {out_path}. Domains: {', '.join(domains)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
