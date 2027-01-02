#!/usr/bin/env python3
"""Reversed rewrite SFT pipeline (human -> external AI 100% rewrite -> AI->human pair).

Correct orientation requested by the user
-----------------------------------------
1. Start from an authentic HUMAN text H (training-split human originals from
   goHumanize, jialinyyzz, SciDet-Bench human references, clean RAID human docs).
2. Send H to a keyless public LLM endpoint and ask it to rewrite the text 100%
   from top to bottom (aim for 80-100% different words) while keeping meaning,
   facts, names, numbers and approximate length.
3. Receive the AI rewrite A. Measure change % with the UI formula
   `1 - SequenceMatcher(H.words, A.words).ratio()` and map it to the trained
   bucket (10/30/50/70/100).
4. RUN IT IN REVERSE for training: the AI rewrite A becomes the humanizer INPUT
   and the original human text H becomes the TARGET:
       training_input  = style_prompt_prefix(control) + A
       training_output = H  (authentic human writing)
   So every high-change pair teaches the local T5 humanizer to map a heavily
   rewritten AI text back to the original human wording and structure.

This is the opposite of the earlier remote-rewrite pass, which rewrote AI
inputs and used LLM output as targets. Here targets are always human text;
only the input side is an LLM rewrite.

Examples:
    .venv/bin/python scripts/build_reversed_rewrite_sft.py collect --limit 20 --workers 3 --providers horde
    .venv/bin/python scripts/build_reversed_rewrite_sft.py build --min-change 0.65 --show 5
    .venv/bin/python scripts/build_reversed_rewrite_sft.py mix --repeat 6 --replay-100 260 --replay-70 180 --replay-50 80
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from generate_remote_rewrite_sft import (  # noqa: E402
    DATA,
    SEED,
    Endpoint,
    _clean_rewrite,
    _missing_proper_names,
    build_endpoints,
)

from app.core.ai_vocab import style_prompt_prefix  # noqa: E402
from app.core.meaning import score_meaning  # noqa: E402

HUMAN_INPUTS = DATA / "reversed_human_inputs.jsonl"
RAW = DATA / "reversed_raw.jsonl"
PAIRS = DATA / "reversed_rewrite_pairs.jsonl"
PAIRS_VAL = DATA / "reversed_rewrite_pairs_val.jsonl"
STATS = DATA / "reversed_rewrite_stats.json"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ascii_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ord(c) < 128) / len(letters)


def _clean_human(text: str, min_words: int = 35, max_words: int = 150) -> bool:
    text = " ".join(str(text or "").split())
    if not text or len(text.split()) < min_words or len(text.split()) > max_words:
        return False
    if any(ch in text for ch in "\\{}|<>`[]"):
        return False
    if "http" in text.lower() or "@" in text:
        return False
    if _ascii_ratio(text) < 0.97:
        return False
    if not (text[0].isupper() or text[0].isdigit() or text[0] in "\"'"):
        return False
    if text[-1] not in '.!?"':
        return False
    if sum(1 for c in text if c in "=^_$") > 2:
        return False
    if text.lower().startswith(("figure ", "table ", "fig. ", "appendix ")):
        return False
    return True


def build_human_pool(limit: int = 0) -> list[dict]:
    if HUMAN_INPUTS.is_file():
        rows = _load_jsonl(HUMAN_INPUTS)
        return rows[:limit] if limit else rows
    rng = random.Random(SEED)
    seen: set[str] = set()
    buckets: dict[str, list[dict]] = collections.defaultdict(list)

    def add(text: str, origin: str, source: str, category: str = "") -> bool:
        text = " ".join(str(text or "").split())
        if not _clean_human(text):
            return False
        key = re.sub(r"\W+", " ", text.lower()).strip()[:180]
        if not key or key in seen:
            return False
        seen.add(key)
        buckets[origin].append({
            "id": hashlib.sha1(("human|" + text).encode("utf-8")).hexdigest()[:12],
            "text": text,
            "origin": origin,
            "source": source,
            "category": category,
            "words": len(text.split()),
        })
        return True

    # Human originals from the change-conditioned training splits (never val files).
    cc = _load_jsonl(DATA / "change_conditioned_sft_train.jsonl")
    by_origin: dict[str, list[str]] = collections.defaultdict(list)
    seen_h: set[str] = set()
    for row in cc:
        origin = row.get("source", "").split("/")[0]
        if origin not in ("gohumanize", "jialinyyzz", "scidet"):
            continue
        human = row.get("human_output", "")
        if human in seen_h:
            continue
        seen_h.add(human)
        by_origin[origin].append(json.dumps({"text": human, "source": row.get("source", ""), "category": row.get("category", "")}))
    for origin in by_origin:
        rng.shuffle(by_origin[origin])
    for origin, quota in (("scidet", 280), ("gohumanize", 280), ("jialinyyzz", 240)):
        kept = 0
        for item in by_origin[origin]:
            if kept >= quota:
                break
            record = json.loads(item)
            if add(record["text"], origin, record["source"], record["category"]):
                kept += 1

    # Clean human RAID training documents.
    det_train = _load_jsonl(DATA / "detector_sft_train.jsonl")
    raid_human = [r for r in det_train if r.get("source", "").startswith("raid/") and int(r.get("label", 0)) == 0]
    rng.shuffle(raid_human)
    kept = 0
    for row in raid_human:
        if kept >= 180:
            break
        if add(row.get("text", ""), "raid", row.get("source", ""), "raid_human"):
            kept += 1

    order = ["scidet", "gohumanize", "jialinyyzz", "raid"]
    pooled: list[dict] = []
    while any(buckets[o] for o in order):
        for origin in order:
            if buckets[origin]:
                pooled.append(buckets[origin].pop(0))
    with open(HUMAN_INPUTS, "w", encoding="utf-8") as fh:
        for row in pooled:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Built human input pool: {len(pooled)} human texts -> {HUMAN_INPUTS}", flush=True)
    print("  origins:", dict(collections.Counter(r["origin"] for r in pooled)), flush=True)
    return pooled[:limit] if limit else pooled


def collect(args) -> int:
    pool = build_human_pool()
    done_ids = {r["id"] for r in _load_jsonl(RAW) if r.get("ok")}
    pending = [row for row in pool if row["id"] not in done_ids]
    if args.only:
        pending = [row for row in pending if row["id"] in set(args.only.split(","))]
    if not pending:
        print("Nothing pending; all human inputs already have responses.", flush=True)
    pending = pending[: args.limit] if args.limit else pending
    endpoints = build_endpoints(args.providers)
    print(f"Collecting AI rewrites of {len(pending)} HUMAN inputs via {[e.name for e in endpoints]} ({args.workers} workers)", flush=True)
    print(f"Already done: {len(done_ids)}", flush=True)

    lock = threading.Lock()
    stop = threading.Event()
    counter = {"ok": 0, "failed": 0, "done": 0}
    started = time.time()

    def pick_endpoint() -> Endpoint | None:
        while not stop.is_set():
            for ep in endpoints:
                if ep.reserve():
                    return ep
            waits = [ep.wait_seconds() for ep in endpoints]
            soonest = min((w for w in waits if w > 0), default=0.5)
            time.sleep(max(0.05, min(1.0, soonest)))
        return None

    def worker() -> None:
        while not stop.is_set():
            with lock:
                if not pending:
                    return
                row = pending.pop(0)
            attempts = 0
            errors: list[str] = []
            while attempts < args.max_attempts and not stop.is_set():
                attempts += 1
                ep = pick_endpoint()
                if ep is None:
                    return
                content, error = ep.call(row["text"])
                if content is not None:
                    with lock:
                        ep.ok += 1
                        counter["ok"] += 1
                        counter["done"] += 1
                        _append_jsonl(RAW, {
                            "id": row["id"], "human_text": row["text"], "origin": row["origin"],
                            "human_source": row["source"], "provider": ep.name, "model": ep.model,
                            "rewrite_raw": content, "elapsed_attempts": attempts, "ok": True,
                            "error": "", "created_at": int(time.time()),
                        })
                        if counter["done"] % 5 == 0:
                            rate = (time.time() - started) / max(1, counter["done"])
                            print(f"  {counter['done']} done ({counter['ok']} ok, {counter['failed']} failed, {rate:.1f}s/item) | "
                                  + ", ".join(repr(e) for e in endpoints), flush=True)
                    break
                with lock:
                    ep.failed += 1
                    errors.append(f"{ep.name}: {error}")
                    print(f"  ! {row['id']} {ep.name}: {error[:150]}", flush=True)
                if "429" in error:
                    time.sleep(min(5.0, 1.0 + attempts))
            else:
                with lock:
                    counter["failed"] += 1
                    counter["done"] += 1
                    _append_jsonl(RAW, {
                        "id": row["id"], "human_text": row["text"], "origin": row["origin"],
                        "human_source": row["source"], "provider": "", "model": "",
                        "rewrite_raw": "", "elapsed_attempts": attempts, "ok": False,
                        "error": " | ".join(errors)[:500], "created_at": int(time.time()),
                    })
                    print(f"  x {row['id']} failed after {attempts} attempts: {errors[-1][:160]}", flush=True)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, args.workers))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stop.set()
    print(f"Collection finished in {time.time() - started:.1f}s: {counter['ok']} ok, {counter['failed']} failed", flush=True)
    for ep in endpoints:
        print("  ", repr(ep), flush=True)
    return 0


def evaluate_reversed(human: str, raw_rewrite: str, min_change: float = 0.65) -> dict:
    """Validate AI rewrite A against human original H; return metrics + rejection reason."""
    ai_text = _clean_rewrite(raw_rewrite)
    result: dict = {"ai_rewrite": ai_text, "reason": ""}
    if not ai_text:
        result["reason"] = "empty"
        return result
    lower = ai_text.lower()
    meta = ("here is", "here's", "sure,", "sure ", "certainly", "of course", "rewritten text", "rewrite:",
            "below is", "as requested", "i hope", "let me", "okay,", "ok,")
    if any(lower.startswith(p) for p in meta):
        result["reason"] = "meta_preamble"
        return result
    if "```" in ai_text or ai_text.startswith(("#", "- ", "* ", "1. ", "2. ")) or "\n\n" in ai_text:
        result["reason"] = "markdown_or_multiline"
        return result
    if not (ai_text[0].isupper() or ai_text[0].isdigit() or ai_text[0] in "\"'“"):
        result["reason"] = "bad_start"
        return result
    if ai_text[-1] not in ".!?\"”'":
        result["reason"] = "incomplete_ending"
        return result
    h_words, a_words = human.split(), ai_text.split()
    if len(a_words) < 8:
        result["reason"] = "too_short"
        return result
    ratio = len(a_words) / max(1, len(h_words))
    result["length_ratio"] = round(ratio, 4)
    if not (0.58 <= ratio <= 1.50):
        result["reason"] = "length_ratio"
        return result
    changed = 1.0 - SequenceMatcher(None, h_words, a_words, autojunk=False).ratio()
    result["changed_fraction"] = round(changed, 4)
    result["change_percent"] = round(changed * 100, 1)
    if changed < min_change:
        result["reason"] = "change_too_low"
        return result
    meaning = score_meaning(human, ai_text)
    result["meaning"] = meaning.score
    result["entity_recall"] = meaning.entity_recall
    result["missing_entities"] = meaning.missing_entities
    if meaning.missing_entities or meaning.entity_recall < 0.999:
        result["reason"] = "missing_protected_entity"
        return result
    missing_names = _missing_proper_names(human, ai_text)
    result["missing_names"] = missing_names
    if missing_names:
        result["reason"] = "missing_proper_name"
        return result
    if meaning.score < 0.18:
        result["reason"] = "meaning_too_low"
        return result
    pct = changed * 100
    if pct < 20:
        control = 10
    elif pct < 40:
        control = 30
    elif pct < 60:
        control = 50
    elif pct < 80:
        control = 70
    else:
        control = 100
    result["control_percent"] = control
    return result


def _score_detector(inputs: list[str], targets: list[str]) -> tuple[list[float], list[float]] | None:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        d = ROOT / "data/finetuned/detector-e5-raid"
        if not (d / "model.safetensors").is_file():
            return None
        tok = AutoTokenizer.from_pretrained(str(d))
        model = AutoModelForSequenceClassification.from_pretrained(str(d)).eval()
        cal = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None

    def score(texts: list[str]) -> list[float]:
        import math

        raw = []
        with torch.inference_mode():
            for start in range(0, len(texts), 12):
                batch = texts[start:start + 12]
                enc = tok(batch, padding=True, truncation=True, max_length=384, return_tensors="pt")
                logits = model(**enc).logits.float()
                raw.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
        out = []
        for p in raw:
            p = max(1e-5, min(1 - 1e-5, p))
            z = float(cal["a"]) * math.log(p / (1 - p)) + float(cal["b"])
            out.append(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))
        return out

    return score(inputs), score(targets)


def build_pairs(min_change: float = 0.65) -> tuple[list[dict], dict]:
    raw = _load_jsonl(RAW)
    ok_rows = [r for r in raw if r.get("ok") and str(r.get("rewrite_raw", "")).strip()]
    accepted: list[dict] = []
    rejects: collections.Counter = collections.Counter()
    seen_human: set[str] = set()
    for row in ok_rows:
        human = row["human_text"]
        if human in seen_human:
            rejects["duplicate_human"] += 1
            continue
        seen_human.add(human)
        ev = evaluate_reversed(human, row["rewrite_raw"], min_change=min_change)
        if ev["reason"]:
            rejects[ev["reason"]] += 1
            continue
        ai_text = ev["ai_rewrite"]
        accepted.append({
            "id": row["id"],
            # Correct training orientation: AI rewrite on the input side, HUMAN text as target.
            "ai_input": ai_text,
            "human_output": human,
            "training_input": style_prompt_prefix(ev["control_percent"]) + ai_text,
            "training_output": human,
            "changed_fraction": ev["changed_fraction"],
            "change_percent": ev["change_percent"],
            "control_percent": ev["control_percent"],
            "length_ratio": ev["length_ratio"],
            "meaning": round(float(ev["meaning"]), 4),
            "entity_recall": round(float(ev["entity_recall"]), 4),
            "origin": row.get("origin", ""),
            "human_source": row.get("human_source", ""),
            "provider": row.get("provider", ""),
            "model": row.get("model", ""),
            "source": f"reversed/{row.get('provider', 'unknown')}",
            "input_kind": "ai_rewrite",
            "target_kind": "human",
            "llm_rewrite_side": "input",
            "orientation": "human H -> external AI rewrite A; training pair A -> H",
            "style_tags": ["reversed_pair", "human_target", "high_change", "remote_api_generated"],
            "created_at": row.get("created_at"),
        })
    det = _score_detector([r["ai_input"] for r in accepted], [r["human_output"] for r in accepted]) if accepted else None
    if det is not None:
        before, after = det
        for row, b, a in zip(accepted, before, after, strict=False):
            row["detector_input_ai"] = round(b, 4)
            row["detector_target_human"] = round(a, 4)
            row["detector_delta"] = round(a - b, 4)
    changes = [r["changed_fraction"] for r in accepted]
    stats = {
        "raw_responses_ok": len(ok_rows),
        "raw_responses_total": len(raw),
        "accepted_pairs": len(accepted),
        "min_change_filter": min_change,
        "rejected": dict(rejects),
        "control_percent_counts": dict(collections.Counter(r["control_percent"] for r in accepted)),
        "origin_counts": dict(collections.Counter(r["origin"] for r in accepted)),
        "provider_counts": dict(collections.Counter(r["provider"] for r in accepted)),
        "changed_fraction": {
            "median": round(sorted(changes)[len(changes) // 2], 3) if changes else None,
            "mean": round(sum(changes) / len(changes), 3) if changes else None,
            "min": round(min(changes), 3) if changes else None,
            "max": round(max(changes), 3) if changes else None,
        },
        "length_ratio_mean": round(sum(r["length_ratio"] for r in accepted) / len(accepted), 3) if accepted else None,
        "orientation": "REVERSED: human H -> external AI rewrite A; SFT pair input=A (AI rewrite), target=H (authentic human)",
        "target_kind": "human",
        "input_kind": "ai_rewrite",
        "change_formula": "1 - SequenceMatcher(None, human.words, ai_rewrite.words).ratio() (symmetric)",
        "filters": {
            "min_change": min_change, "length_ratio": "0.58..1.50", "complete_sentence": True,
            "protected_entities_preserved_in_ai_rewrite": True, "proper_names_preserved_in_ai_rewrite": True,
            "meta_preamble_rejected": True,
        },
    }
    if accepted and "detector_delta" in accepted[0]:
        stats["detector"] = {
            "mean_input_ai_rewrite": round(sum(r["detector_input_ai"] for r in accepted) / len(accepted), 4),
            "mean_target_human": round(sum(r["detector_target_human"] for r in accepted) / len(accepted), 4),
            "mean_delta": round(sum(r["detector_delta"] for r in accepted) / len(accepted), 4),
            "human_target_lower_fraction": round(sum(r["detector_delta"] < 0 for r in accepted) / len(accepted), 3),
        }
    return accepted, stats


def write_pairs(accepted: list[dict], stats: dict) -> None:
    rng = random.Random(SEED)
    rows = list(accepted)
    rng.shuffle(rows)
    n_val = max(1, int(round(len(rows) * 0.1))) if len(rows) >= 10 else 0
    val, train = rows[:n_val], rows[n_val:]
    for path, items in ((PAIRS, train), (PAIRS_VAL, val)):
        with open(path, "w", encoding="utf-8") as fh:
            for row in items:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = dict(stats)
    stats["train_pairs"] = len(train)
    stats["val_pairs"] = len(val)
    STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


def build_command(args) -> int:
    accepted, stats = build_pairs(min_change=args.min_change)
    write_pairs(accepted, stats)
    if args.show:
        for row in accepted[: args.show]:
            print(f"\n[{row['control_percent']}% chg={row['change_percent']} len={row['length_ratio']} mean={row['meaning']} "
                  f"ent={row['entity_recall']} {row['provider']} origin={row['origin']}]\n"
                  f"  AI INPUT  : {row['ai_input'][:230]}\n  HUMAN TGT : {row['human_output'][:230]}")
    return 0


def mix_command(args) -> int:
    rng = random.Random(SEED)
    reversed_rows = _load_jsonl(PAIRS)
    if not reversed_rows:
        raise SystemExit("No accepted reversed pairs yet; run build first.")
    rows: list[dict] = []
    for _ in range(max(1, args.repeat)):
        rows.extend(reversed_rows)
    style = _load_jsonl(DATA / "style_sft_train.jsonl")
    seen: set[str] = set()
    unique_style = []
    for row in style:
        key = row.get("training_input", "")
        if key in seen:
            continue
        seen.add(key)
        unique_style.append(row)
    replay_stats = {}
    for control, count in ((100, args.replay_100), (70, args.replay_70), (50, args.replay_50), (30, args.replay_30)):
        if count <= 0:
            continue
        pool = [r for r in unique_style if int(r.get("control_percent", 0)) == control]
        rng.shuffle(pool)
        rows.extend(pool[:count])
        replay_stats[str(control)] = len(pool[:count])
    rng.shuffle(rows)
    out_path = Path(args.out_file)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "output": str(out_path),
        "reversed_train_pairs": len(reversed_rows),
        "repeat": args.repeat,
        "reversed_rows": len(reversed_rows) * max(1, args.repeat),
        "replay_rows": sum(replay_stats.values()),
        "replay_by_control": replay_stats,
        "total_rows": len(rows),
        "control_counts": dict(collections.Counter(int(r.get("control_percent", 0)) for r in rows)),
        "note": "Reversed rows: input = external AI rewrite (100% change), target = authentic human original. Replay rows are the existing style SFT mix.",
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reversed rewrite SFT: human -> AI rewrite -> (AI input, human target)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("collect")
    pc.add_argument("--limit", type=int, default=20)
    pc.add_argument("--only", default="", help="Comma-separated human input ids")
    pc.add_argument("--workers", type=int, default=3)
    pc.add_argument("--providers", default="horde", help="Comma list: horde,freeai,ovh,pollinations")
    pc.add_argument("--max-attempts", type=int, default=4)
    pb = sub.add_parser("build")
    pb.add_argument("--min-change", type=float, default=0.65)
    pb.add_argument("--show", type=int, default=5)
    pm = sub.add_parser("mix")
    pm.add_argument("--repeat", type=int, default=6)
    pm.add_argument("--replay-100", type=int, default=260)
    pm.add_argument("--replay-70", type=int, default=180)
    pm.add_argument("--replay-50", type=int, default=80)
    pm.add_argument("--replay-30", type=int, default=20)
    pm.add_argument("--out-file", default="data/training_data/reversed_mix_train.jsonl")
    args = ap.parse_args()
    if args.cmd == "collect":
        return collect(args)
    if args.cmd == "build":
        return build_command(args)
    return mix_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
