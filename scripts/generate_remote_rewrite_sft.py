#!/usr/bin/env python3
"""Generate high-change rewrite SFT pairs from keyless public LLM endpoints.

Pipeline
--------
1. Build an input pool of normal AI-generated training texts (from the
   change-conditioned train split: SciDet-Bench AI, goHumanize AI inputs,
   jialinyyzz AI drafts; plus clean RAID AI training documents). Validation
   files are never used.
2. Send each text to a keyless OpenAI-compatible chat endpoint with an
   instruction to rewrite it completely from top to bottom (target 80-100%
   different words) while preserving meaning, facts, names, numbers and
   approximate length, using plain everyday wording.
3. Clean the response, compute the EXACT UI change percentage
   (`1 - SequenceMatcher(ai_words, rewrite_words).ratio()`), map it to the
   trained control bucket (10/30/50/70/100), and keep only high-change pairs
   that pass completeness, length, protected-entity, proper-name and
   AI-typical-vocabulary checks.
4. Score source/rewrite with the local RAID detector for diagnostics and write
   `training_input`/`training_output` rows ready for the T5 LoRA trainer.

Providers (all anonymous, no API key; checked 2027-01-02):
  * free.ai            https://api.free.ai/v1/chat/completions  model qwen7b
  * OVHcloud AI        https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions
                       Meta-Llama-3_3-70B-Instruct, Mistral-Small-3.2-24B-Instruct-2506,
                       Qwen3.8-27B (2 req/min per IP per model)
  * AI Horde           https://oai.aihorde.net/v1/chat/completions  Qwen/Qwen4-35B-A3B
                       (Authorization: Bearer 0000000000, queue-based)
  * Pollinations       https://text.pollinations.ai/openai  model openai-fast
                       (anonymous: 1 reply per 45 seconds per network)

Targets are LLM-generated rewrites, NOT human-written text. Every row is
tagged `llm_target: true` and keeps provider/model metadata.

Examples
--------
    # pilot: 20 prompts using free.ai (2 workers)
    .venv/bin/python scripts/generate_remote_rewrite_sft.py collect --limit 20 --workers 2 --providers freeai

    # scale: 400 more prompts using free.ai + OVH fallbacks
    .venv/bin/python scripts/generate_remote_rewrite_sft.py collect --limit 400 --workers 3 --providers freeai,ovh

    # rebuild filtered pairs + stats from all raw responses
    .venv/bin/python scripts/generate_remote_rewrite_sft.py build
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
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.ai_vocab import find_ai_words, style_prompt_prefix  # noqa: E402
from app.core.meaning import score_meaning  # noqa: E402

DATA = ROOT / "data/training_data"
INPUTS = DATA / "remote_rewrite_inputs.jsonl"
RAW = DATA / "remote_rewrite_raw.jsonl"
PAIRS = DATA / "remote_rewrite_pairs.jsonl"
PAIRS_VAL = DATA / "remote_rewrite_pairs_val.jsonl"
STATS = DATA / "remote_rewrite_stats.json"
SEED = 42

SYSTEM = (
    "You are a careful human editor. You rewrite text completely in plain, natural, everyday English "
    "while preserving every fact. Reply with only the rewritten text — no notes, no preamble, no quotes."
)
RULES = (
    "Rewrite the text 100% from top to bottom.\n\nRules:\n"
    "- Every sentence must get a new structure and nearly every avoidable word must be replaced. Aim for 80-100% different words. "
    "Do not reuse the original sentence openings, and do not copy phrases of three or more words from the original except names, "
    "numbers and technical terms.\n"
    "- Keep the exact same meaning, facts, names, numbers and level of detail. Do not add new ideas, examples, opinions, extra "
    "clauses or extra sentences, and do not drop any detail.\n"
    "- Keep the same length: the rewrite must be within about 15% of the original word count.\n"
    "- Use plain, natural, everyday words and varied sentence lengths. Avoid stiff or AI-sounding vocabulary (delve, leverage, "
    "tapestry, pivotal, robust, seamless, foster, showcase, underscore, comprehensive, holistic, realm, landscape, utilize, "
    "facilitate, streamline, furthermore, moreover, crucial, transform, efficiency, navigate).\n"
    "- Output only the rewritten text.\n\nTEXT:\n"
)

META_PREFIXES = (
    "here is", "here's", "sure,", "sure ", "certainly", "of course", "rewritten text", "rewrite:",
    "below is", "as requested", "i hope", "let me", "okay,", "ok,",
)
NAME_STOP = {
    "The", "This", "These", "Those", "There", "Their", "They", "Then", "Than", "That", "Because", "However",
    "Moreover", "Furthermore", "Therefore", "Although", "Though", "While", "When", "Where", "Which", "What",
    "With", "Within", "Without", "After", "Before", "During", "Since", "Until", "Under", "Over", "Between",
    "Among", "Across", "Through", "Against", "Around", "About", "Also", "Finally", "First", "Second", "Third",
    "Some", "Many", "Most", "More", "Much", "Such", "Both", "Each", "Every", "Either", "Neither", "Other",
    "Another", "Several", "All", "Any", "One", "Two", "Three", "Four", "Five", "New", "Old", "Using", "Based",
    "In", "On", "At", "By", "For", "From", "To", "Of", "And", "But", "Or", "As", "If", "It", "Its", "We", "Our",
    "You", "Your", "He", "His", "She", "Her", "I", "My", "A", "An", "Is", "Are", "Was", "Were", "Be", "Been",
}


class Endpoint:
    def __init__(self, name: str, url: str, model: str, *, headers: dict | None = None,
                 min_interval: float = 0.0, timeout: float = 90.0, max_tokens: int = 700,
                 temperature: float = 0.75, kind: str = "openai"):
        self.name = name
        self.url = url
        self.model = model
        self.headers = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (humanforge-sft-generator)"}
        if headers:
            self.headers.update(headers)
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.kind = kind
        self._lock = threading.Lock()
        self._next_at = 0.0
        self._cooldown_until = 0.0
        self.ok = 0
        self.failed = 0
        self.rate_limited = 0

    def wait_seconds(self) -> float:
        with self._lock:
            return max(self._next_at, self._cooldown_until) - time.time()

    def reserve(self) -> bool:
        with self._lock:
            now = time.time()
            if now < max(self._next_at, self._cooldown_until):
                return False
            self._next_at = now + self.min_interval
            return True

    def cooldown(self, seconds: float) -> None:
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.time() + seconds)
            self._next_at = max(self._next_at, self._cooldown_until)

    def call(self, text: str) -> tuple[str | None, str]:
        words = len(text.split())
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": RULES + text}],
            "temperature": self.temperature,
            "max_tokens": min(self.max_tokens, max(220, int(words * 2.4) + 100)),
        }
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=self.headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", "replace")
            data = json.loads(body)
            message = data["choices"][0]["message"]
            content = (message.get("content") or "").strip()
            if not content:
                raise ValueError("empty content" + (" (reasoning-only response)" if message.get("reasoning") else ""))
            return content, ""
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait = 20.0
            try:
                if retry_after:
                    wait = max(wait, float(retry_after))
            except ValueError:
                pass
            message = body[:280].replace("\n", " ")
            if exc.code == 429:
                self.rate_limited += 1
                self.cooldown(max(wait, 35.0))
                return None, f"HTTP 429 rate limited: {message}"
            if exc.code in (401, 402, 403):
                self.cooldown(300.0)
                return None, f"HTTP {exc.code}: {message}"
            if exc.code >= 500:
                self.cooldown(15.0)
                return None, f"HTTP {exc.code}: {message}"
            return None, f"HTTP {exc.code}: {message}"
        except Exception as exc:  # noqa: BLE001
            self.cooldown(10.0)
            return None, f"{type(exc).__name__}: {str(exc)[:180]}"

    def __repr__(self) -> str:
        return f"{self.name} (ok={self.ok} fail={self.failed} 429={self.rate_limited})"


def build_endpoints(spec: str) -> list[Endpoint]:
    wanted = [s.strip().lower() for s in spec.split(",") if s.strip()]
    endpoints: list[Endpoint] = []
    if "freeai" in wanted:
        endpoints.append(Endpoint(
            "free.ai/qwen7b", "https://api.free.ai/v1/chat/completions", "qwen7b",
            min_interval=0.9, timeout=70,
        ))
    if "ovh" in wanted:
        for model, gap in (
            ("Meta-Llama-3_3-70B-Instruct", 31.0),
            ("Mistral-Small-3.2-24B-Instruct-2506", 31.0),
            ("Qwen3.8-27B", 31.0),
        ):
            endpoints.append(Endpoint(
                f"ovh/{model}", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions", model,
                min_interval=gap, timeout=90, max_tokens=900, temperature=0.7,
            ))
    if "horde" in wanted:
        endpoints.append(Endpoint(
            "aihorde/Qwen4-35B", "https://oai.aihorde.net/v1/chat/completions", "Qwen/Qwen4-35B-A3B",
            headers={"Authorization": "Bearer 0000000000"}, min_interval=2.5, timeout=180, max_tokens=900, temperature=0.8,
        ))
    if "pollinations" in wanted:
        endpoints.append(Endpoint(
            "pollinations/openai-fast", "https://text.pollinations.ai/openai", "openai-fast",
            min_interval=46.0, timeout=90, max_tokens=900, temperature=0.75,
        ))
    if not endpoints:
        raise SystemExit(f"No known providers in --providers {spec!r}")
    return endpoints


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


def _clean_input_text(text: str, min_words: int = 20, max_words: int = 150) -> bool:
    text = text.strip()
    if not text or "\n" in text or "\t" in text:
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
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        return False
    # Skip math/code-heavy inputs.
    if sum(1 for c in text if c in "=^_$<>") > 2:
        return False
    return True


def build_input_pool(limit: int = 0) -> list[dict]:
    """Deterministically build the candidate AI-input pool (saved once)."""
    if INPUTS.is_file():
        rows = _load_jsonl(INPUTS)
        return rows[:limit] if limit else rows

    rng = random.Random(SEED)
    candidates: list[dict] = []
    seen: set[str] = set()

    def add(text: str, origin: str, source: str, category: str = "") -> None:
        text = " ".join(str(text).split())
        key = re.sub(r"\W+", " ", text.lower()).strip()[:160]
        if not key or key in seen:
            return
        if not _clean_input_text(text):
            return
        seen.add(key)
        candidates.append({
            "id": hashlib.sha1((origin + "|" + text).encode("utf-8")).hexdigest()[:12],
            "text": text,
            "origin": origin,
            "source": source,
            "category": category,
            "words": len(text.split()),
        })

    cc = _load_jsonl(DATA / "change_conditioned_sft_train.jsonl")
    by_origin: dict[str, list[dict]] = collections.defaultdict(list)
    used_texts: set[str] = set()
    for row in cc:
        origin = row.get("source", "").split("/")[0]
        if origin not in ("scidet", "gohumanize", "jialinyyzz"):
            continue
        text = row.get("ai_input", "")
        if text in used_texts:
            continue
        used_texts.add(text)
        by_origin[origin].append(row)
    for origin in by_origin:
        rng.shuffle(by_origin[origin])
    # 34% SciDet AI, 33% goHumanize AI inputs, 23% jialinyyzz AI drafts, 10% RAID AI docs.
    quotas = {"scidet": 320, "gohumanize": 300, "jialinyyzz": 220}
    for origin, quota in quotas.items():
        kept = 0
        for row in by_origin[origin]:
            if kept >= quota:
                break
            before = len(candidates)
            add(row["ai_input"], origin, row.get("source", ""), str(row.get("category", "")))
            if len(candidates) > before:
                kept += 1
    # Clean RAID AI training documents (never RAID eval rows).
    det_train = _load_jsonl(DATA / "detector_sft_train.jsonl")
    raid = [r for r in det_train if r.get("source", "").startswith("raid/") and int(r.get("label", 0)) == 1]
    rng.shuffle(raid)
    kept = 0
    for row in raid:
        if kept >= 150:
            break
        before = len(candidates)
        add(row.get("text", ""), "raid", row.get("source", ""), "raid_ai")
        if len(candidates) > before:
            kept += 1
    # Interleave origins so small pilot runs are diverse.
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    for row in candidates:
        buckets[row["origin"]].append(row)
    order = ["scidet", "gohumanize", "jialinyyzz", "raid"]
    pooled: list[dict] = []
    index = 0
    while any(buckets[o] for o in order):
        for origin in order:
            if buckets[origin]:
                pooled.append(buckets[origin].pop(0))
        index += 1
        if index > 5000:
            break
    INPUTS.parent.mkdir(parents=True, exist_ok=True)
    with open(INPUTS, "w", encoding="utf-8") as fh:
        for row in pooled:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Built input pool: {len(pooled)} clean AI inputs -> {INPUTS}", flush=True)
    print("  origins:", dict(collections.Counter(r["origin"] for r in pooled)), flush=True)
    return pooled


def collect(args) -> int:
    pool = build_input_pool()
    done_ids = {r["id"] for r in _load_jsonl(RAW) if r.get("ok")}
    pending = [row for row in pool if row["id"] not in done_ids]
    if args.only:
        pending = [row for row in pending if row["id"] in set(args.only.split(","))]
    if not pending:
        print("Nothing pending; all input rows already have responses.", flush=True)
    pending = pending[: args.limit] if args.limit else pending
    endpoints = build_endpoints(args.providers)
    print(f"Collecting {len(pending)} rewrites via {[e.name for e in endpoints]} with {args.workers} worker(s)", flush=True)
    print(f"Already done: {len(done_ids)} | providers: {args.providers}", flush=True)

    lock = threading.Lock()
    stop = threading.Event()
    counter = {"ok": 0, "failed": 0, "done": 0}
    started = time.time()

    def pick_endpoint() -> Endpoint | None:
        # Prefer the first endpoint that is ready; otherwise wait for the soonest.
        while not stop.is_set():
            for ep in endpoints:
                if ep.reserve():
                    return ep
            waits = [ep.wait_seconds() for ep in endpoints]
            soonest = min(w for w in waits if w > 0) if any(w > 0 for w in waits) else 0.5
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
                            "id": row["id"], "text": row["text"], "origin": row["origin"],
                            "source": row["source"], "provider": ep.name, "model": ep.model,
                            "rewrite_raw": content, "elapsed_attempts": attempts,
                            "ok": True, "error": "", "created_at": int(time.time()),
                        })
                        if counter["done"] % 5 == 0 or counter["done"] == len(pending) + counter["done"]:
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
                elif "reasoning-only" in error or "HTTP 4" in error:
                    # Try another provider immediately; this endpoint stays ready.
                    continue
            else:
                with lock:
                    counter["failed"] += 1
                    counter["done"] += 1
                    _append_jsonl(RAW, {
                        "id": row["id"], "text": row["text"], "origin": row["origin"],
                        "source": row["source"], "provider": "", "model": "",
                        "rewrite_raw": "", "elapsed_attempts": attempts, "ok": False,
                        "error": " | ".join(errors)[:500], "created_at": int(time.time()),
                    })
                    print(f"  x {row['id']} failed after {attempts} attempts: {errors[-1][:160]}", flush=True)
        # end worker

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, args.workers))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stop.set()
    elapsed = time.time() - started
    print(f"Collection finished in {elapsed:.1f}s: {counter['ok']} ok, {counter['failed']} failed", flush=True)
    for ep in endpoints:
        print("  ", repr(ep), flush=True)
    return 0


# ---------------------------------------------------------------------- filters / build
def _clean_rewrite(raw: str) -> str:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    if len(text) >= 2 and text[0] in "\"“'" and text[-1] in "\"”'":
        inner = text[1:-1].strip()
        if inner:
            text = inner
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text


def _missing_proper_names(source: str, output: str) -> list[str]:
    out_lower = output.lower()
    missing: list[str] = []
    # Split into sentences so sentence-initial capitalised words are ignored.
    for sentence in re.split(r"(?<=[.!?])\s+", source):
        words = sentence.split()
        for idx, raw in enumerate(words):
            if idx == 0:
                continue
            token = raw.strip("\"'()[],.;:!?")
            if not token or token in NAME_STOP:
                continue
            if re.fullmatch(r"[A-Z][A-Za-z0-9-]{2,}", token) and token.lower() not in out_lower:
                if token not in missing:
                    missing.append(token)
    return missing


def evaluate_pair(source: str, raw_rewrite: str) -> dict:
    """Return metrics + rejection reason ('' when accepted by structural checks)."""
    rewrite = _clean_rewrite(raw_rewrite)
    src_words = source.split()
    out_words = rewrite.split()
    result: dict = {"rewrite": rewrite, "reason": ""}
    if not rewrite:
        result["reason"] = "empty"
        return result
    lower = rewrite.lower()
    if any(lower.startswith(p) for p in META_PREFIXES):
        result["reason"] = "meta_preamble"
        return result
    if "```" in rewrite or rewrite.startswith(("#", "- ", "* ", "1. ", "2. ")) or "\n\n" in rewrite:
        result["reason"] = "markdown_or_multiline"
        return result
    if not (rewrite[0].isupper() or rewrite[0].isdigit() or rewrite[0] in "\"'“"):
        result["reason"] = "bad_start"
        return result
    if rewrite[-1] not in ".!?\"”'":
        result["reason"] = "incomplete_ending"
        return result
    if len(out_words) < 8:
        result["reason"] = "too_short"
        return result
    ratio = len(out_words) / max(1, len(src_words))
    result["length_ratio"] = round(ratio, 4)
    if not (0.55 <= ratio <= 1.60):
        result["reason"] = "length_ratio"
        return result
    changed = 1.0 - SequenceMatcher(None, src_words, out_words, autojunk=False).ratio()
    result["changed_fraction"] = round(changed, 4)
    result["change_percent"] = round(changed * 100, 1)
    if changed < 0.45:
        result["reason"] = "change_too_low"
        return result
    meaning = score_meaning(source, rewrite)
    result["meaning"] = meaning.score
    result["entity_recall"] = meaning.entity_recall
    result["missing_entities"] = meaning.missing_entities
    if meaning.missing_entities or meaning.entity_recall < 0.999:
        result["reason"] = "missing_protected_entity"
        return result
    missing_names = _missing_proper_names(source, rewrite)
    result["missing_names"] = missing_names
    if missing_names:
        result["reason"] = "missing_proper_name"
        return result
    ai_before = find_ai_words(source)
    ai_after = find_ai_words(rewrite)
    result["ai_words_before"] = len(ai_before)
    result["ai_words_after"] = len(ai_after)
    if len(ai_after) > len(ai_before):
        result["reason"] = "more_ai_words"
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


def score_with_detector(rows: list[dict]) -> tuple[list[float], list[float]] | None:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        d = ROOT / "data/finetuned/detector-e5-raid"
        if not (d / "model.safetensors").is_file():
            return None
        tok = AutoTokenizer.from_pretrained(str(d))
        model = AutoModelForSequenceClassification.from_pretrained(str(d)).eval()
    except Exception:  # noqa: BLE001
        return None
    cal = json.loads((d / "calibration.json").read_text(encoding="utf-8"))

    def score(texts: list[str]) -> list[float]:
        import math

        raw: list[float] = []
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

    return score([r["ai_input"] for r in rows]), score([r["rewrite_output"] for r in rows])


def build_pairs() -> tuple[list[dict], dict]:
    raw = _load_jsonl(RAW)
    ok_rows = [r for r in raw if r.get("ok") and str(r.get("rewrite_raw", "")).strip()]
    accepted: list[dict] = []
    rejects: collections.Counter = collections.Counter()
    seen_source: set[str] = set()
    for row in ok_rows:
        text = row["text"]
        if text in seen_source:
            rejects["duplicate_source"] += 1
            continue
        seen_source.add(text)
        ev = evaluate_pair(text, row["rewrite_raw"])
        if ev["reason"]:
            rejects[ev["reason"]] += 1
            continue
        rewrite = ev["rewrite"]
        accepted.append({
            "id": row["id"],
            "ai_input": text,
            "rewrite_output": rewrite,
            "changed_fraction": ev["changed_fraction"],
            "change_percent": ev["change_percent"],
            "control_percent": ev["control_percent"],
            "length_ratio": ev["length_ratio"],
            "meaning": round(float(ev["meaning"]), 4),
            "entity_recall": round(float(ev["entity_recall"]), 4),
            "ai_words_before": ev["ai_words_before"],
            "ai_words_after": ev["ai_words_after"],
            "origin": row.get("origin", ""),
            "source_detail": row.get("source", ""),
            "provider": row.get("provider", ""),
            "model": row.get("model", ""),
            "source": f"remote/{row.get('provider', 'unknown')}",
            "llm_target": True,
            "style_tags": [
                "whole_sentence_rewrite",
                "plain_word_choice",
                "llm_rewrite_target",
                "remote_api_generated",
            ],
            "training_input": style_prompt_prefix(ev["control_percent"]) + text,
            "training_output": rewrite,
            "created_at": row.get("created_at"),
        })
    # Optional detector diagnostics.
    det = score_with_detector(accepted) if accepted else None
    if det is not None:
        before, after = det
        for row, b, a in zip(accepted, before, after, strict=False):
            row["detector_before"] = round(b, 4)
            row["detector_after"] = round(a, 4)
            row["detector_delta"] = round(a - b, 4)

    stats = {
        "raw_responses_ok": len(ok_rows),
        "raw_responses_total": len(raw),
        "accepted_pairs": len(accepted),
        "rejected": dict(rejects),
        "control_percent_counts": dict(collections.Counter(r["control_percent"] for r in accepted)),
        "origin_counts": dict(collections.Counter(r["origin"] for r in accepted)),
        "provider_counts": dict(collections.Counter(r["provider"] for r in accepted)),
        "changed_fraction": {
            "median": round(sorted(r["changed_fraction"] for r in accepted)[len(accepted) // 2], 3) if accepted else None,
            "mean": round(sum(r["changed_fraction"] for r in accepted) / len(accepted), 3) if accepted else None,
            "min": round(min((r["changed_fraction"] for r in accepted), default=0.0), 3),
            "max": round(max((r["changed_fraction"] for r in accepted), default=0.0), 3),
        },
        "length_ratio_mean": round(sum(r["length_ratio"] for r in accepted) / len(accepted), 3) if accepted else None,
        "ai_words_total_before": sum(r["ai_words_before"] for r in accepted),
        "ai_words_total_after": sum(r["ai_words_after"] for r in accepted),
        "target_kind": "LLM-generated rewrites from keyless public endpoints; NOT human-written text",
        "change_formula": "1 - SequenceMatcher(None, ai_input.split(), rewrite_output.split()).ratio()",
        "filters": {
            "min_change": 0.45, "length_ratio": "0.55..1.60", "complete_sentence": True,
            "protected_entities_preserved": True, "proper_names_preserved": True,
            "ai_typical_words_not_increased": True, "meta_preamble_rejected": True,
        },
    }
    if accepted and "detector_delta" in accepted[0]:
        stats["detector"] = {
            "mean_before": round(sum(r["detector_before"] for r in accepted) / len(accepted), 4),
            "mean_after": round(sum(r["detector_after"] for r in accepted) / len(accepted), 4),
            "mean_delta": round(sum(r["detector_delta"] for r in accepted) / len(accepted), 4),
            "improved_fraction": round(sum(r["detector_delta"] < 0 for r in accepted) / len(accepted), 3),
        }
    return accepted, stats


def write_pairs(accepted: list[dict], stats: dict) -> None:
    rng = random.Random(SEED)
    rows = list(accepted)
    rng.shuffle(rows)
    n_val = max(1, int(round(len(rows) * 0.1))) if len(rows) >= 10 else 0
    val = rows[:n_val]
    train = rows[n_val:]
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
    accepted, stats = build_pairs()
    write_pairs(accepted, stats)
    if args.show:
        for row in accepted[: args.show]:
            print(f"\n[{row['control_percent']}% chg={row['change_percent']} len={row['length_ratio']} mean={row['meaning']} "
                  f"ent={row['entity_recall']} ai={row['ai_words_before']}->{row['ai_words_after']} {row['provider']}]\n"
                  f"  IN : {row['ai_input'][:230]}\n  OUT: {row['rewrite_output'][:300]}")
    return 0


def mix_command(args) -> int:
    rng = random.Random(SEED)
    remote = _load_jsonl(PAIRS)
    if not remote:
        raise SystemExit("No accepted remote pairs yet; run build first.")
    rows: list[dict] = []
    for _ in range(max(1, args.repeat_remote)):
        rows.extend(remote)
    style_path = DATA / "style_sft_train.jsonl"
    style = _load_jsonl(style_path)
    # Deduplicate replay rows by training_input, then sample fixed counts per bucket.
    seen: set[str] = set()
    unique_style: list[dict] = []
    for row in style:
        key = row.get("training_input", "")
        if key in seen:
            continue
        seen.add(key)
        unique_style.append(row)
    replay_counts = {100: args.replay_100, 70: args.replay_70, 50: args.replay_50, 30: args.replay_30}
    replay_stats = {}
    for control, count in replay_counts.items():
        if count <= 0:
            continue
        pool = [r for r in unique_style if int(r.get("control_percent", 0)) == control]
        rng.shuffle(pool)
        chosen = pool[:count]
        rows.extend(chosen)
        replay_stats[str(control)] = len(chosen)
    rng.shuffle(rows)
    out_path = Path(args.out_file)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "output": str(out_path),
        "remote_train_pairs": len(remote),
        "repeat_remote": args.repeat_remote,
        "remote_rows": len(remote) * max(1, args.repeat_remote),
        "replay_rows": sum(replay_stats.values()),
        "replay_by_control": replay_stats,
        "total_rows": len(rows),
        "control_counts": dict(collections.Counter(int(r.get("control_percent", 0)) for r in rows)),
        "source_counts": dict(collections.Counter(str(r.get("source", "")).split("/")[0] for r in rows)),
        "note": "Remote rows are LLM rewrites from keyless public endpoints (llm_target=true), not human text; replay rows are the existing style SFT mix.",
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate SFT pairs from keyless public rewrite APIs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--limit", type=int, default=20)
    pc.add_argument("--only", default="", help="Comma-separated prompt ids")
    pc.add_argument("--workers", type=int, default=2)
    pc.add_argument("--providers", default="freeai", help="Comma list: freeai,ovh,horde,pollinations")
    pc.add_argument("--max-attempts", type=int, default=3)

    pb = sub.add_parser("build")
    pb.add_argument("--show", type=int, default=8)

    pm = sub.add_parser("mix")
    pm.add_argument("--repeat-remote", type=int, default=5)
    pm.add_argument("--replay-100", type=int, default=320)
    pm.add_argument("--replay-70", type=int, default=220)
    pm.add_argument("--replay-50", type=int, default=120)
    pm.add_argument("--replay-30", type=int, default=40)
    pm.add_argument("--out-file", default="data/training_data/remote_rewrite_mix_train.jsonl")

    args = ap.parse_args()
    if args.cmd == "collect":
        return collect(args)
    if args.cmd == "build":
        return build_command(args)
    return mix_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
