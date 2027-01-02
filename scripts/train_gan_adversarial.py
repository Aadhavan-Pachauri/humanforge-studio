#!/usr/bin/env python3
"""Alternating adversarial training: generator (humanizer) vs discriminator (detector).

Both models are trained individually first:
  generator     data/finetuned/style-humanizer-t5-base (style SFT: whole
                sentences + human word choices; falls back to
                data/finetuned/change-humanizer-t5-base)
  discriminator data/finetuned/detector-e5-raid (RAID + curated LoRA SFT)

Then each GAN round:
  1. Generator drafts rewrites for a prompt batch mixing RAID AI documents
     (from the detector training split — never the held-out evaluation rows)
     and change-conditioned validation prompts (controls 100% / 70%).
  2. Discriminator scores prompts and drafts; meaning, length and change floors
     filter candidates. Drafts are rewarded only when they actually lower the
     discriminator score versus their prompt.
  3. The rewarded drafts become SFT targets for the generator (adversarial
     self-training; this is how RAID AI prompts enter generator training even
     though RAID has no aligned human originals).
  4. Every draft and prompt becomes an AI example (label 1); human originals
     and RAID training human documents become human examples (label 0) for the
     discriminator, so the discriminator learns to catch the new generator.
  5. Short fine-tunes of both models run via the existing SFT scripts; updated
     checkpoints feed the next round.

Outputs (per round): gen_round{r}.jsonl, det_round{r}.jsonl, training logs,
checkpoints under data/finetuned/gan-humanizer-t5-base and
data/finetuned/gan-detector-e5, and report.json in --out-dir.

Usage:
    .venv/bin/python scripts/train_gan_adversarial.py --rounds 2 --prompts 16 --gen-steps 60 --det-steps 20
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.ai_vocab import style_prompt_prefix  # noqa: E402
from app.core.meaning import score_meaning  # noqa: E402

DATA = ROOT / "data/training_data"
STRENGTH_CHANGE_FLOOR = {100: 0.45, 70: 0.30, 50: 0.22, 30: 0.15, 10: 0.15}


def word_change(source: str, output: str) -> float:
    return 1.0 - SequenceMatcher(None, source.split(), output.split(), autojunk=False).ratio()


def cc_prompt_prefix(control: int) -> str:
    phrase = "rewrite whole sentences" if control >= 100 else "restructure as needed"
    return f"Rewrite this text changing about {control}% of its words ({phrase}):\n"


def resolve_detector_dir(explicit: str) -> Path:
    if explicit:
        p = Path(explicit)
        return p if p.is_absolute() else ROOT / p
    trained = ROOT / "data/finetuned/detector-e5-raid"
    if (trained / "model.safetensors").is_file():
        return trained
    snaps = sorted((ROOT / "data/models").glob("models--MayZhou--e5-small-lora-ai-generated-detector/snapshots/*"))
    return snaps[-1]


def resolve_generator_dir(explicit: str) -> tuple[Path, bool]:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        return p, "style" in p.name
    style = ROOT / "data/finetuned/style-humanizer-t5-base"
    if (style / "model.safetensors").is_file():
        return style, True
    return ROOT / "data/finetuned/change-humanizer-t5-base", False


class DetectorScorer:
    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval()

    def score(self, texts: list[str], batch_size: int = 8) -> list[float]:
        out: list[float] = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=384, return_tensors="pt")
                logits = self.model(**enc).logits.float()
                out.extend(self.torch.softmax(logits, dim=-1)[:, 1].tolist())
        return out


def load_generator(model_dir: Path):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).eval()
    # CPU keeps the generator independent from MPS memory pressure during the loop.
    device = torch.device("cpu")
    model.to(device)
    return tokenizer, model


def generate(tokenizer, model, prompts: list[str], controls: list[int], style_prefix: bool,
             temperature: float = 0.9) -> list[str]:
    import torch

    outputs = []
    prefix_fn = style_prompt_prefix if style_prefix else cc_prompt_prefix
    for prompt, control in zip(prompts, controls, strict=False):
        words = len(prompt.split())
        max_new = min(320, max(64, int(words * (1.8 + control / 100 * 1.4)) + 32))
        enc = tokenizer(prefix_fn(control) + prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            ids = model.generate(
                **enc, do_sample=True, temperature=temperature, top_p=0.95,
                max_new_tokens=max_new, no_repeat_ngram_size=3,
            )
        outputs.append(tokenizer.decode(ids[0], skip_special_tokens=True).strip())
    return outputs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=16, help="prompts per round (half RAID, half paraphrase pairs)")
    ap.add_argument("--gen-steps", type=int, default=60, help="generator SFT optimizer steps per round")
    ap.add_argument("--det-steps", type=int, default=20, help="discriminator SFT optimizer steps per round")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gen-dir", default="", help="Starting generator checkpoint (default: style SFT, else change-conditioned)")
    ap.add_argument("--det-dir", default="", help="Starting detector checkpoint (default: detector-e5-raid)")
    ap.add_argument("--style-prefix", action="store_true", help="Force the style-conditioned prompt prefix")
    ap.add_argument("--out-dir", default="data/finetuned/gan-adversarial")
    ap.add_argument("--gen-steps-skip-train", action="store_true", help="Only generate/score (no SFT)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_forward = ROOT / "data/finetuned/gan-humanizer-t5-base"
    det_forward = ROOT / "data/finetuned/gan-detector-e5"

    if not args.gen_steps_skip_train:
        # Never let a stale checkpoint from an earlier run masquerade as a new round.
        for stale in (gen_forward, det_forward):
            if stale.exists():
                shutil.rmtree(stale)

    gen_dir, gen_is_style = resolve_generator_dir(args.gen_dir)
    style_prefix = bool(args.style_prefix or gen_is_style)
    det_dir = resolve_detector_dir(args.det_dir)

    # Prompt pool A: RAID AI documents from the discriminator's *training* split.
    det_train = load_jsonl(DATA / "detector_sft_train.jsonl")
    raid_ai = [
        r["text"] for r in det_train
        if r["source"].startswith("raid/") and int(r["label"]) == 1
        and 30 <= len(r["text"].split()) <= 200
    ]
    raid_human = [
        r["text"] for r in det_train
        if r["source"].startswith("raid/") and int(r["label"]) == 0
        and 30 <= len(r["text"].split()) <= 200
    ]
    # Prompt pool B: AI input + authentic human original pairs (paraphrase sources).
    pairs = [
        r for r in load_jsonl(DATA / "change_conditioned_sft_val.jsonl")
        if 30 <= len(r["ai_input"].split()) <= 200
    ]
    rng.shuffle(raid_ai)
    rng.shuffle(raid_human)
    rng.shuffle(pairs)
    n_raid = max(2, args.prompts // 2)
    n_pairs = max(4, args.prompts) - n_raid
    pair_batch = pairs[:n_pairs]
    raid_batch = raid_ai[:n_raid]
    if len(raid_batch) < n_raid:
        extra = pairs[n_pairs: n_pairs + (n_raid - len(raid_batch))]
        pair_batch = pair_batch + extra
    if len(pair_batch) < n_pairs:
        raise SystemExit("Not enough validation prompts for the requested --prompts size.")

    prompts = [r["ai_input"] for r in pair_batch] + list(raid_batch)
    humans = [r["human_output"] for r in pair_batch] + [""] * len(raid_batch)
    prompt_sources = [f"paraphrase/{r.get('source', 'unknown')}" for r in pair_batch] + ["raid/ai"] * len(raid_batch)
    controls = [100 if (i % 2 == 0) else 70 for i in range(len(prompts))]
    raid_human_pool = raid_human[:max(8, args.prompts)]

    print(f"prompt batch: {len(pair_batch)} paraphrase pairs + {len(raid_batch)} RAID AI docs; style_prefix={style_prefix}", flush=True)
    print(f"generator: {gen_dir} | discriminator: {det_dir}", flush=True)

    report: dict = {
        "generator_start": str(gen_dir), "detector_start": str(det_dir), "style_prefix": style_prefix,
        "prompt_batch": {"paraphrase_pairs": len(pair_batch), "raid_ai": len(raid_batch)},
        "selection_rule": {
            "meaning_floor": 0.55, "min_change_by_control": STRENGTH_CHANGE_FLOOR,
            "reward": "draft_detector < source_detector",
        },
        "rounds": [],
    }
    started = time.time()
    current_gen_dir, current_det_dir = gen_dir, det_dir

    for round_no in range(1, args.rounds + 1):
        print(f"\n=== GAN round {round_no}/{args.rounds} ===", flush=True)
        print(f"generator: {current_gen_dir} | discriminator: {current_det_dir}", flush=True)

        tokenizer, model = load_generator(current_gen_dir)
        t0 = time.time()
        drafts = generate(tokenizer, model, prompts, controls, style_prefix)
        del model
        print(f"generated {len(drafts)} drafts in {time.time() - t0:.0f}s", flush=True)

        scorer = DetectorScorer(current_det_dir)
        src_scores = scorer.score(prompts)
        draft_scores = scorer.score(drafts)

        candidates = []
        for i, (prompt, human, draft, ctrl) in enumerate(zip(prompts, humans, drafts, controls, strict=False)):
            words = len(draft.split())
            if words < max(12, int(len(prompt.split()) * 0.35)):
                continue
            meaning = float(score_meaning(prompt, draft).score)
            changed = word_change(prompt, draft)
            candidates.append({
                "index": i, "prompt": prompt, "human": human, "draft": draft, "control": ctrl,
                "prompt_source": prompt_sources[i],
                "source_detector": round(src_scores[i], 4), "draft_detector": round(draft_scores[i], 4),
                "delta": round(draft_scores[i] - src_scores[i], 4),
                "meaning": round(meaning, 3), "changed": round(changed, 3), "words": words,
            })

        valid = [
            c for c in candidates
            if c["meaning"] >= 0.55
            and c["changed"] >= STRENGTH_CHANGE_FLOOR.get(c["control"], 0.15)
        ]
        rewarded = [c for c in valid if c["delta"] < -0.005]
        rewarded.sort(key=lambda c: c["draft_detector"])
        selected = rewarded[: max(2, min(8, len(prompts) // 2))]
        n_better = len(rewarded)
        print(f"candidates {len(candidates)} valid {len(valid)} rewarded(detector improved) {n_better}", flush=True)
        for c in sorted(candidates, key=lambda c: c["draft_detector"])[:4]:
            print(
                f"  det {c['source_detector']}->{c['draft_detector']} (delta {c['delta']:+.3f}) "
                f"meaning {c['meaning']} changed {c['changed']} ctrl {c['control']}% [{c['prompt_source']}]",
                flush=True,
            )

        gen_file = out_dir / f"gen_round{round_no}.jsonl"
        det_file = out_dir / f"det_round{round_no}.jsonl"
        prefix_fn = style_prompt_prefix if style_prefix else cc_prompt_prefix
        selected_rows = [
            {
                "training_input": prefix_fn(c["control"]) + c["prompt"],
                "training_output": c["draft"],
                "input": c["prompt"], "output": c["draft"],
                "source": f"gan/gen_round{round_no}/{c['prompt_source'].split('/')[0]}",
                "control_percent": c["control"], "detector_before": c["source_detector"],
                "detector_after": c["draft_detector"], "meaning": c["meaning"], "changed": c["changed"],
            }
            for c in selected
        ]
        write_jsonl(gen_file, selected_rows)
        # One epoch must contain enough examples for args.gen_steps optimizer
        # steps (batch 1), so repeat the rewarded rows deterministically.
        if selected_rows and not args.gen_steps_skip_train:
            repeat = max(1, (args.gen_steps + len(selected_rows) - 1) // len(selected_rows))
            gen_train_rows = (selected_rows * repeat)[: args.gen_steps]
            rng.shuffle(gen_train_rows)
            write_jsonl(out_dir / f"gen_round{round_no}_train.jsonl", gen_train_rows)

        det_rows: list[dict] = []
        for c in candidates:
            det_rows.append({"text": c["draft"], "label": 1, "source": f"gan/draft_r{round_no}"})
        for prompt in prompts:
            det_rows.append({"text": prompt, "label": 1, "source": f"gan/prompt_r{round_no}"})
        for human in humans:
            if human:
                det_rows.append({"text": human, "label": 0, "source": f"gan/human_r{round_no}"})
        for human in raid_human_pool:
            det_rows.append({"text": human, "label": 0, "source": f"gan/raid_human_r{round_no}"})
        write_jsonl(det_file, det_rows)
        det_train_rows = list(det_rows)
        if det_train_rows and not args.gen_steps_skip_train:
            min_rows = args.det_steps * 4  # batch size 4 in finetune_detector_raid.py
            while len(det_train_rows) < min_rows:
                det_train_rows.extend(det_rows)
            det_train_rows = det_train_rows[:max(min_rows, len(det_train_rows))]
            rng.shuffle(det_train_rows)
            write_jsonl(out_dir / f"det_round{round_no}_train.jsonl", det_train_rows)

        round_report = {
            "round": round_no, "generator": str(current_gen_dir), "discriminator": str(current_det_dir),
            "prompts": len(prompts), "candidates": len(candidates), "valid": len(valid),
            "rewarded": n_better, "selected_for_generator": len(selected),
            "mean_draft_detector": round(sum(c["draft_detector"] for c in candidates) / max(1, len(candidates)), 4),
            "mean_source_detector": round(sum(c["source_detector"] for c in candidates) / max(1, len(candidates)), 4),
            "mean_delta": round(sum(c["delta"] for c in candidates) / max(1, len(candidates)), 4),
            "selected_mean_detector": round(sum(c["draft_detector"] for c in selected) / len(selected), 4) if selected else None,
            "selected_mean_meaning": round(sum(c["meaning"] for c in selected) / len(selected), 3) if selected else None,
            "selected_mean_changed": round(sum(c["changed"] for c in selected) / len(selected), 3) if selected else None,
            "generator_sft_ok": None, "discriminator_sft_ok": None,
        }

        if not args.gen_steps_skip_train:
            gen_ok = False
            if len(selected) >= 2:
                gen_val = DATA / ("style_sft_val.jsonl" if style_prefix else "change_conditioned_sft_val.jsonl")
                cmd = [
                    sys.executable, str(ROOT / "scripts/finetune_flan_t5_base_humanizer.py"),
                    "--epochs", "1", "--lr", "8e-5",
                    "--lora-r", "64", "--lora-alpha", "128",
                    "--init-from", str(current_gen_dir),
                    "--train-file", str(out_dir / f"gen_round{round_no}_train.jsonl"),
                    "--val-file", str(gen_val),
                    "--output", str(gen_forward),
                    "--max-in", "352", "--max-out", "320",
                    "--max-batch", "1", "--token-budget", "640", "--grad-accum", "1",
                    "--max-steps", str(args.gen_steps), "--min-examples", "2",
                ]
                print(f"SFT generator: {len(selected)} rewarded rows -> {len(selected_rows) * max(1, (args.gen_steps + len(selected_rows) - 1) // len(selected_rows))} repeated rows, {args.gen_steps} steps", flush=True)
                gen_proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
                (out_dir / f"gen_train_round{round_no}.log").write_text(
                    gen_proc.stdout + "\n" + gen_proc.stderr, encoding="utf-8"
                )
                gen_ok = gen_proc.returncode == 0 and (gen_forward / "model.safetensors").is_file()
                round_report["generator_sft_ok"] = gen_ok
                print(f"generator SFT exit={gen_proc.returncode} ok={gen_ok}", flush=True)
            else:
                round_report["generator_sft_ok"] = False
                print("not enough rewarded drafts for generator SFT this round", flush=True)

            cmd = [
                sys.executable, str(ROOT / "scripts/finetune_detector_raid.py"),
                "--epochs", "1", "--lr", "3e-5", "--batch", "4", "--max-len", "320",
                "--max-steps", str(args.det_steps),
                "--init-from", str(current_det_dir),
                "--train-file", str(out_dir / f"det_round{round_no}_train.jsonl"),
                "--eval-file", str(DATA / "detector_eval.jsonl"),
                "--output", str(det_forward),
            ]
            print(f"SFT discriminator: {len(det_train_rows)} train rows, {args.det_steps} steps", flush=True)
            det_proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            (out_dir / f"det_train_round{round_no}.log").write_text(
                det_proc.stdout + "\n" + det_proc.stderr, encoding="utf-8"
            )
            det_ok = det_proc.returncode == 0 and (det_forward / "model.safetensors").is_file()
            round_report["discriminator_sft_ok"] = det_ok
            if det_ok:
                try:
                    det_report = json.loads((det_forward / "detector-report.json").read_text(encoding="utf-8"))
                    round_report["discriminator_eval"] = {
                        "auroc": det_report["tuned_eval"]["auroc"],
                        "tpr_at_fpr5": det_report["tuned_eval"]["tpr_at_fpr5"],
                        "human_mean": det_report["tuned_eval"]["human_mean"],
                        "ai_mean": det_report["tuned_eval"]["ai_mean"],
                    }
                except Exception:  # noqa: BLE001
                    pass
                current_det_dir = det_forward
            else:
                print("discriminator SFT failed; keeping the previous discriminator", flush=True)
            print(f"discriminator SFT exit={det_proc.returncode} ok={det_ok}", flush=True)
            if gen_ok:
                current_gen_dir = gen_forward
            else:
                print("generator SFT skipped/failed; keeping the previous generator", flush=True)

        report["rounds"].append(round_report)
        report["elapsed_sec"] = round(time.time() - started, 1)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["final_generator"] = str(current_gen_dir)
    report["final_discriminator"] = str(current_det_dir)
    report["elapsed_sec"] = round(time.time() - started, 1)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("GAN adversarial run done. Generator:", current_gen_dir, "Discriminator:", current_det_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
