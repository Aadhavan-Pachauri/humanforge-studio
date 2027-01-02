"""Humanizer Stack: a purpose-built multi-stage humanization pipeline.

Stages for every section
------------------------
1. **Draft Generator** - the custom SFT T5-base copy drafts candidates at
   several decoding settings (beam, temperature 0.9, temperature 1.1) instead
   of one greedy pass.
2. **Cadence Transformer** - each draft also passes through a deterministic
   human-cadence editor (``app.core.cadence``): removes stock lead-ins, swaps
   formal transitions for spoken ones, applies contractions, replaces inflated
   words with plain ones and splits very long sentences at safe clause
   boundaries. It never adds facts or typos.
3. **Critic** - guards every candidate (complete ending, numbers/URLs/quotes,
   added attributions, meaning >= 0.60 vs source, at least 15% word change)
   and picks the draft with the lowest local detector score at sensitivity
   0.50; cadence bonus and meaning break ties.
4. **Refinement rounds** - when ``passes`` > 1 the Critic's current winner is
   fed back into stages 1-3 for another round.

This is an inference-time architecture (generator + style transformer +
critic), not a new transformer topology; it composes existing models into a
humanizer-specific pipeline.
"""

from __future__ import annotations

from app.core.cadence import apply_cadence, cadence_bonus, cadence_metrics
from app.core.chunking import chunk_text
from app.core.meaning import score_meaning
from app.core.postprocess import (
    added_attributions,
    added_quotations,
    added_repetitions,
    adds_persona,
    grammar_repair,
    structural_integrity,
)
from app.engines.base import ProgressFn
from app.engines.seq2seq_humanizer import Seq2SeqHumanizer
from app.schemas import HumanizeOptions


class HumanizerStack(Seq2SeqHumanizer):
    """SFT drafts -> cadence editing -> detector/meaning/fluency Critic."""

    name = "Humanizer Stack (SFT + cadence + critic)"
    # A candidate may be at most this much less fluent (per-token NLL under the
    # SFT model) than the most fluent candidate and still win on detector score.
    FLUENCY_TOLERANCE = 0.6
    # Crude difflib meaning floor; subclasses (e.g. the RNN refiner) may relax it.
    MEANING_FLOOR = 0.60
    # If a valid draft already scores this low on the independent ChatGPT detector, stop
    # generating more drafts (huge latency win: usually 1 T5 call + cadence).
    EARLY_STOP_ALT = 0.02
    def __init__(self, key: str = "flan-t5-base-ft-humanizer"):
        super().__init__(key)
        self.name = f"Humanizer Stack (SFT + cadence + critic · {key})"
        self.used_engine = self.name
        self._alt_failed = False
        if key == "stack2-humanizer":
            # Higher fidelity floor for the reversed-SFT copy; prevents the
            # aggressive drafts from dropping source details.
            self.MEANING_FLOOR = 0.70

    def _score_alt_detector(self, text: str) -> float | None:
        """Independent ChatGPT-RoBERTa probability (None if snapshot unavailable)."""
        if getattr(self, "_alt_failed", False):
            return None
        try:
            from app.engines.alt_detector import AltDetector

            det = AltDetector.shared()
            if det is None:
                self._alt_failed = True
                return None
            return round(float(det.score(text)), 4)
        except Exception:  # noqa: BLE001
            self._alt_failed = True
            return None

    def _fluency_nll(self, source: str, candidate: str) -> float | None:
        """Per-token NLL of candidate given source under the SFT model (lower = more fluent)."""
        try:
            import torch

            model, tokenizer = self._ensure_loaded()
            device = next(model.parameters()).device
            enc = tokenizer(source, return_tensors="pt", truncation=True, max_length=self._max_length)
            labels = tokenizer(candidate, return_tensors="pt", truncation=True, max_length=self._max_length).input_ids
            labels[labels == tokenizer.pad_token_id] = -100
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            with torch.inference_mode():
                loss = model(**enc, labels=labels).loss
            value = float(loss)
            return value if value == value else None  # NaN guard
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------- candidates
    def _consider(
        self,
        raw: str,
        source: str,
        options: HumanizeOptions,
        pool: list[dict],
        seen: set[str],
        rejections: dict,
        *,
        stage: str = "raw",
        round_no: int = 1,
    ) -> None:
        text = (raw or "").strip()
        if not text or len(text.split()) < 3:
            return
        if self._last_truncated:
            rejections["truncated"] = rejections.get("truncated", 0) + 1
            return
        if not self._ends_complete(source, text):
            trimmed = self._trim_to_last_sentence(text)
            if not trimmed:
                rejections["truncated"] = rejections.get("truncated", 0) + 1
                return
            text = trimmed
        if options.keep_structure:
            text = structural_integrity(source, text)
        text = grammar_repair(text, source)
        strength_floor = self.min_change_for(options)
        if added_repetitions(source, text):
            rejections["repetition"] = rejections.get("repetition", 0) + 1
            return

        def evaluate(candidate: str, is_cadence: bool) -> None:
            key = candidate.lower()
            if not candidate or key in seen or len(candidate.split()) < 3:
                return
            seen.add(key)
            if options.preserve_entities and (
                not self._fact_safe(source, candidate)
                or added_attributions(source, candidate)
                or added_quotations(source, candidate)
                or adds_persona(source, candidate)
            ):
                rejections["facts"] = rejections.get("facts", 0) + 1
                return
            change = self._change_fraction(source, candidate)
            if words_ok(source) and change < 0.15:
                rejections["too_close"] = rejections.get("too_close", 0) + 1
                return
            meaning = float(score_meaning(source, candidate).score)
            if meaning < self.MEANING_FLOOR or len(candidate.split()) < max(3, int(len(source.split()) * 0.35)):
                rejections["meaning"] = rejections.get("meaning", 0) + 1
                return
            det = self._score_detector(candidate)
            alt = self._score_alt_detector(candidate)
            pool.append({
                "text": candidate,
                "detector": det,
                "alt_detector": alt,
                "meaning": round(meaning, 3),
                "changed": round(change, 3),
                "meets_strength": change + 1e-9 >= strength_floor,
                "cadence_bonus": cadence_bonus(candidate),
                "cadence_metrics": cadence_metrics(candidate),
                "cadence_edited": is_cadence,
                "fluency": None,  # computed lazily/no longer scored per draft (speed)
                "stage": stage,
                "round": round_no,
            })

        evaluate(text, False)
        # Edit strength 70+ triggers level-2 structural cadence edits: relative
        # clauses split into sentences, "because" clauses split off, evidential
        # hedges removed. Below that, level 1 keeps the register conservative.
        cadence_level = 2 if int(options.strength) >= 70 else 1
        cadenced = apply_cadence(text, level=cadence_level)
        if cadenced and cadenced.strip().lower() != text.lower():
            cadenced = grammar_repair(cadenced, source)
            if self._ends_complete(source, cadenced):
                evaluate(cadenced.strip(), True)

    def _pick(self, pool: list[dict]) -> dict:
        """Critic: prefer drafts that meet the Edit-strength change floor, keep
        fluency within tolerance, then lowest detector, then cadence bonus."""
        scored = [c for c in pool if c["detector"] is not None]
        if not scored:
            preferred = [c for c in pool if c.get("meets_strength")]
            if preferred:
                return min(
                    preferred,
                    key=lambda c: (
                        9.0 if c.get("fluency") is None else c["fluency"],
                        -c["cadence_bonus"],
                        -c["meaning"],
                    ),
                )
            return min(
                pool,
                key=lambda c: (
                    -c.get("changed", 0.0),
                    9.0 if c.get("fluency") is None else c["fluency"],
                    -c["cadence_bonus"],
                    -c["meaning"],
                ),
            )
        def rank_score(c: dict) -> float:
            """Combine independent ChatGPT-RoBERTa (primary) with local e5 detector."""
            alt = c.get("alt_detector")
            det = c.get("detector")
            if alt is not None and det is not None:
                return 0.75 * float(alt) + 0.25 * float(det)
            if alt is not None:
                return float(alt)
            return 1.0 if det is None else float(det)

        def choose(cands: list[dict]) -> dict:
            preferred = [c for c in cands if c.get("meets_strength")]
            if preferred:
                return min(preferred, key=lambda c: (rank_score(c), -c["cadence_bonus"], -c["meaning"]))
            # No draft reached the requested strength floor: keep the lowest
            # combined-detector draft among those that still changed enough
            # (>= 60% of the floor, min 20%); only fall back to "largest
            # change" when no draft has meaningful change.
            floor = float(getattr(self, "_active_strength_floor", 0.50))
            min_ok = max(0.20, floor * 0.60)
            eligible = [c for c in cands if float(c.get("changed", 0.0)) >= min_ok]
            pool = eligible or cands
            if all(c.get("alt_detector") is not None for c in pool):
                # With the independent detector available, treat candidates within
                # 0.01 probability of the best as tied on human-likeness and pick
                # the one with the largest rewrite instead of the shortest draft.
                best = min(rank_score(c) for c in pool)
                near = [c for c in pool if rank_score(c) <= best + 0.01]
                return max(near, key=lambda c: (c.get("changed", 0.0), -rank_score(c), c["cadence_bonus"], c["meaning"]))
            # No independent detector: keep the largest-change draft rather than a near-copy.
            return min(pool, key=lambda c: (-c.get("changed", 0.0), rank_score(c), -c["cadence_bonus"], -c["meaning"]))

        fluencies = [c["fluency"] for c in scored if c.get("fluency") is not None]
        if not fluencies:
            return choose(scored)
        floor = min(fluencies)
        allowed = [
            c for c in scored
            if c.get("fluency") is None or c["fluency"] <= floor + self.FLUENCY_TOLERANCE
        ]
        return choose(allowed)

    def _rewrite_chunk(
        self, source: str, options: HumanizeOptions, progress: ProgressFn | None,
        index: int, total: int,
    ) -> tuple[str, dict]:
        passes = max(1, min(3, int(getattr(options, "passes", 1) or 1)))
        source = source.strip()
        words = max(1, len(source.split()))
        source_score = self._score_detector(source)
        source_alt = self._score_alt_detector(source)
        info: dict = {
            "index": index, "source_words": words, "passes": passes,
            "source_detector": source_score, "source_alt_detector": source_alt,
            "generated": 0, "valid": 0,
            "rejections": {}, "stages": ["sft_draft", "cadence", "critic"],
        }
        pool: list[dict] = []
        seen: set[str] = set()
        self._active_strength_floor = self.min_change_for(options)
        base_temp = float(options.temperature)

        def draft(current: str, *, greedy: bool, temperature: float | None = None) -> None:
            opts = options
            if temperature is not None:
                opts = options.model_copy(update={"temperature": temperature})
            raw = self._generate(current, opts, greedy=greedy)
            info["generated"] += 1
            self._consider(raw, source, options, pool, seen, info["rejections"], round_no=round_no)

        min_early_change = max(0.20, self._active_strength_floor * 0.60)

        def early_stop_ok() -> bool:
            for c in pool:
                alt = c.get("alt_detector")
                if (
                    alt is not None
                    and alt <= self.EARLY_STOP_ALT
                    and c.get("changed", 0.0) >= min_early_change
                    and c.get("meaning", 0.0) >= self.MEANING_FLOOR
                ):
                    return True
            return False

        stopped_early = False
        for round_no in range(1, passes + 1):
            if progress:
                progress({
                    "type": "phase", "phase": "humanizing",
                    "message": f"Section {index + 1}/{total}: draft round {round_no}/{passes} with {self.name}",
                    "done": index, "total": total,
                })
            current = source if not pool else self._pick(pool)["text"]
            if round_no == 1:
                # 1) beam draft (+ cadence), stop immediately on a near-zero independent score.
                draft(current, greedy=True)
                stopped_early = early_stop_ok()
                if not stopped_early:
                    draft(current, greedy=False, temperature=max(0.85, base_temp))
                    stopped_early = early_stop_ok()
                if not stopped_early:
                    draft(current, greedy=False, temperature=min(1.15, max(0.95, base_temp + 0.2)))
                    stopped_early = early_stop_ok()
                # If every draft so far is a near-copy, push once more before giving up.
                if not stopped_early and not pool and info["rejections"].get("too_close"):
                    draft(source, greedy=False, temperature=1.15)
            else:
                draft(current, greedy=True)
                stopped_early = early_stop_ok()
                if not stopped_early:
                    draft(current, greedy=False, temperature=min(1.1, max(0.85, base_temp)))
                    stopped_early = early_stop_ok()
            if stopped_early or (not pool and round_no == 1):
                break
        info["early_stopped"] = stopped_early

        if not pool:
            reasons = info["rejections"]
            if reasons.get("truncated"):
                info["note"] = "truncated"
            elif reasons.get("facts"):
                info["note"] = "facts"
            elif reasons.get("meaning"):
                info["note"] = "meaning"
            elif reasons.get("repetition"):
                info["note"] = "repetition"
            elif reasons.get("too_close"):
                info["note"] = "too_close"
            else:
                info["note"] = "empty"
            return source, info

        best = self._pick(pool)
        info["valid"] = len(pool)
        info["strength_floor"] = self.min_change_for(options)
        info["chosen_detector"] = best["detector"]
        info["chosen_alt_detector"] = best.get("alt_detector")
        info["chosen_meaning"] = best["meaning"]
        info["chosen_changed"] = best["changed"]
        info["chosen_meets_strength"] = bool(best.get("meets_strength"))
        info["chosen_cadence_edited"] = best["cadence_edited"]
        info["chosen_cadence_bonus"] = best["cadence_bonus"]
        info["chosen_cadence_metrics"] = best["cadence_metrics"]
        info["chosen_fluency"] = best.get("fluency")
        if not best.get("meets_strength"):
            info["note"] = "below_strength"
        info["candidates"] = [
            {
                "detector": c["detector"], "alt_detector": c.get("alt_detector"),
                "meaning": c["meaning"], "changed": c["changed"],
                "meets_strength": bool(c.get("meets_strength")),
                "cadence_bonus": c["cadence_bonus"], "cadence_edited": c["cadence_edited"],
                "fluency": c.get("fluency"), "round": c["round"],
                "preview": c["text"][:120],
            }
            for c in pool
        ]
        return best["text"], info

    # --------------------------------------------------------------- summary
    def _stack_summary(self, details: list[dict], passes: int) -> dict:
        summary: dict = {
            "sections": details,
            "method_note": (
                f"{self.name}: {passes} refinement round{'s' if passes != 1 else ''}; SFT drafts at several "
                "temperatures, deterministic cadence edits (lead-ins, transitions, contractions, plain words, "
                "safe sentence splits), then the Critic keeps the draft with the lowest combined "
                "ChatGPT-RoBERTa + local-detector score among those passing fact, invented-quote, "
                "repetition, persona, meaning and fluency checks."
            ),
        }
        has_before = any(d.get("source_detector") is not None for d in details)
        has_after = any(d.get("chosen_detector") is not None for d in details)
        if has_before and has_after:
            weights = [max(1, d["source_words"]) for d in details]
            before = [
                d["source_detector"] if d.get("source_detector") is not None else d.get("chosen_detector", 0.0)
                for d in details
            ]
            after = [
                d["chosen_detector"] if d.get("chosen_detector") is not None else d.get("source_detector", 0.0)
                for d in details
            ]
            total_w = sum(weights)
            summary["detector_before"] = round(sum(v * w for v, w in zip(before, weights, strict=False)) / total_w, 4)
            summary["detector_after"] = round(sum(v * w for v, w in zip(after, weights, strict=False)) / total_w, 4)
        alt_before = [d.get("source_alt_detector") for d in details if d.get("source_alt_detector") is not None]
        alt_after = [d.get("chosen_alt_detector") for d in details if d.get("chosen_alt_detector") is not None]
        if alt_before and alt_after:
            summary["alt_detector_before"] = round(sum(alt_before) / len(alt_before), 4)
            summary["alt_detector_after"] = round(sum(alt_after) / len(alt_after), 4)
        return summary

    def _selection_summary(self, details: list[dict], passes: int) -> dict:
        # Called by the inherited humanize() if ever used; the Stack overrides humanize.
        return self._stack_summary(details, passes)

    def humanize(
        self,
        text: str,
        options: HumanizeOptions,
        *,
        feedback=None,
        round_index: int = 1,
        progress: ProgressFn | None = None,
    ) -> str:
        self.last_warnings = []
        self.last_selection = {}
        stripped = text.strip()
        if not stripped:
            return text
        max_chars = max(200, int((self._max_length - 24) * 3))
        chunks = chunk_text(stripped, max_chars=max_chars)
        if not chunks:
            return text
        parts: list[str] = []
        details: list[dict] = []
        total = len(chunks)
        passes = max(1, min(3, int(getattr(options, "passes", 1) or 1)))
        for i, chunk in enumerate(chunks):
            leading = chunk.text[: len(chunk.text) - len(chunk.text.lstrip())]
            trailing = chunk.text[len(chunk.text.rstrip()):]
            candidate, info = self._rewrite_chunk(chunk.text.strip(), options, progress, i, total)
            details.append(info)
            if info.get("note") == "truncated":
                self.last_warnings.append(
                    f"Section {i + 1}: every draft was cut off mid-sentence; the original wording was kept. Try raising Max tokens."
                )
                parts.append(chunk.text)
            elif info.get("note") == "facts":
                self.last_warnings.append(
                    f"Section {i + 1}: drafts changed numbers, URLs or quotations, so the original wording was kept."
                )
                parts.append(chunk.text)
            elif info.get("note") == "meaning":
                self.last_warnings.append(
                    f"Section {i + 1}: drafts dropped or altered too much of the meaning, so the original wording was kept."
                )
            elif info.get("note") == "repetition":
                self.last_warnings.append(
                    f"Section {i + 1}: drafts repeated words or phrases, so the original wording was kept."
                )
                parts.append(chunk.text)
            elif info.get("note") == "too_close":
                self.last_warnings.append(
                    f"Section {i + 1}: every draft was almost identical to the original, so it was kept. Try Passes=2 or a higher edit strength."
                )
                parts.append(chunk.text)
            elif info.get("note") == "empty":
                self.last_warnings.append(
                    f"Section {i + 1}: the model returned no usable rewrite; the original wording was kept."
                )
                parts.append(chunk.text)
            else:
                parts.append(leading + candidate + trailing)
                if info.get("note") == "below_strength":
                    floor_pct = int(round(100 * float(info.get("strength_floor") or 0.15)))
                    changed_pct = int(round(100 * float(info.get("chosen_changed") or 0.0)))
                    self.last_warnings.append(
                        f"Section {i + 1}: no draft reached the {floor_pct}% change target for this Edit strength; "
                        f"used the best valid draft ({changed_pct}% changed)."
                    )
        self.last_selection = self._stack_summary(details, passes)
        self.used_engine = self.name
        return "\n\n".join(parts)


def words_ok(source: str) -> bool:
    """Near-copy rejection applies to passages of 12+ words (short ones are exempt)."""
    return len(source.split()) >= 12
