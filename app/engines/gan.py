"""The adversarial refinement loop.

The humanizer is the *generator*; the detector is the *discriminator*. Each
round the generator rewrites the current best text (conditioned on the
discriminator's highlighted spans), the discriminator re-scores it, and a
meaning-preservation judge decides whether the candidate may replace the best
text. This is inference-time adversarial search -- not a jointly trained GAN --
and the reward is explicit and inspectable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.core.meaning import score_meaning
from app.schemas import (
    DetectionResult,
    GanRequest,
    GanResponse,
    GanRound,
    MeaningReport,
)

from .base import Detection, DetectorEngine, HumanizerEngine, ProgressFn


@dataclass
class GanConfig:
    max_rounds: int = 3
    detector_target: float = 0.12
    meaning_floor: float = 0.72
    patience: int = 1


def reward(detector: float, meaning: float) -> float:
    """Higher is better: 65% detector suppression, 35% meaning retention."""
    return 0.65 * (1.0 - detector) + 0.35 * meaning


def detection_schema(d: Detection) -> DetectionResult:
    return DetectionResult(
        overall=round(d.overall, 4),
        verdict=d.verdict,
        spans=d.spans,
        sentences=d.sentences,
        stats=d.stats,
        engine=d.engine,
        elapsed_ms=d.elapsed_ms,
    )


def _emit(progress: ProgressFn | None, event: dict[str, Any]) -> None:
    if progress is not None:
        try:
            progress(event)
        except Exception:
            # A dead SSE consumer must never kill the generation.
            pass


class GanOrchestrator:
    def __init__(self, humanizer: HumanizerEngine, detector: DetectorEngine):
        self.humanizer = humanizer
        self.detector = detector

    # ------------------------------------------------------------------
    def run(self, req: GanRequest, progress: ProgressFn | None = None) -> GanResponse:
        started = time.perf_counter()
        text = req.text
        before = self.detector.detect(text)
        engine = f"{self.humanizer.name} + {self.detector.name}"
        _emit(
            progress,
            {
                "type": "start",
                "engine": engine,
                "before": detection_schema(before).model_dump(),
                "max_rounds": req.max_rounds,
            },
        )

        best_text = text
        best_det = before
        best_meaning = score_meaning(text, text)
        best_reward = reward(before.overall, 1.0)
        feedback = before.spans
        rounds: list[GanRound] = []
        accepted = 0
        stagnant = 0
        converged = False

        for i in range(1, req.max_rounds + 1):
            _emit(
                progress,
                {
                    "type": "phase",
                    "phase": "humanizing",
                    "round": i,
                    "message": f"Round {i}: rewriting with feedback from {len(feedback)} flagged span(s)",
                },
            )
            t0 = time.perf_counter()
            candidate = self.humanizer.humanize(
                best_text,
                req.options,
                feedback=feedback,
                round_index=i,
                progress=progress,
            )
            _emit(
                progress,
                {
                    "type": "phase",
                    "phase": "detecting",
                    "round": i,
                    "message": f"Round {i}: discriminator scoring candidate",
                },
            )
            det = self.detector.detect(candidate)
            meaning = score_meaning(text, candidate)
            r = reward(det.overall, meaning.score)

            if not candidate.strip() or candidate.strip() == best_text.strip():
                accepted_round = False
                reason = "Generator returned no change"
            elif meaning.score < req.meaning_floor:
                accepted_round = False
                reason = (
                    f"Blocked: meaning {meaning.score:.2f} is below the {req.meaning_floor:.2f} floor"
                )
            elif r <= best_reward + 1e-3:
                accepted_round = False
                reason = f"Blocked: reward {r:.3f} did not beat {best_reward:.3f}"
            else:
                accepted_round = True
                reason = (
                    f"Accepted: detector {best_det.overall:.2f} -> {det.overall:.2f}, "
                    f"meaning {meaning.score:.2f}"
                )

            if accepted_round:
                best_text, best_det, best_meaning = candidate, det, meaning
                best_reward = r
                accepted += 1
                stagnant = 0
            else:
                stagnant += 1
            feedback = det.spans or feedback

            preview = candidate if len(candidate) <= 8000 else ""
            round_row = GanRound(
                index=i,
                detector=round(det.overall, 4),
                meaning=round(meaning.score, 4),
                reward=round(r, 4),
                accepted=accepted_round,
                reason=reason,
                spans=det.spans[:24],
                preview=candidate[:280] + ("..." if len(candidate) > 280 else ""),
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                text=preview,
            )
            rounds.append(round_row)
            _emit(progress, {"type": "round", "round": round_row.model_dump()})

            if best_det.overall <= req.detector_target and best_meaning.score >= req.meaning_floor:
                converged = True
                break
            if stagnant > req.patience:
                break

        result = GanResponse(
            input=text,
            output=best_text,
            before=detection_schema(before),
            after=detection_schema(best_det),
            meaning=MeaningReport(**best_meaning.to_dict()),
            rounds=rounds,
            accepted_rounds=accepted,
            converged=converged,
            engine=engine,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            options=req,
        )
        _emit(progress, {"type": "done", "result": result.model_dump()})
        return result

    # ------------------------------------------------------------------
    def run_single(self, req: GanRequest, progress: ProgressFn | None = None) -> GanResponse:
        """One generator pass with before/after detection (no adversarial search)."""
        started = time.perf_counter()
        before = self.detector.detect(req.text)
        engine = f"{self.humanizer.name} + {self.detector.name}"
        _emit(
            progress,
            {
                "type": "start",
                "engine": engine,
                "before": detection_schema(before).model_dump(),
                "max_rounds": 1,
            },
        )
        candidate = self.humanizer.humanize(
            req.text, req.options, feedback=before.spans, round_index=1, progress=progress
        )
        after = self.detector.detect(candidate)
        meaning = score_meaning(req.text, candidate)
        round_row = GanRound(
            index=1,
            detector=round(after.overall, 4),
            meaning=round(meaning.score, 4),
            reward=round(reward(after.overall, meaning.score), 4),
            accepted=True,
            reason=f"Single pass: detector {before.overall:.2f} -> {after.overall:.2f}",
            spans=after.spans[:24],
            preview=candidate[:280] + ("..." if len(candidate) > 280 else ""),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            text=candidate if len(candidate) <= 8000 else "",
        )
        result = GanResponse(
            input=req.text,
            output=candidate,
            before=detection_schema(before),
            after=detection_schema(after),
            meaning=MeaningReport(**meaning.to_dict()),
            rounds=[round_row],
            accepted_rounds=1,
            converged=False,
            engine=engine,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            options=req,
        )
        _emit(progress, {"type": "done", "result": result.model_dump()})
        return result
