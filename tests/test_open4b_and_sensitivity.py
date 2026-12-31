"""Tests for detector sensitivity shifting and the local 4B humanizer helpers."""

from __future__ import annotations

import pytest

from app.engines import detector as detector_mod
from app.engines.base import ModelNotReady


def test_sensitivity_is_identity_at_half_and_monotonic():
    assert detector_mod.apply_sensitivity(0.94, 0.5) == pytest.approx(0.94, abs=1e-6)
    low = detector_mod.apply_sensitivity(0.94, 0.0)
    mid = detector_mod.apply_sensitivity(0.94, 0.5)
    high = detector_mod.apply_sensitivity(0.94, 1.0)
    assert low < mid < high
    # A human-ish score moves down when strict and up when aggressive.
    assert detector_mod.apply_sensitivity(0.23, 0.0) < 0.23
    assert detector_mod.apply_sensitivity(0.23, 1.0) > 0.23
    # Out-of-range slider values are clamped.
    assert detector_mod.apply_sensitivity(0.5, -3) == detector_mod.apply_sensitivity(0.5, 0.0)
    assert detector_mod.apply_sensitivity(0.5, 9) == detector_mod.apply_sensitivity(0.5, 1.0)


def test_span_threshold_curve():
    assert detector_mod.span_threshold(0.0) == pytest.approx(0.90)
    assert detector_mod.span_threshold(0.5) == pytest.approx(0.65)
    assert detector_mod.span_threshold(1.0) == pytest.approx(0.40)


def test_detector_percentage_responds_to_sensitivity(monkeypatch):
    engine = detector_mod.ClassifierDetector()
    engine._calibration = None
    monkeypatch.setattr(detector_mod, "require_torch", lambda: None)
    monkeypatch.setattr(engine, "_load", lambda: None)

    raw = [
        {"start": 0, "end": 10, "text": "Sentence one.", "raw": 0.95, "probs": [0.05, 0.95]},
        {"start": 11, "end": 22, "text": "Sentence two.", "raw": 0.20, "probs": [0.8, 0.2]},
    ]
    monkeypatch.setattr(engine, "_contextual_raw_scores", lambda text: raw)

    strict = engine.detect("Sentence one. Sentence two.", 0.0)
    balanced = engine.detect("Sentence one. Sentence two.", 0.5)
    aggressive = engine.detect("Sentence one. Sentence two.", 1.0)
    assert strict.overall < balanced.overall < aggressive.overall
    assert balanced.stats["base_overall"] == pytest.approx(balanced.overall, abs=1e-4)
    assert all(s["base_score"] == pytest.approx(s0, abs=1e-3) for s, s0 in zip(
        balanced.sentences, [0.95, 0.20], strict=False))
    assert len(strict.spans) <= len(balanced.spans) <= len(aggressive.spans)


def test_open4b_missing_model_raises_model_not_ready(monkeypatch):
    from app.engines import open4b

    monkeypatch.setattr(open4b, "find_gguf", lambda: None)
    with pytest.raises(ModelNotReady) as excinfo:
        open4b.OpenHumanizer4B()
    assert "not downloaded" in str(excinfo.value).lower()


def test_open4b_cleaning_and_fact_checks():
    from app.engines import open4b

    src = "The scheme costs $1.9 billion and affects 12,000 residents in Iowa."
    cleaned = open4b._clean_generation("Rewritten: The plan costs $1.9 billion and touches 12,000 people in Iowa.", 12)
    assert cleaned.startswith("The plan costs")
    assert open4b._fact_problems(src, cleaned) == []
    bad = open4b._fact_problems(src, "The plan costs $2.4 billion and affects 15,000 people in Iowa.")
    assert bad, "changed/added numbers must be reported"


def test_open4b_similarity_flags_near_identical():
    from app.engines import open4b

    assert open4b._similarity("one two three four", "one two three four") == 1.0
    assert open4b._similarity("one two three four", "completely different words here") == 0.0
