"""Tests for the custom RNN-Refiner architecture primitives."""

from __future__ import annotations

import torch

from app.models.rnn_refiner import VOICES, RNNRefiner, strength_bucket


def test_strength_bucket_maps_0_100_to_five_buckets():
    assert strength_bucket(0) == 0
    assert strength_bucket(19) == 0
    assert strength_bucket(20) == 1
    assert strength_bucket(59) == 2
    assert strength_bucket(80) == 4
    assert strength_bucket(100) == 4
    assert strength_bucket(250) == 4  # clamped


def test_voice_ids_cover_ui_tones():
    for tone in ("natural", "casual", "professional", "academic", "storytelling", "journalistic"):
        assert tone in VOICES


def test_refiner_preserves_memory_shape_and_is_residual():
    refiner = RNNRefiner(d_model=32, hidden=16, voices=len(VOICES), strength_buckets=5)
    memory = torch.randn(2, 7, 32)
    voice = torch.tensor([0, 2])
    strength = torch.tensor([1, 4])
    temperature = torch.tensor([0.9, 1.1])
    out = refiner(memory, voice, strength, temperature)
    assert out.shape == memory.shape
    # With gates initialised small, output stays close to the source memory.
    assert torch.isfinite(out).all()
    assert (out - memory).abs().mean() < memory.abs().mean()
