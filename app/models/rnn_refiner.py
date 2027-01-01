"""RNN refinement block for the custom HumanForge humanizer architecture.

The SFT T5-base checkpoint is an encoder-decoder transformer. This module is a
small, humanizer-specific addition that sits *between* the T5 encoder and
decoder:

    source tokens -> T5 encoder -> BiGRU refiner + voice/strength/temperature
    control vector -> residual LayerNorm memory -> T5 decoder

The residual gate starts almost closed, so an untrained refiner behaves like
the original T5; SFT then teaches it when to rewrite the encoder memory.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

VOICES = ("natural", "casual", "professional", "academic", "storytelling", "journalistic")
VOICE_ID = {name: i for i, name in enumerate(VOICES)}
STRENGTH_BUCKETS = 5
REFINER_FILE = "rnn_refiner.pt"
CONFIG_FILE = "rnn_humanizer.json"


def strength_bucket(strength: float | int) -> int:
    """Map a 0-100 edit strength to one of five training/control buckets."""
    value = max(0, min(100, int(round(float(strength)))))
    return max(0, min(STRENGTH_BUCKETS - 1, value // 20))


class RNNRefiner(nn.Module):
    def __init__(self, d_model: int = 768, hidden: int = 384, voices: int = len(VOICES),
                 strength_buckets: int = STRENGTH_BUCKETS):
        super().__init__()
        self.gru = nn.GRU(d_model, hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * hidden, d_model)
        # Raw gates; sigmoid(-3) ~= 0.047 and sigmoid(-4) ~= 0.018 so an
        # untrained refiner starts close to the original T5 encoder memory.
        # No extra LayerNorm: T5 encoder states are already RMS-normalized and
        # a standard LayerNorm would shift the distribution the decoder expects.
        self.gate = nn.Parameter(torch.tensor(-3.0))
        self.control_gate = nn.Parameter(torch.tensor(-4.0))
        self.voice_embed = nn.Embedding(voices, d_model)
        self.strength_embed = nn.Embedding(strength_buckets, d_model)
        self.temp_proj = nn.Linear(1, d_model)

    def forward(self, memory: torch.Tensor, voice_id: torch.Tensor,
                strength_bucket_id: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        refined, _ = self.gru(memory)
        refined = self.proj(refined)
        control = (
            self.voice_embed(voice_id)
            + self.strength_embed(strength_bucket_id)
            + self.temp_proj(temperature.to(memory.dtype).unsqueeze(-1))
        )
        gated = torch.sigmoid(self.gate)
        control_gated = torch.sigmoid(self.control_gate) * control
        return memory + gated * refined + control_gated.unsqueeze(1)


class RNNHumanizerModel(nn.Module):
    """T5 encoder -> RNN refiner -> T5 decoder, with a generate() passthrough."""

    def __init__(self, t5: nn.Module, refiner: RNNRefiner):
        super().__init__()
        self.t5 = t5
        self.refiner = refiner

    def refined_encoder_outputs(self, input_ids, attention_mask, voice_id,
                                strength_bucket_id, temperature):
        from transformers.modeling_outputs import BaseModelOutput

        with torch.no_grad():
            encoded = self.t5.encoder(input_ids=input_ids, attention_mask=attention_mask)
        refined = self.refiner(
            encoded.last_hidden_state, voice_id, strength_bucket_id, temperature
        )
        return BaseModelOutput(last_hidden_state=refined)

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                voice_id=None, strength_bucket_id=None, temperature=None):
        if input_ids is None and labels is not None:
            input_ids = labels.new_zeros((labels.size(0), 1))
        batch = input_ids.size(0)
        device = input_ids.device
        if voice_id is None:
            voice_id = torch.zeros(batch, dtype=torch.long, device=device)
        if strength_bucket_id is None:
            strength_bucket_id = torch.full((batch,), 2, dtype=torch.long, device=device)
        if temperature is None:
            temperature = torch.full((batch,), 0.9, device=device)
        encoder_outputs = self.refined_encoder_outputs(
            input_ids, attention_mask, voice_id, strength_bucket_id, temperature
        )
        return self.t5(
            encoder_outputs=encoder_outputs,
            attention_mask=attention_mask,
            labels=labels,
        )

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, voice_id, strength_bucket_id,
                 control_temperature, **generation_kwargs):
        # NOTE: control_temperature is the voice-control scalar; the sampling
        # temperature for HF generate lives inside generation_kwargs.
        encoder_outputs = self.refined_encoder_outputs(
            input_ids, attention_mask, voice_id, strength_bucket_id, control_temperature
        )
        return self.t5.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=attention_mask,
            **generation_kwargs,
        )


def save_refiner(directory: str | Path, refiner: RNNRefiner, meta: dict) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(refiner.state_dict(), directory / REFINER_FILE)
    payload = {
        "architecture": "rnn-refiner-t5",
        "d_model": refiner.gru.input_size,
        "hidden": refiner.gru.hidden_size,
        "voices": list(VOICES),
        "strength_buckets": STRENGTH_BUCKETS,
        **meta,
    }
    (directory / CONFIG_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return directory / REFINER_FILE


def load_refiner(directory: str | Path, device: str = "cpu") -> tuple[RNNRefiner, dict]:
    directory = Path(directory)
    config = json.loads((directory / CONFIG_FILE).read_text(encoding="utf-8"))
    refiner = RNNRefiner(
        d_model=int(config.get("d_model", 768)),
        hidden=int(config.get("hidden", 384)),
        voices=len(config.get("voices", VOICES)),
        strength_buckets=int(config.get("strength_buckets", STRENGTH_BUCKETS)),
    )
    state = torch.load(directory / REFINER_FILE, map_location=device)
    refiner.load_state_dict(state)
    refiner.to(device).eval()
    return refiner, config
