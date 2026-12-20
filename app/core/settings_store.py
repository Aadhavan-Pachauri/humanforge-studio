"""Persisted application settings with a UI-ready schema.

Every field carries a human description; the frontend renders it as a delayed
hover tooltip (3s by default) next to the control. The schema is the single
source of truth for defaults, bounds and validation.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from app.config import settings

_LOCK = threading.RLock()

SCHEMA: list[dict[str, Any]] = [
    # ------------------------------------------------------------------ generation
    {
        "group": "generation",
        "key": "generation.tone",
        "label": "Voice",
        "type": "select",
        "default": "natural",
        "options": [
            {"value": "natural", "label": "Natural"},
            {"value": "casual", "label": "Casual"},
            {"value": "professional", "label": "Professional"},
            {"value": "academic", "label": "Academic"},
            {"value": "storytelling", "label": "Storytelling"},
            {"value": "journalistic", "label": "Journalistic"},
        ],
        "description": "The overall voice the rewriter aims for. Natural keeps your original register; the others steer vocabulary, rhythm and formality.",
    },
    {
        "group": "generation",
        "key": "generation.strength",
        "label": "Rewrite strength",
        "type": "range",
        "default": 60,
        "min": 0,
        "max": 100,
        "step": 5,
        "unit": "%",
        "description": "How aggressively sentences are restructured. Low values make surgical edits; high values rewrite more freely. The meaning guard runs regardless.",
    },
    {
        "group": "generation",
        "key": "generation.readability",
        "label": "Readability target",
        "type": "select",
        "default": "keep",
        "options": [
            {"value": "keep", "label": "Keep original"},
            {"value": "simple", "label": "Simple"},
            {"value": "balanced", "label": "Balanced"},
            {"value": "formal", "label": "Formal"},
        ],
        "description": "Constrains sentence length and vocabulary. 'Keep original' never penalises your natural style.",
    },
    {
        "group": "generation",
        "key": "generation.temperature",
        "label": "Temperature",
        "type": "range",
        "default": 0.75,
        "min": 0.0,
        "max": 1.5,
        "step": 0.05,
        "description": "Sampling randomness for the neural rewriter. Lower is steadier and closer to the source; higher is more varied but can drift. Ignored by the demo engine.",
    },
    {
        "group": "generation",
        "key": "generation.top_p",
        "label": "Top-p",
        "type": "range",
        "default": 0.92,
        "min": 0.1,
        "max": 1.0,
        "step": 0.01,
        "description": "Nucleus sampling: only tokens inside this cumulative probability mass are considered. 0.9 is a good default; lower it if the model invents details.",
    },
    {
        "group": "generation",
        "key": "generation.repetition_penalty",
        "label": "Repetition penalty",
        "type": "range",
        "default": 1.08,
        "min": 0.8,
        "max": 1.4,
        "step": 0.01,
        "description": "Discourages loops and repeated phrases. Above ~1.2 the model starts avoiding necessary repeated terms (names, technical vocabulary).",
    },
    {
        "group": "generation",
        "key": "generation.chunk_chars",
        "label": "Chunk size",
        "type": "range",
        "default": 6000,
        "min": 1200,
        "max": 12000,
        "step": 200,
        "unit": "chars",
        "description": "Long documents are processed in sentence-aligned chunks of this size. Larger chunks preserve more context but need more VRAM.",
        "advanced": True,
    },
    {
        "group": "generation",
        "key": "generation.preserve_entities",
        "label": "Protect names & numbers",
        "type": "toggle",
        "default": True,
        "description": "Locks numbers, dates, names, URLs, emails, quoted strings and inline code so a rewrite can never silently change a fact.",
    },
    {
        "group": "generation",
        "key": "generation.keep_structure",
        "label": "Keep document structure",
        "type": "toggle",
        "default": True,
        "description": "Preserves headings, lists, code fences and paragraph breaks from the source document.",
    },
    {
        "group": "generation",
        "key": "generation.seed",
        "label": "Sampling seed",
        "type": "number",
        "default": 7,
        "min": 0,
        "max": 999999,
        "description": "Fixes sampling so a run can be reproduced exactly (given the same model and settings).",
        "advanced": True,
    },
    # ------------------------------------------------------------------ detection
    {
        "group": "detection",
        "key": "detection.sensitivity",
        "label": "Detection sensitivity",
        "type": "range",
        "default": 0.5,
        "min": 0,
        "max": 1,
        "step": 0.05,
        "description": "Moves the threshold for underlining a sentence as AI-generated. Higher sensitivity flags more text; the overall probability score does not change.",
    },
    {
        "group": "detection",
        "key": "detection.backend",
        "label": "Detector backend",
        "type": "select",
        "default": "classifier",
        "options": [
            {"value": "classifier", "label": "Classifier (fast, calibrated)"},
            {"value": "llm", "label": "12B LLM judge (slower, explainable)"},
        ],
        "description": "The classifier gives per-token probabilities and precise spans. The LLM judge uses a second 12B Q4 model on GPU 1 and can explain its reasoning, at the cost of speed.",
        "restart_required": True,
    },
    {
        "group": "detection",
        "key": "detection.window_tokens",
        "label": "Context window",
        "type": "range",
        "default": 512,
        "min": 256,
        "max": 512,
        "step": 64,
        "unit": "tokens",
        "description": "Token window fed to the detector per inference. 512 is the maximum for the default DeBERTa checkpoint.",
        "advanced": True,
    },
    {
        "group": "detection",
        "key": "detection.stride",
        "label": "Window stride",
        "type": "range",
        "default": 128,
        "min": 64,
        "max": 384,
        "step": 32,
        "unit": "tokens",
        "description": "Overlap between windows. Smaller strides give smoother span boundaries but cost more compute on long documents.",
        "advanced": True,
    },
    # ------------------------------------------------------------------ GAN
    {
        "group": "gan",
        "key": "gan.max_rounds",
        "label": "Maximum rounds",
        "type": "range",
        "default": 3,
        "min": 1,
        "max": 8,
        "step": 1,
        "description": "Upper bound on generator/discriminator exchanges. Each round costs one rewrite plus one detection pass over the whole document.",
    },
    {
        "group": "gan",
        "key": "gan.detector_target",
        "label": "Detector target",
        "type": "range",
        "default": 0.12,
        "min": 0.0,
        "max": 0.6,
        "step": 0.01,
        "description": "Early-stop once the AI probability is at or below this value (and meaning is above its floor). Lower targets need more rounds.",
    },
    {
        "group": "gan",
        "key": "gan.meaning_floor",
        "label": "Meaning floor",
        "type": "range",
        "default": 0.72,
        "min": 0.4,
        "max": 0.98,
        "step": 0.01,
        "description": "A candidate is rejected if its meaning-preservation score falls below this floor, no matter how low its detector score. This is the main anti-distortion guard.",
    },
    {
        "group": "gan",
        "key": "gan.patience",
        "label": "Patience",
        "type": "range",
        "default": 1,
        "min": 0,
        "max": 4,
        "step": 1,
        "unit": "rounds",
        "description": "Stop after this many consecutive rounds without an accepted improvement. 0 stops at the first rejection.",
    },
    # ------------------------------------------------------------------ interface
    {
        "group": "interface",
        "key": "interface.tooltip_delay",
        "label": "Tooltip delay",
        "type": "range",
        "default": 3000,
        "min": 500,
        "max": 6000,
        "step": 250,
        "unit": "ms",
        "description": "How long the pointer must rest on a setting before its explanation appears. You are reading one right now. Keyboard focus uses a shorter delay for accessibility.",
    },
    {
        "group": "interface",
        "key": "interface.theme",
        "label": "Theme",
        "type": "select",
        "default": "light",
        "options": [
            {"value": "dark", "label": "Dark"},
            {"value": "light", "label": "Light"},
            {"value": "system", "label": "Follow system"},
        ],
        "description": "Dark is the default studio palette; light is a paper-like workspace; system follows your OS appearance.",
    },
    {
        "group": "interface",
        "key": "interface.density",
        "label": "Layout density",
        "type": "select",
        "default": "comfortable",
        "options": [
            {"value": "comfortable", "label": "Comfortable"},
            {"value": "compact", "label": "Compact"},
        ],
        "description": "Compact tightens tables, cards and the sidebar so more fits on screen.",
    },
    {
        "group": "interface",
        "key": "interface.reduce_motion",
        "label": "Reduce motion",
        "type": "toggle",
        "default": False,
        "description": "Turns off gauge sweeps, page transitions and chart draw-in animations. Your OS reduced-motion preference is respected automatically.",
    },
    {
        "group": "interface",
        "key": "interface.editor_font_size",
        "label": "Editor font size",
        "type": "range",
        "default": 16,
        "min": 12,
        "max": 22,
        "step": 1,
        "unit": "px",
        "description": "Base size for the writing and result editors.",
    },
    {
        "group": "interface",
        "key": "interface.autosave_history",
        "label": "Autosave runs",
        "type": "toggle",
        "default": True,
        "description": "Store every completed run in your local history database so you can restore or export it later.",
    },
    # ------------------------------------------------------------------ models
    {
        "group": "models",
        "key": "models.gpu_mode",
        "label": "GPU allocation",
        "type": "select",
        "default": "dedicated",
        "options": [
            {"value": "dedicated", "label": "One model per T4"},
            {"value": "split", "label": "Shard humanizer across both"},
        ],
        "description": "Dedicated puts the generator on GPU 0 and the discriminator on GPU 1. Split shards the 12B humanizer across both T4s and keeps the detector on GPU 1 (or CPU).",
        "restart_required": True,
    },
    {
        "group": "models",
        "key": "models.allow_download",
        "label": "Allow in-app downloads",
        "type": "toggle",
        "default": False,
        "description": "Lets the Models page fetch weights from Hugging Face while the server runs. Off by default; ./run.sh --download-models is the recommended path.",
    },
    {
        "group": "models",
        "key": "models.humanizer_repo",
        "label": "Humanizer checkpoint",
        "type": "text",
        "default": "mistralai/Mistral-Nemo-Instruct-2407",
        "description": "Hugging Face repository for the 12B generator. Change it to use a fine-tuned humanizer checkpoint without editing code.",
        "restart_required": True,
        "advanced": True,
    },
    {
        "group": "models",
        "key": "models.detector_repo",
        "label": "Detector checkpoint",
        "type": "text",
        "default": "desklib/ai-text-detector-v1.01",
        "description": "Hugging Face repository for the discriminator classifier. Any sequence-classification AI detector with an AI/human label map works.",
        "restart_required": True,
        "advanced": True,
    },
]

# These old display-only fields never configured the actual model loader.
# Configuration now has one source of truth: Models & GPUs / model-overrides.
SCHEMA = [f for f in SCHEMA if f["key"] not in {"models.humanizer_repo", "models.detector_repo"}]
FIELDS: dict[str, dict] = {f["key"]: f for f in SCHEMA}
GROUPS: list[dict] = [
    {"id": "generation", "label": "Generation", "icon": "wand", "description": "How the rewriter builds sentences."},
    {"id": "detection", "label": "Detection", "icon": "scan", "description": "How AI probability and spans are computed."},
    {"id": "gan", "label": "Adversarial loop", "icon": "swords", "description": "Stopping rules and guards for the GAN search."},
    {"id": "interface", "label": "Interface", "icon": "sliders", "description": "Look, feel and interaction timing."},
    {"id": "models", "label": "Models & hardware", "icon": "cpu", "description": "Checkpoints and dual-GPU placement."},
]


def defaults() -> dict[str, Any]:
    return {f["key"]: f["default"] for f in SCHEMA}


def _load_file() -> dict[str, Any]:
    path: Path = settings.settings_file
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("values", data) if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def get_values() -> dict[str, Any]:
    with _LOCK:
        values = defaults()
        values.update({k: v for k, v in _load_file().items() if k in FIELDS})
        return values


def get_value(key: str, fallback: Any = None) -> Any:
    return get_values().get(key, FIELDS.get(key, {}).get("default", fallback))


def _validate(key: str, value: Any) -> Any:
    field = FIELDS[key]
    kind = field["type"]
    if kind == "toggle":
        if not isinstance(value, bool):
            raise ValueError(f"{key} expects a boolean")
        return value
    if kind == "range":
        num = float(value)
        lo, hi = field.get("min", 0), field.get("max", 1)
        if not lo <= num <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        return int(num) if float(num).is_integer() and field.get("step", 1) >= 1 else num
    if kind == "number":
        num = int(value)
        lo, hi = field.get("min", 0), field.get("max", 10**9)
        if not lo <= num <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        return num
    if kind == "select":
        allowed = {o["value"] for o in field.get("options", [])}
        if value not in allowed:
            raise ValueError(f"{key} must be one of {sorted(allowed)}")
        return value
    if kind == "text":
        text = str(value).strip()
        if len(text) > 300:
            raise ValueError(f"{key} is too long")
        return text
    return value


def update_values(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Expected a non-empty object of setting values")
    unknown = [k for k in payload if k not in FIELDS]
    if unknown:
        raise ValueError(f"Unknown setting(s): {', '.join(unknown)}")
    with _LOCK:
        current = get_values()
        for key, value in payload.items():
            current[key] = _validate(key, value)
        _write(current)
        return current


def reset_values(keys: list[str] | None = None) -> dict[str, Any]:
    with _LOCK:
        if keys:
            current = get_values()
            for key in keys:
                if key in FIELDS:
                    current[key] = FIELDS[key]["default"]
        else:
            current = defaults()
        _write(current)
        return current


def _write(values: dict[str, Any]) -> None:
    settings.ensure_dirs()
    path = settings.settings_file
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"values": values, "updated_at": time.time()}, indent=2), encoding="utf-8"
    )
    tmp.replace(path)


def schema_payload() -> dict:
    return {"groups": GROUPS, "fields": SCHEMA, "values": get_values()}
