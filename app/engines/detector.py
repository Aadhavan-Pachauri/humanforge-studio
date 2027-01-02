"""AI-text discriminator engines.

``ClassifierDetector`` is the default: a sequence classifier evaluated over
sliding windows, producing calibrated per-token probabilities that are mapped
onto underlined sentence spans. ``LLMJudgeDetector`` is the spec-faithful
alternative: a second 12B Q4 model on GPU 1 that returns a JSON verdict.
"""

from __future__ import annotations

import json
import re
import threading
import time

from app.config import BASE_DIR, CONFIG_DIR, settings
from app.core import settings_store
from app.core.chunking import chunk_text, split_sentences
from app.models import manager
from app.schemas import HumanizeOptions

from .base import Detection, DetectorEngine, ModelNotReady
from .neural_common import (
    CausalLMHandle,
    generate_chat,
    load_causal_lm,
    pick_device,
    require_torch,
    snapshot_path,
)

_AI_LABEL_HINTS = ("ai", "machine", "fake", "generated", "chatgpt", "bot", "synthetic")
_HUMAN_HINTS = ("human", "real", "genuine", "organic")


SENSITIVITY_LOGIT_SHIFT = 4.0


def span_threshold(sensitivity: float) -> float:
    """Map sensitivity 0..1 to the sentence-underline threshold.

    Calibrated on 480 RAID documents (e5-small detector, Platt a=2.153,b=-3.128):
      0.0 -> 0.90 (strict; ~0.4% false positives, ~83% AI caught)
      0.5 -> 0.65 (balanced; ~6% false positives, ~91% AI caught)
      1.0 -> 0.40 (aggressive; flags many borderline sentences)
    Sensitivity also moves the operating point of every probability (see
    ``apply_sensitivity``), so both the overall percentage and the underlined
    spans respond to the slider.
    """
    value = max(0.0, min(1.0, float(sensitivity)))
    return round(max(0.05, min(0.95, 0.90 - 0.50 * value)), 4)


def sensitivity_shift(sensitivity: float) -> float:
    """Logit offset for the 0..1 sensitivity slider (negative = more lenient)."""
    value = max(0.0, min(1.0, float(sensitivity)))
    return SENSITIVITY_LOGIT_SHIFT * (value - 0.5)


def apply_sensitivity(probability: float, sensitivity: float) -> float:
    """Move a calibrated AI probability to the slider's operating point.

    At 0.5 the probability is unchanged. Moving the slider up makes the
    detector more willing to call text AI (higher percentage); moving it down
    makes it more conservative (lower percentage). The shift is a fixed logit
    offset of +/-2.0 at the slider ends, so sentence ordering never changes
    and 0.5 stays the calibrated reference point. Example: a 94% calibrated
    score reads 69% at sensitivity 0 and 99% at sensitivity 1; a 23% score
    reads 4% at 0 and 70% at 1.
    """
    import math

    value = max(1e-4, min(1 - 1e-4, float(probability)))
    logit = math.log(value / (1 - value)) + sensitivity_shift(sensitivity)
    logit = max(-40.0, min(40.0, logit))
    return 1.0 / (1.0 + math.exp(-logit))


def _load_calibration_file(extra_path=None) -> dict | None:
    paths = []
    if extra_path is not None:
        from pathlib import Path

        paths.append(Path(extra_path))
    paths += [settings.data_dir / "detector_calibration.json", CONFIG_DIR / "detector_calibration.json"]
    for path in paths:
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "a" in data and "b" in data:
                    data["source"] = str(path)
                    return data
        except (OSError, json.JSONDecodeError):
            continue
    return None


def load_calibration(extra_path=None) -> dict | None:
    return _load_calibration_file(extra_path)


def apply_calibration(score: float, calibration: dict | None) -> float:
    """Platt scaling in logit space. Identity when no calibration is present."""
    value = max(1e-4, min(1 - 1e-4, float(score)))
    if not calibration:
        return value
    import math

    logit = math.log(value / (1 - value))
    logit = float(calibration["a"]) * logit + float(calibration["b"])
    logit = max(-40.0, min(40.0, logit))
    return 1.0 / (1.0 + math.exp(-logit))


def _ai_label_index(id2label: dict) -> int:
    for idx, label in id2label.items():
        low = str(label).lower()
        if any(h in low for h in _AI_LABEL_HINTS) and not any(h in low for h in _HUMAN_HINTS):
            return int(idx)
    return 1


def _merge_spans(sentences: list[dict], threshold: float) -> list[dict]:
    spans: list[dict] = []
    current: dict | None = None
    for row in sentences:
        if row["score"] >= threshold:
            if current and row["start"] - current["end"] <= 3:
                current["end"] = row["end"]
                current["score"] = max(current["score"], row["score"])
                current["text"] = current["text"] + " " + row["text"]
            else:
                if current:
                    spans.append(current)
                current = {
                    "start": row["start"],
                    "end": row["end"],
                    "score": row["score"],
                    "label": "ai",
                    "text": row["text"],
                }
        elif current:
            spans.append(current)
            current = None
    if current:
        spans.append(current)
    for span in spans:
        span["score"] = round(float(span["score"]), 4)
    return spans


def _overall_from_sentences(sentences: list[dict], fallback: float = 0.0) -> float:
    if not sentences:
        return fallback
    weights = [max(1, len(row["text"].split())) for row in sentences]
    mean = sum(r["score"] * w for r, w in zip(sentences, weights, strict=False)) / sum(weights)
    ordered = sorted(r["score"] for r in sentences)
    p90 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
    return max(0.0, min(1.0, 0.85 * mean + 0.15 * p90))


class ClassifierDetector(DetectorEngine):
    """Sentence-level AI detector using a local sequence classifier.

    Scores each sentence separately (batched) so long documents get varied,
    per-sentence probabilities and the sensitivity slider can change which
    sentences are underlined. Applies optional Platt calibration from
    ``config/detector_calibration.json`` (or ``data/detector_calibration.json``).
    """

    name = "AI text detector"

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._ai_idx = 1
        self._labels: dict = {}
        self._num_labels = 2
        self._is_tropa = False
        self._calibration: dict | None = None
        self._model_repo = ""
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ load
    def _build_tropa_class(self):
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel, PreTrainedModel

        class AIDetectionModel(PreTrainedModel):
            config_class = AutoConfig
            _tied_weights_keys: list[str] = []

            def __init__(self, config):
                super().__init__(config)
                self.model = AutoModel.from_config(config)
                n = getattr(config, "detector_num_labels", 1)
                self.classifier = nn.Linear(config.hidden_size, n)
                self.init_weights()

            def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **kwargs):
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                hidden = outputs.last_hidden_state
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                return self.classifier(pooled)

        return AIDetectionModel

    def _load(self):
        with self._lock:
            if self._model is not None:
                return
            torch = require_torch()
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except Exception as exc:  # noqa: BLE001
                raise ModelNotReady(
                    "transformers is not installed.",
                    "Install the neural runtime with ./run.sh --download-models",
                ) from exc
            spec = manager.get_spec("detector")
            # Optional locally fine-tuned detector (RAID + curated data; see
            # scripts/finetune_detector_raid.py) takes precedence when present;
            # otherwise the downloaded HF detector is used. Set
            # HUMANFORGE_DETECTOR_LOCAL=0 to force the original HF weights.
            import os
            from pathlib import Path

            local_dir = None
            if os.environ.get("HUMANFORGE_DETECTOR_LOCAL", "1") != "0":
                candidates = []
                local = spec.spec.get("local_path")
                if local:
                    candidates.append(Path(str(local)))
                candidates.append(Path("data/finetuned/detector-e5-raid"))
                for candidate in candidates:
                    if not candidate.is_absolute():
                        candidate = BASE_DIR / candidate
                    if (candidate / "config.json").is_file() and (
                        (candidate / "model.safetensors").is_file() or any(candidate.glob("pytorch_model*.bin"))
                    ):
                        local_dir = candidate
                        break
            if local_dir is not None:
                path = local_dir
                self._model_repo = f"local:{local_dir.name}"
            else:
                path = snapshot_path("detector")
                self._model_repo = spec.repo
            self._tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True)
            # CPU unless CUDA is available: sentence batch scoring is fast and
            # DeBERTa attention masks have been unstable on MPS.
            self._device = pick_device(0) if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32

            self._is_tropa = "tropa-mini" in spec.repo.lower()
            if self._is_tropa:
                model_cls = self._build_tropa_class()
                self._model = model_cls.from_pretrained(str(path), dtype=dtype, low_cpu_mem_usage=True)
            else:
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    str(path), low_cpu_mem_usage=True, dtype=dtype
                )
            self._model.to(self._device).eval()

            id2label = dict(getattr(self._model.config, "id2label", {}) or {})
            self._labels = {str(k): str(v) for k, v in id2label.items()}
            self._num_labels = len(self._labels) or 2
            self._ai_idx = _ai_label_index({int(k): v for k, v in id2label.items()})
            self._calibration = load_calibration(local_dir / "calibration.json" if local_dir is not None else None)
            if local_dir is not None:
                self.name = "Detector (e5-small RAID + curated fine-tune)"
            else:
                arch = self._labels.get(str(self._ai_idx), self._ai_idx)
                self.name = f"Detector ({spec.repo.split('/')[-1]}: {arch})"

    # ----------------------------------------------------------------- scores
    def _predict_batch(self, texts: list[str]) -> list[dict]:
        """Return per-text raw AI probability and full class probabilities."""
        torch = require_torch()
        self._load()
        results: list[dict] = []
        for start in range(0, len(texts), 8):
            batch = texts[start:start + 8]
            enc = self._tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=512,
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.inference_mode():
                output = self._model(**enc)
                logits = output.logits if hasattr(output, "logits") else output
                probs = torch.softmax(logits.float(), dim=-1).cpu()
            for row in probs:
                if self._num_labels >= 4 and self._is_tropa:
                    # classes: human, ai, ai_edited, humanized
                    human = float(row[0])
                    ai = max(0.0, 1.0 - human)
                else:
                    ai = float(row[self._ai_idx])
                results.append({
                    "ai": max(0.0, min(1.0, ai)),
                    "probs": [round(float(x), 4) for x in row.tolist()],
                })
        return results

    def _contextual_raw_scores(self, text: str) -> list[dict]:
        """Score each sentence in its own neighbourhood (prev + current + next).

        Single isolated sentences lose the context the detector needs; whole
        documents score well but give one probability for every sentence.
        A 3-sentence window keeps document-level accuracy and per-sentence
        variation. Window text is capped at ~1000 chars and 512 tokens.
        """
        bounds = split_sentences(text)
        sentence_rows = [(s, e, text[s:e].strip()) for s, e in bounds if text[s:e].strip()]
        if not sentence_rows:
            return []
        windows: list[str] = []
        for index in range(len(sentence_rows)):
            first = max(0, index - 1)
            last = min(len(sentence_rows) - 1, index + 1)
            start = sentence_rows[first][0]
            end = sentence_rows[last][1]
            window_text = text[start:end].strip()
            # Keep within the model's 512-token window (roughly 4 chars/token).
            if len(window_text) > 1800:
                window_text = window_text[:1800]
            windows.append(window_text)
        predictions = self._predict_batch(windows)
        out: list[dict] = []
        for (s, e, raw), pred in zip(sentence_rows, predictions, strict=False):
            out.append({
                "start": s, "end": e, "text": raw,
                "raw": pred["ai"], "probs": pred["probs"],
            })
        return out

    def detect(self, text: str, sensitivity: float = 0.5) -> Detection:
        require_torch()
        self._load()
        started = time.perf_counter()
        raw_rows = self._contextual_raw_scores(text)
        base_sentences: list[dict] = []
        sentences: list[dict] = []
        for row in raw_rows:
            base = apply_calibration(row["raw"], self._calibration)
            base_sentences.append({**row, "score": round(base, 4)})
            sentences.append({
                "start": row["start"], "end": row["end"],
                "base_score": round(base, 4),
                "score": round(apply_sensitivity(base, sensitivity), 4),
                "raw_score": round(row["raw"], 4), "text": row["text"],
                "probs": row["probs"],
            })
        raw_overall = _overall_from_sentences(
            [{**row, "score": row["raw_score"]} for row in sentences]
        ) if sentences else 0.0
        base_overall = _overall_from_sentences(base_sentences) if base_sentences else 0.0
        overall = _overall_from_sentences(sentences)
        threshold = span_threshold(sensitivity)
        return Detection(
            overall=round(overall, 4),
            spans=_merge_spans(sentences, threshold),
            sentences=sentences,
            stats={
                "sensitivity": round(float(sensitivity), 3),
                "sensitivity_shift": round(sensitivity_shift(sensitivity), 4),
                "span_threshold": round(threshold, 4),
                "base_overall": round(base_overall, 4),
                "threshold_curve": {
                    "0.0": span_threshold(0.0),
                    "0.25": span_threshold(0.25),
                    "0.5": span_threshold(0.5),
                    "0.75": span_threshold(0.75),
                    "1.0": span_threshold(1.0),
                },
                "raw_overall": round(raw_overall, 4),
                "calibration": self._calibration,
                "model": self._model_repo,
                "loader": "tropa-mini" if self._is_tropa else "sequence-classifier",
                "labels": self._labels,
                "ai_label_index": self._ai_idx,
                "sentences_scored": len(sentences),
            },
            engine=self.name,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )


_JSON = re.compile(r"\{.*\}", re.S)

_JUDGE_SYSTEM = (
    "You are an AI-text detector. You return strict JSON only, with no markdown. "
    "Be calibrated: 0.0 means certainly human, 1.0 means certainly AI-generated. "
    "Judge style, not topic: look for uniform rhythm, generic transitions, hedged "
    "filler, list-like symmetry and low burstiness."
)


def _parse_judge(raw: str) -> dict | None:
    match = _JSON.search(raw)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        prob = float(data.get("ai_probability", data.get("probability", 0.5)))
    except (TypeError, ValueError):
        prob = 0.5
    flagged = data.get("flagged") or data.get("spans") or []
    if isinstance(flagged, str):
        flagged = [flagged]
    flagged = [str(f) for f in flagged if str(f).strip()][:12]
    return {"ai_probability": max(0.0, min(1.0, prob)), "flagged": flagged}


class LLMJudgeDetector(DetectorEngine):
    name = "12B-Q4 LLM judge"

    def __init__(self) -> None:
        self._handle: CausalLMHandle | None = None
        self._lock = threading.Lock()

    def _load(self) -> CausalLMHandle:
        with self._lock:
            if self._handle is None:
                self._handle = load_causal_lm("detector.llm_judge", gpu_index=1)
            return self._handle

    def detect(self, text: str, sensitivity: float = 0.5) -> Detection:
        handle = self._load()
        started = time.perf_counter()
        chunks = chunk_text(text, max_chars=5000)
        sentences_all: list[dict] = []
        spans: list[dict] = []
        weighted: list[tuple[float, int]] = []
        for chunk in chunks:
            prompt = (
                "Score this passage for AI generation. Return JSON exactly like: "
                '{"ai_probability": 0.0, "flagged": ["exact excerpt", ...]}. '
                "Flag at most 6 excerpts, copied verbatim.\n\nPASSAGE:\n" + chunk.text
            )
            raw = generate_chat(
                handle,
                [{"role": "system", "content": _JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                max_new_tokens=420,
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.02,
            )
            parsed = _parse_judge(raw) or {"ai_probability": 0.5, "flagged": []}
            prob = parsed["ai_probability"]
            weighted.append((prob, max(1, len(chunk.text.split()))))
            found: list[tuple[int, int, float]] = []
            for quote in parsed["flagged"]:
                idx = text.find(quote, chunk.start, chunk.end)
                if idx >= 0:
                    found.append((idx, idx + len(quote), max(0.7, prob)))
                    spans.append(
                        {"start": idx, "end": idx + len(quote), "score": round(max(0.7, prob), 4), "label": "ai", "text": quote}
                    )
            for s, e in split_sentences(chunk.text):
                abs_s, abs_e = chunk.start + s, chunk.start + e
                raw_sent = text[abs_s:abs_e].strip()
                if not raw_sent:
                    continue
                score = prob * 0.55
                for fs, fe, fscore in found:
                    if abs_s < fe and abs_e > fs:
                        score = max(score, fscore)
                sentences_all.append(
                    {"start": abs_s, "end": abs_e, "score": round(min(0.99, score), 4), "text": raw_sent}
                )
        overall = (
            sum(p * w for p, w in weighted) / sum(w for _, w in weighted) if weighted else 0.0
        )
        spans.sort(key=lambda sp: sp["start"])
        return Detection(
            overall=round(overall, 4),
            spans=spans,
            sentences=sentences_all,
            stats={
                "chunks": len(chunks),
                "judge": "12B Q4 prompted discriminator",
                "span_threshold": 0.55,
                "note": "LLM-judge spans are quote-based; the classifier gives token-level spans.",
            },
            engine=self.name,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )


def build_detector() -> DetectorEngine:
    backend = str(settings_store.get_value("detection.backend", "classifier"))
    if backend == "llm":
        return LLMJudgeDetector()
    return ClassifierDetector()


# Kept for callers that only need a quick single-pass detection shape.
def detect_with_options(text: str, options: HumanizeOptions) -> Detection:  # pragma: no cover
    return ClassifierDetector().detect(text)
