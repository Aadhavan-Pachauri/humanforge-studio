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

from app.core import settings_store
from app.core.chunking import chunk_text, split_sentences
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
    name = "DeBERTa AI detector"

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._ai_idx = 1
        self._labels: dict = {}
        self._lock = threading.Lock()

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
            path = snapshot_path("detector")
            self._tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                str(path), low_cpu_mem_usage=True
            )
            from .neural_common import gpu_mode

            gpu = 1 if (gpu_mode() == "dedicated" and torch.cuda.device_count() >= 2) else 0
            self._device = pick_device(gpu)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self._model.to(self._device, dtype=dtype).eval()
            id2label = dict(getattr(self._model.config, "id2label", {}) or {})
            self._labels = {str(k): str(v) for k, v in id2label.items()}
            self._ai_idx = _ai_label_index({int(k): v for k, v in id2label.items()})
            self.name = f"DeBERTa detector ({self._labels.get(str(self._ai_idx), self._ai_idx)})"

    def detect(self, text: str, sensitivity: float = 0.5) -> Detection:
        self._load()
        torch = require_torch()
        started = time.perf_counter()
        window = int(settings_store.get_value("detection.window_tokens", 512))
        stride = int(settings_store.get_value("detection.stride", 128))
        enc = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=window,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )
        offsets = enc.pop("offset_mapping").tolist()
        enc.pop("overflow_to_sample_mapping", None)
        char_scores = [0.0] * len(text)
        window_scores: list[float] = []
        with torch.inference_mode():
            for i in range(0, enc["input_ids"].shape[0], 4):
                batch = {
                    k: v[i: i + 4].to(self._device) for k, v in enc.items()
                }
                logits = self._model(**batch).logits.float()
                probs = torch.softmax(logits, dim=-1)
                ai_probs = probs[:, self._ai_idx].tolist()
                for row, ai_prob in zip(offsets[i: i + 4], ai_probs, strict=False):
                    window_scores.append(float(ai_prob))
                    for (s, e) in row:
                        if e > s:
                            for pos in range(int(s), min(int(e), len(text))):
                                if ai_prob > char_scores[pos]:
                                    char_scores[pos] = float(ai_prob)
        sentences: list[dict] = []
        for s, e in split_sentences(text):
            raw = text[s:e].strip()
            if not raw:
                continue
            vals = [char_scores[p] for p in range(s, e) if char_scores[p] > 0]
            score = sum(vals) / len(vals) if vals else (
                sum(window_scores) / len(window_scores) if window_scores else 0.0
            )
            sentences.append({"start": s, "end": e, "score": round(score, 4), "text": raw})
        threshold = max(0.05, min(0.95, 0.55 - (sensitivity - 0.5) * 0.3))
        overall = _overall_from_sentences(
            sentences, fallback=sum(window_scores) / len(window_scores) if window_scores else 0.0
        )
        return Detection(
            overall=round(overall, 4),
            spans=_merge_spans(sentences, threshold),
            sentences=sentences,
            stats={
                "windows": len(window_scores),
                "tokens": int(enc["input_ids"].numel() / max(1, enc["input_ids"].shape[0]) * len(window_scores)),
                "span_threshold": round(threshold, 3),
                "labels": self._labels,
                "ai_label_index": self._ai_idx,
                "window_tokens": window,
                "stride": stride,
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
