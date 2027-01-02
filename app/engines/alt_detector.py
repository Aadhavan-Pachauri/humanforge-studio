"""Optional independent detector used to rerank Humanizer Stack candidates.

The local e5-small detector was fine-tuned on our own humanized data; on
held-out rows an independent ChatGPT-detector showed our T5 outputs becoming
*more* ChatGPT-like even when the local detector dropped. To avoid optimising
against a single self-trained critic, the Stack can also score candidates with
`Hello-SimpleAI/chatgpt-detector-roberta` (RoBERTa-base, 125M, cached under
data/models). It is lazy-loaded, CPU-only, and silently skipped when the
snapshot is absent (existing tests and fresh installs keep working).
"""

from __future__ import annotations

import glob
import threading
from pathlib import Path

from app.config import BASE_DIR

REPO_DIR = "models--Hello-SimpleAI--chatgpt-detector-roberta"


def _snapshot() -> Path | None:
    snaps = sorted(glob.glob(str(BASE_DIR / "data/models" / REPO_DIR / "snapshots" / "*")))
    for snap in reversed(snaps):
        p = Path(snap)
        if (p / "config.json").is_file() and ((p / "pytorch_model.bin").is_file() or (p / "model.safetensors").is_file()):
            return p
    return None


class AltDetector:
    """Lazy CPU scorer: probability that text is ChatGPT-generated."""

    _instance: AltDetector | None = None
    _instance_lock = threading.Lock()

    @classmethod
    def shared(cls) -> AltDetector | None:
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    try:
                        cls._instance = cls()
                    except Exception:  # noqa: BLE001
                        return None
        return cls._instance

    def __init__(self):
        self._path = _snapshot()
        if self._path is None:
            raise FileNotFoundError("chatgpt-detector-roberta snapshot not found")
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._ai_idx = 1
        self._torch = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(self._path))
            model = AutoModelForSequenceClassification.from_pretrained(str(self._path)).eval()
            id2label = {int(k): str(v) for k, v in (model.config.id2label or {}).items()}
            for idx, label in id2label.items():
                if "chatgpt" in label.lower() or "fake" in label.lower() or "ai" in label.lower():
                    self._ai_idx = idx
                    break
            self._tokenizer = tokenizer
            self._model = model
            self._torch = torch

    def score(self, text: str) -> float:
        self._ensure_loaded()
        with self._torch.inference_mode():
            enc = self._tokenizer(
                [str(text or "")], padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            logits = self._model(**enc).logits.float()
            prob = self._torch.softmax(logits, dim=-1)[0, self._ai_idx]
            return float(prob)
