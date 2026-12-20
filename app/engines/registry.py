"""Engine selection: real neural models when ready, local engines otherwise."""

from __future__ import annotations

import os

from app.config import settings as app_settings
from app.core import settings_store
from app.engines.base import DetectorEngine, HumanizerEngine, ModelNotReady
from app.engines.detector import ClassifierDetector, LLMJudgeDetector
from app.engines.gan import GanOrchestrator
from app.engines.humanizer import NeuralHumanizer
from app.engines.mock import HeuristicDetector, HeuristicHumanizer
from app.models import manager


class LazyHumanizer(HumanizerEngine):
    def __init__(self, mode: str):
        self.mode = mode
        self._real: NeuralHumanizer | None = None
        self._mock = HeuristicHumanizer()
        self.name = "12B-Q4 humanizer" if mode in {"real", "auto"} else "Local demo humanizer"
        self.used_engine = self.name

    def _real_engine(self) -> NeuralHumanizer:
        if self._real is None:
            self._real = NeuralHumanizer()
        return self._real

    def humanize(self, text, options, *, feedback=None, round_index=1, progress=None):
        if self.mode == "mock":
            self.used_engine = self._mock.name
            return self._mock.humanize(text, options, feedback=feedback, round_index=round_index, progress=progress)
        try:
            self.used_engine = "12B-Q4 humanizer"
            return self._real_engine().humanize(text, options, feedback=feedback, round_index=round_index, progress=progress)
        except ModelNotReady:
            if self.mode == "real":
                raise
            self.used_engine = self._mock.name
            return self._mock.humanize(text, options, feedback=feedback, round_index=round_index, progress=progress)


class LazyDetector(DetectorEngine):
    def __init__(self, mode: str):
        self.mode = mode
        self._mock = HeuristicDetector()
        self._backend = str(settings_store.get_value("detection.backend", "classifier"))
        self._real = LLMJudgeDetector() if self._backend == "llm" else ClassifierDetector()
        self.name = self._real.name if self.mode in {"real", "auto"} else "Local demo detector"
        self.used_engine = self.name

    def detect(self, text: str, sensitivity: float = 0.5):
        if self.mode == "mock":
            self.used_engine = self._mock.name
            return self._mock.detect(text, sensitivity)
        try:
            self.used_engine = self._real.name
            return self._real.detect(text, sensitivity)
        except ModelNotReady:
            if self.mode == "real":
                raise
            self.used_engine = self._mock.name
            return self._mock.detect(text, sensitivity)


def engine_mode() -> str:
    return os.environ.get("HUMANFORGE_ENGINE") or app_settings.engine_mode


def build_engines() -> tuple[LazyHumanizer, LazyDetector, GanOrchestrator]:
    humanizer = LazyHumanizer(engine_mode())
    detector = LazyDetector(engine_mode())
    return humanizer, detector, GanOrchestrator(humanizer, detector)


def build_detector_engine() -> LazyDetector:
    return LazyDetector(engine_mode())


def model_readiness() -> dict:
    statuses = manager.model_status()
    by_key = {row["key"]: row for row in statuses}
    return {
        "mode": engine_mode(),
        "humanizer_downloaded": bool(by_key.get("humanizer", {}).get("downloaded")),
        "detector_downloaded": bool(by_key.get("detector", {}).get("downloaded")),
        "detector_backend": by_key.get("detector", {}).get("backend"),
        "llm_judge_downloaded": bool(by_key.get("detector.llm_judge", {}).get("downloaded")),
    }
