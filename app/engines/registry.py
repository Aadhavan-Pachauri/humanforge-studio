"""Engine selection: real neural models when ready, local engines otherwise."""

from __future__ import annotations

import os

from app.config import settings as app_settings
from app.core import settings_store
from app.engines.base import DetectorEngine, HumanizerEngine, ModelNotReady
from app.engines.compatible import CompatibleHumanizer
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
        url = os.environ.get("HUMANFORGE_HUMANIZER_URL", "").strip()
        self._external = CompatibleHumanizer(url, os.environ.get("HUMANFORGE_HUMANIZER_MODEL", "local-model")) if url else None
        self.name = self._external.name if self._external else ("12B-Q4 humanizer" if mode in {"real", "auto"} else "Local demo humanizer")
        self.used_engine = self.name

    def _real_engine(self) -> NeuralHumanizer:
        if self._real is None:
            self._real = NeuralHumanizer()
        return self._real

    def humanize(self, text, options, *, feedback=None, round_index=1, progress=None):
        if self._external:
            self.used_engine = self._external.name
            return self._external.humanize(text, options, feedback=feedback, round_index=round_index, progress=progress)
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


# ---------------------------------------------------------------------------
# Per-tool dedicated models: neural when downloaded, local engine otherwise.
# ---------------------------------------------------------------------------

_NEURAL_CACHE: dict = {}


def _neural(cls_name: str, cls):
    if cls_name not in _NEURAL_CACHE:
        _NEURAL_CACHE[cls_name] = cls()
    return _NEURAL_CACHE[cls_name]


def _neural_ready(key: str) -> bool:
    if os.environ.get(f"HUMANFORGE_{key.upper()}_URL") or os.environ.get("HUMANFORGE_LLAMA_SERVER_URL"):
        return True
    if engine_mode() == "mock":
        return False
    try:
        spec = manager.get_spec(key)
    except KeyError:
        return False
    return manager.is_downloaded(spec.repo)


def grammar_smart(text: str) -> dict:
    from app.engines import suite

    if _neural_ready("grammar"):
        try:
            from app.engines.suite_neural import NeuralGrammar

            return _neural("grammar", NeuralGrammar).check(text)
        except Exception as exc:
            if engine_mode() == "real" or os.environ.get("HUMANFORGE_GRAMMAR_URL"):
                raise ModelNotReady(f"Grammar model failed: {exc}", "Check the grammar model server.") from exc
    result = suite.grammar_check(text)
    result.setdefault("engine", "local-grammar")
    return result


def summarize_smart(text: str, level: str = "medium") -> dict:
    from app.engines import suite

    if _neural_ready("summarizer"):
        try:
            from app.engines.suite_neural import NeuralSummarizer

            return _neural("summarizer", NeuralSummarizer).summarize(text, level)
        except Exception as exc:
            if engine_mode() == "real" or os.environ.get("HUMANFORGE_SUMMARIZER_URL"):
                raise ModelNotReady(f"Summarizer model failed: {exc}", "Check the summarizer model server.") from exc
    result = suite.summarize_text(text, level)
    result.setdefault("engine", "local-extractive")
    return result


def writer_smart(topic: str, tone: str = "natural", length: str = "medium", seed: int = 7) -> dict:
    from app.engines import suite

    if _neural_ready("writer"):
        try:
            from app.engines.suite_neural import NeuralWriter

            result = _neural("writer", NeuralWriter).write(topic, tone, length, seed)
            result.setdefault("engine", "Bonsai 8B writer")
            return result
        except Exception as exc:
            if engine_mode() == "real" or os.environ.get("HUMANFORGE_WRITER_URL"):
                raise ModelNotReady(f"Writer model failed: {exc}", "Check the writer model server.") from exc
    result = suite.write_article(topic, tone, length, seed)
    result.setdefault("engine", "local-draft")
    return result


def paraphrase_smart(text: str, mode: str = "standard", strength: int | None = None, seed: int = 7) -> dict:
    """12B neural paraphrase when the humanizer is downloaded; local otherwise."""
    from app.core.chunking import chunk_text, join_chunks
    from app.engines import suite
    from app.schemas import HumanizeOptions

    if os.environ.get("HUMANFORGE_HUMANIZER_URL"):
        cfg = suite.MODES.get(mode, suite.MODES["standard"])
        options = HumanizeOptions(strength=cfg["strength"] if strength is None else strength, seed=seed)
        external = _neural("configured_humanizer", lambda: LazyHumanizer(engine_mode()))
        output = external.humanize(text, options)
        return {"output": output, "mode": mode, "mode_label": cfg["label"],
                "strength": options.strength, "word_change_estimate": len(set(text.split()) ^ set(output.split())),
                "stats": {"input_words": len(text.split()), "output_words": len(output.split())},
                "engine": external.used_engine}
    if _neural_ready("humanizer") and engine_mode() != "mock":
        try:
            from app.engines.humanizer import NeuralHumanizer

            cfg = suite.MODES.get(mode, suite.MODES["standard"])
            options = HumanizeOptions(
                tone="natural",
                strength=cfg["strength"] if strength is None else strength,
                readability="formal" if mode == "formal" else "simple" if mode == "simple" else "keep",
                temperature=cfg["temperature"],
                seed=seed,
            )
            humanizer = _neural("humanizer12", NeuralHumanizer)
            chunks = chunk_text(text, max_chars=6000)
            outputs: list[str] = []
            for chunk in chunks:
                rewritten = humanizer.humanize(chunk.text, options)
                outputs.append(suite.cleanup_spacing(rewritten))
            output = suite.cleanup_spacing(join_chunks(outputs))
            if mode == "shorten":
                output = suite.cleanup_spacing(suite._shorten(output))  # noqa: SLF001
            return {
                "output": output,
                "mode": mode,
                "mode_label": cfg["label"],
                "strength": options.strength,
                "word_change_estimate": len(set(text.lower().split()) ^ set(output.lower().split())),
                "stats": {"input_words": len(text.split()), "output_words": len(output.split())},
                "engine": "12B-Q4 humanizer",
            }
        except Exception:
            pass
    return suite.paraphrase_local(text, mode, strength, seed)


def translate_smart(text: str, source: str = "en", target: str = "es") -> dict:
    from app.engines import suite

    if _neural_ready("writer") or os.environ.get("HUMANFORGE_TRANSLATOR_URL"):
        try:
            from app.engines.bonsai import BonsaiEngine

            return _neural("translator", lambda: BonsaiEngine("translator")).translate(text, source, target)
        except Exception as exc:
            if engine_mode() == "real" or os.environ.get("HUMANFORGE_TRANSLATOR_URL"):
                raise ModelNotReady(f"Translator model failed: {exc}", "Check the translator model server.") from exc
    return suite.translate_local(text, source, target)


def model_readiness() -> dict:
    statuses = manager.model_status()
    by_key = {row["key"]: row for row in statuses}
    return {
        "mode": engine_mode(),
        "humanizer_downloaded": bool(by_key.get("humanizer", {}).get("downloaded")),
        "custom_humanizer": bool(os.environ.get("HUMANFORGE_HUMANIZER_URL")),
        "detector_downloaded": bool(by_key.get("detector", {}).get("downloaded")),
        "detector_backend": by_key.get("detector", {}).get("backend"),
        "llm_judge_downloaded": bool(by_key.get("detector.llm_judge", {}).get("downloaded")),
        "tools": {
            key: {
                "downloaded": bool(by_key.get(key, {}).get("downloaded")),
                "repo": by_key.get(key, {}).get("repo"),
            }
            for key in ("grammar", "summarizer", "writer", "bonsai")
        },
    }
