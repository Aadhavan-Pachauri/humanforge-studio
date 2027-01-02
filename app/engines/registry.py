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
        self.name = self._external.name if self._external else ("Specialised humanizer" if mode in {"real", "auto"} else "Explicit demo (not a trained humanizer)")
        self.used_engine = self.name

    def _real_engine(self):
        if self._real is None:
            from app.engines.selective import SelectiveHumanizer
            self._real = SelectiveHumanizer()
        return self._real

    def humanize(self, text, options, *, feedback=None, round_index=1, progress=None):
        if self._external:
            self.used_engine = self._external.name
            return self._external.humanize(text, options, feedback=feedback, round_index=round_index, progress=progress)
        if self.mode == "mock":
            self.used_engine = self._mock.name
            return self._mock.humanize(text, options, feedback=feedback, round_index=round_index, progress=progress)
        engine = self._real_engine()
        self.used_engine = engine.name
        self.name = engine.name
        return engine.humanize(text, options, feedback=feedback, round_index=round_index, progress=progress)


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
        self.used_engine = self._real.name
        return self._real.detect(text, sensitivity)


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
    if spec.spec.get("backend") == "seq2seq":
        # seq2seq models need torch/transformers, not llama.cpp
        return manager.downloaded_path(spec) is not None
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
    if engine_mode() != "mock":
        raise ModelNotReady("Grammar model is not ready.", "Download and Load the grammar model in Models & GPUs; no rule-based substitute was used.")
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
    if engine_mode() != "mock":
        raise ModelNotReady("Summarizer model is not ready.", "Download and Load the summarizer model in Models & GPUs.")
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
    if engine_mode() != "mock":
        raise ModelNotReady("Writer model is not ready.", "Download and Load the writer model in Models & GPUs.")
    result.setdefault("engine", "local-draft")
    return result


def paraphrase_smart(text: str, mode: str = "standard", strength: int | None = None, seed: int = 7, custom_instruction: str = "") -> dict:
    """Paraphrasing is a separate, substantial rewrite; never borrow the humanizer."""
    import difflib

    from app.core.chunking import chunk_text
    from app.engines import suite
    from app.engines.prompts import PARAPHRASE_SYSTEM

    if engine_mode() == "mock":
        return {**suite.paraphrase_local(text, mode, strength, seed), "engine": "Explicit local demo, not neural paraphrasing"}
    cfg = suite.MODES.get(mode, suite.MODES["standard"])
    if mode == "custom" and not custom_instruction.strip():
        raise ValueError("Describe the custom paraphrasing style first.")
    spec = manager.get_spec("paraphraser")
    outputs = []
    for chunk in chunk_text(text, max_chars=5000):
        messages = [
            {"role": "system", "content": PARAPHRASE_SYSTEM},
            {"role": "user", "content": f"Mode: {mode}. {cfg['desc']}\nRewrite strength: {strength if strength is not None else cfg['strength']}/100.\n" + (f"Custom style: {custom_instruction}\n" if mode == "custom" else "") + f"\nPASSAGE:\n{chunk.text}"},
        ]
        if spec.spec.get("backend") == "llama-cpp" or os.environ.get("HUMANFORGE_PARAPHRASER_URL"):
            from app.engines.bonsai import BonsaiEngine
            engine = _neural("paraphrasing-runtime", lambda: BonsaiEngine("paraphraser"))
            rewritten = engine.chat(messages, max_tokens=2048, temperature=cfg["temperature"])
        else:
            from app.engines.neural_common import generate_chat, load_causal_lm
            handle = _neural("paraphrasing-transformers", lambda: load_causal_lm("paraphraser", gpu_index=0))
            rewritten = generate_chat(handle, messages, max_new_tokens=2048, temperature=cfg["temperature"])
        source = text[chunk.start:chunk.end]
        outputs.append(source[:len(source)-len(source.lstrip())] + rewritten.strip() + source[len(source.rstrip()):])
    output = "".join(outputs)
    changed = 1 - difflib.SequenceMatcher(None, text.split(), output.split(), autojunk=False).ratio()
    return {"output": output, "mode": mode, "mode_label": cfg["label"],
            "strength": cfg["strength"] if strength is None else strength,
            "changed_fraction": round(changed, 4), "engine": f"paraphraser: {spec.repo}",
            "stats": {"input_words": len(text.split()), "output_words": len(output.split())}}


def translate_smart(text: str, source: str = "en", target: str = "es") -> dict:
    from app.engines import suite

    if _neural_ready("writer") or os.environ.get("HUMANFORGE_TRANSLATOR_URL"):
        try:
            from app.engines.bonsai import BonsaiEngine

            return _neural("translator", lambda: BonsaiEngine("translator")).translate(text, source, target)
        except Exception as exc:
            if engine_mode() == "real" or os.environ.get("HUMANFORGE_TRANSLATOR_URL"):
                raise ModelNotReady(f"Translator model failed: {exc}", "Check the translator model server.") from exc
    if engine_mode() != "mock":
        raise ModelNotReady("The translation model is unavailable.", "Configure a translation endpoint or download the Bonsai writer runtime. No dictionary substitution was presented as a translation.")
    return {**suite.translate_local(text, source, target), "engine": "Explicit dictionary demo"}


def model_readiness() -> dict:
    from app.engines.open4b import find_gguf

    def _downloaded(key: str) -> bool:
        try:
            return manager.downloaded_path(manager.get_spec(key)) is not None
        except KeyError:
            return False

    statuses = manager.model_status()
    by_key = {row["key"]: row for row in statuses}
    return {
        "mode": engine_mode(),
        "humanizer_downloaded": bool(by_key.get("humanizer", {}).get("downloaded")),
        "flan_t5_base_style_downloaded": _downloaded("flan-t5-base-style-humanizer"),
        "stack2_downloaded": _downloaded("stack2-humanizer"),
        "flan_t5_base_focus_downloaded": _downloaded("flan-t5-base-focus-humanizer"),
        "flan_t5_base_gan_downloaded": _downloaded("flan-t5-base-gan-humanizer"),
        "flan_t5_base_remote_downloaded": _downloaded("flan-t5-base-remote-humanizer"),
        "flan_t5_base_cc_downloaded": _downloaded("flan-t5-base-cc-humanizer"),
        "flan_t5_base_ft_downloaded": _downloaded("flan-t5-base-ft-humanizer"),
        "rnn_humanizer_downloaded": (
            app_settings.data_dir / "finetuned/rnn-humanizer-t5-base/rnn_refiner.pt"
        ).is_file(),
        "flan_t5_base_downloaded": _downloaded("flan-t5-base-humanizer"),
        "textsight_t5_base_downloaded": _downloaded("t5-base-humanizer"),
        "t5_small_downloaded": _downloaded("t5-humanizer"),
        "bart_downloaded": _downloaded("bart-humanizer"),
        "open4b_downloaded": find_gguf() is not None,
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
