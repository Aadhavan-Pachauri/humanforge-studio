"""Inference engine for the custom RNN-Refiner humanizer architecture.

Architecture (trained by scripts/train_rnn_refiner.py):

    T5 encoder -> BiGRU refiner + voice/strength/temperature controls
               -> gated residual memory -> T5 decoder

The frozen phase-2 SFT T5 supplies the language ability; the small trained RNN
block learns when and how to rewrite encoder memory. At inference the engine
runs a 3-4 round detector-feedback loop (draft -> guards/cadence -> Critic ->
refine), reusing the Humanizer Stack's candidate validation and Critic.
"""

from __future__ import annotations

import json
import os

import torch

from app.config import BASE_DIR
from app.engines.base import ProgressFn
from app.engines.humanizer_stack import HumanizerStack
from app.models.rnn_refiner import (
    VOICE_ID,
    RNNHumanizerModel,
    load_refiner,
    strength_bucket,
)
from app.schemas import HumanizeOptions

RNN_DIR = BASE_DIR / "data" / "finetuned" / "rnn-humanizer-t5-base"
REFINER_FILE = "rnn_refiner.pt"
CONFIG_FILE = "rnn_humanizer.json"


def is_ready() -> bool:
    return (RNN_DIR / REFINER_FILE).is_file() and (RNN_DIR / CONFIG_FILE).is_file()


class RNNHumanizer(HumanizerStack):
    name = "RNN Refiner Humanizer (custom architecture)"
    # The refiner restructures more aggressively than raw T5 drafts, so allow a
    # slightly lower lexical-overlap meaning score than the Stack's 0.60.
    MEANING_FLOOR = 0.55

    def __init__(self):
        # Reuse the SFT T5 registry spec for tokenizer/length defaults.
        super().__init__()
        self.name = "RNN Refiner Humanizer (3-4 round critic loop)"
        self.used_engine = self.name
        self._rnn_config: dict = {}

    # ------------------------------------------------------------------ load
    def _ensure_loaded(self):
        with self._lock:
            if self._model is None:
                if not is_ready():
                    from app.engines.base import ModelNotReady

                    raise ModelNotReady(
                        "The RNN Refiner humanizer is not trained yet.",
                        "Run scripts/train_rnn_refiner.py (it saves to data/finetuned/rnn-humanizer-t5-base).",
                    )
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                self._rnn_config = json.loads((RNN_DIR / CONFIG_FILE).read_text(encoding="utf-8"))
                t5_dir = BASE_DIR / self._rnn_config.get(
                    "t5_dir", "data/finetuned/flan-t5-base-humanizer"
                )
                tokenizer = AutoTokenizer.from_pretrained(str(RNN_DIR))
                t5 = AutoModelForSeq2SeqLM.from_pretrained(str(t5_dir), low_cpu_mem_usage=True)
                t5.eval()
                # CPU INT8 dynamic quantization is opt-in: it shrinks runtime
                # memory but measurably degrades the custom refiner pipeline's
                # draft quality. Enable with HUMANFORGE_T5_INT8=1.
                if os.environ.get("HUMANFORGE_T5_INT8", "0") == "1" and not torch.cuda.is_available():
                    try:
                        t5 = torch.quantization.quantize_dynamic(
                            t5, {torch.nn.Linear}, dtype=torch.qint8
                        )
                    except Exception:  # noqa: BLE001
                        pass
                refiner, _ = load_refiner(RNN_DIR, device="cpu")
                model = RNNHumanizerModel(t5, refiner)
                model.eval()
                self._model, self._tokenizer = model, tokenizer
            return self._model, self._tokenizer

    # -------------------------------------------------------------- generation
    def _generate(self, text: str, options: HumanizeOptions, *, greedy: bool = False) -> str:
        model, tokenizer = self._ensure_loaded()
        inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True, max_length=self._max_length)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        words = max(1, len(text.split()))
        automatic_max = int(words * (1.8 + options.strength / 100 * 1.4)) + 32
        max_new = options.max_new_tokens or min(512, max(64, automatic_max))
        temperature = max(0.0, min(1.5, float(options.temperature)))
        gen_kwargs: dict = {"max_new_tokens": max_new, "no_repeat_ngram_size": 3, "num_beams": 1}
        if greedy or temperature <= 0.1:
            gen_kwargs.update(do_sample=False, num_beams=2 if options.strength < 50 else 4, early_stopping=True)
        else:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=float(max(0.1, min(1.0, options.top_p))))

        voice = torch.tensor([VOICE_ID.get(options.tone, VOICE_ID["natural"])], device=device)
        strength = torch.tensor([strength_bucket(options.strength)], device=device)
        temp = torch.tensor([max(0.1, temperature)], device=device)
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                voice_id=voice,
                strength_bucket_id=strength,
                control_temperature=temp,
                **gen_kwargs,
            )
        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    # --------------------------------------------------------- 3-4 round loop
    def _rewrite_chunk(
        self, source: str, options: HumanizeOptions, progress: ProgressFn | None,
        index: int, total: int,
    ) -> tuple[str, dict]:
        requested_passes = max(1, min(3, int(getattr(options, "passes", 2) or 2)))
        # The custom architecture always runs 3 refinement rounds; Passes=2/3 -> 4.
        rounds = 3 + (1 if requested_passes >= 2 else 0)
        source = source.strip()
        words = max(1, len(source.split()))
        source_score = self._score_detector(source)
        info: dict = {
            "index": index, "source_words": words, "passes": rounds,
            "source_detector": source_score, "generated": 0, "valid": 0,
            "rejections": {}, "architecture": "rnn-refiner",
        }
        pool: list[dict] = []
        seen: set[str] = set()
        current = source

        for round_no in range(1, rounds + 1):
            if progress:
                progress({
                    "type": "phase", "phase": "humanizing",
                    "message": f"Section {index + 1}/{total}: RNN round {round_no}/{rounds} ({self.name})",
                    "done": index, "total": total,
                })
            if round_no == 1:
                drafts = [(True, None), (False, max(0.85, float(options.temperature)))]
            else:
                # Alternate deterministic and sampled refinement each round.
                greedy = round_no % 2 == 0
                temp = None if greedy else min(1.1, max(0.85, float(options.temperature) + 0.05))
                drafts = [(greedy, temp)]
            for greedy, temp in drafts:
                opts = options if temp is None else options.model_copy(update={"temperature": temp})
                raw = self._generate(current, opts, greedy=greedy)
                info["generated"] += 1
                self._consider(
                    raw, source, options, pool, seen, info["rejections"],
                    stage="rnn", round_no=round_no,
                )
            if pool:
                current = self._pick(pool)["text"]

        if not pool:
            reasons = info["rejections"]
            if reasons.get("truncated"):
                note = "truncated"
            elif reasons.get("facts"):
                note = "facts"
            elif reasons.get("meaning"):
                note = "meaning"
            elif reasons.get("too_close"):
                note = "too_close"
            else:
                note = "empty"
            info["note"] = note
            return source, info

        best = self._pick(pool)
        info["valid"] = len(pool)
        info["chosen_detector"] = best["detector"]
        info["chosen_meaning"] = best["meaning"]
        info["chosen_changed"] = best["changed"]
        info["chosen_cadence_edited"] = best["cadence_edited"]
        info["chosen_cadence_bonus"] = best["cadence_bonus"]
        info["chosen_fluency"] = best.get("fluency")
        info["candidates"] = [
            {
                "detector": c["detector"], "meaning": c["meaning"], "changed": c["changed"],
                "cadence_edited": c["cadence_edited"], "fluency": c.get("fluency"), "round": c["round"],
            }
            for c in pool
        ]
        return best["text"], info
