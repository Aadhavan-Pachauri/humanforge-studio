"""Lightweight T5-base options, multi-pass controls and attribution guard."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.postprocess import added_attributions, postprocess
from app.schemas import HumanizeOptions, HumanizeRequest


def test_request_accepts_t5_base_models_and_passes():
    for model in ("auto", "flan-t5-base-style", "style-stack", "flan-t5-base-focus", "flan-t5-base-gan", "flan-t5-base-remote", "flan-t5-base-cc", "flan-t5-base-ft", "flan-t5-base", "textsight-t5-base", "t5", "bart", "open4b"):
        req = HumanizeRequest(text="Some text to rewrite.", model=model, options={"passes": 2})
        assert req.model == model
        assert req.options.passes == 2
    with pytest.raises(ValidationError):
        HumanizeRequest(text="x", options={"passes": 4})
    with pytest.raises(ValidationError):
        HumanizeRequest(text="x", model="not-a-model")


def test_auto_priority_prefers_lightweight_t5_bases():
    from app import main

    assert main._AUTO_SEQ2SEQ_ORDER == (
        "flan-t5-base-style-humanizer",
        "flan-t5-base-cc-humanizer",
        "flan-t5-base-ft-humanizer",
        "flan-t5-base-humanizer",
        "t5-base-humanizer",
        "t5-humanizer",
    )
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base"] == "flan-t5-base-humanizer"
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base-ft"] == "flan-t5-base-ft-humanizer"
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base-cc"] == "flan-t5-base-cc-humanizer"
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base-style"] == "flan-t5-base-style-humanizer"
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base-focus"] == "flan-t5-base-focus-humanizer"
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base-gan"] == "flan-t5-base-gan-humanizer"
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base-remote"] == "flan-t5-base-remote-humanizer"
    # Auto uses Stack v2 when its dedicated stack2 copy is available; Style v2 otherwise.
    assert main._resolve_auto_model(
        "auto", "real", "", {"stack2-humanizer": True, "flan-t5-base-style-humanizer": True}, False, False
    ) == "style-stack"
    assert main._resolve_auto_model(
        "auto", "real", "", {"flan-t5-base-style-humanizer": True}, False, False
    ) == "flan-t5-base-style"
    assert main._MODEL_TO_SEQ2SEQ["textsight-t5-base"] == "t5-base-humanizer"


def test_change_conditioned_strength_mapping_and_prefix():
    from app.engines.seq2seq_humanizer import Seq2SeqHumanizer

    engine = Seq2SeqHumanizer("flan-t5-base-cc-humanizer")
    assert engine._change_conditioned is True
    assert [engine.control_percent(s) for s in (0, 20, 21, 40, 41, 60, 61, 80, 81, 100)] == [
        10, 10, 30, 30, 50, 50, 70, 70, 100, 100,
    ]
    strong = engine._input_text("Hello world.", HumanizeOptions(strength=100))
    assert strong == "Rewrite this text changing about 100% of its words (rewrite whole sentences):\nHello world."
    mid = engine._input_text("Hello world.", HumanizeOptions(strength=50))
    assert mid == "Rewrite this text changing about 50% of its words (restructure as needed):\nHello world."
    plain = Seq2SeqHumanizer("flan-t5-base-humanizer")
    assert plain._change_conditioned is False
    assert plain._input_text("Hello world.", HumanizeOptions(strength=100)) == "Hello world."
    # Style-conditioned copy adds the research-based human-word instruction.
    style = Seq2SeqHumanizer("flan-t5-base-style-humanizer")
    assert style._change_conditioned is True and style._style_conditioned is True
    style_prompt = style._input_text("Hello world.", HumanizeOptions(strength=100))
    assert style_prompt.startswith("Rewrite this text changing about 100% of its words (rewrite whole sentences): Use plain, everyday human word choices;")
    assert '"delve"' in style_prompt and style_prompt.endswith("\nHello world.")
    from app.core.ai_vocab import style_prompt_prefix

    for strength in (10, 50, 70, 100):
        opts = HumanizeOptions(strength=strength)
        assert style._input_text("Hello world.", opts) == style_prompt_prefix(style.control_percent(strength)) + "Hello world."
    assert engine.target_change_floor(HumanizeOptions(strength=100)) == 0.50
    assert engine.target_change_floor(HumanizeOptions(strength=70)) == 0.40
    assert engine.target_change_floor(HumanizeOptions(strength=50)) == 0.30
    assert style.target_change_floor(HumanizeOptions(strength=100)) == 0.50
    assert plain.target_change_floor(HumanizeOptions(strength=100)) == 0.15


def test_local_finetuned_model_path_is_resolved(tmp_path, monkeypatch):
    from app.engines import seq2seq_humanizer
    from app.engines.base import ModelNotReady
    from app.models import manager

    spec = manager.ModelSpec("flan-t5-base-ft-humanizer", "", {"local_path": str(tmp_path), "name": "FT copy"})
    monkeypatch.setattr(manager, "get_spec", lambda key: spec)
    assert manager.downloaded_path(spec) is None
    with pytest.raises(ModelNotReady):
        seq2seq_humanizer._snapshot_path("flan-t5-base-ft-humanizer")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    assert manager.downloaded_path(spec) == tmp_path
    assert seq2seq_humanizer._snapshot_path("flan-t5-base-ft-humanizer") == tmp_path


def test_added_attribution_is_flagged_only_when_source_lacks_it():
    src = "Regular exercise improves heart health, mood and sleep."
    invented = "Studies have shown that regular exercise improves heart health, mood and sleep."
    assert added_attributions(src, invented) == ["studies have shown"]
    kept = "Research shows that regular exercise improves heart health, mood and sleep."
    assert added_attributions(kept, "Research shows that exercise helps the heart, mood and sleep.") == []
    _, warnings = postprocess(src, invented)
    assert any("Added attribution" in w for w in warnings)
    _, clean = postprocess(src, "Exercise helps the heart, mood and sleep.")
    assert not any("Added attribution" in w for w in clean)


def test_seq2seq_completeness_check_catches_mid_sentence_cutoffs():
    from app.engines.seq2seq_humanizer import Seq2SeqHumanizer

    assert Seq2SeqHumanizer._ends_complete("One two. Three four.", "One two. Three four.") is True
    assert Seq2SeqHumanizer._ends_complete("One two. Three four.", "One two. Three") is False
    assert Seq2SeqHumanizer._ends_complete("No punctuation here", "cut off anywhere") is True


def test_passes_default_is_one_for_api_and_ui_supplies_two():
    assert HumanizeOptions().passes == 1
    assert HumanizeOptions(passes=3).passes == 3


def test_change_fraction_detects_one_word_edits():
    from app.engines.seq2seq_humanizer import Seq2SeqHumanizer

    src = "Regular exercise offers many benefits for physical and mental health, including better sleep and mood."
    near = "Regular exercise provides many benefits for physical and mental health, including better sleep and mood."
    far = "Working out regularly does a lot for your body and mind, and most people sleep better and feel calmer because of it."
    assert Seq2SeqHumanizer._change_fraction(src, src) == 0.0
    assert Seq2SeqHumanizer._change_fraction(src, near) < 0.15
    assert Seq2SeqHumanizer._change_fraction(src, far) >= 0.15


def test_one_pass_rejects_near_copy_and_retries_hotter(monkeypatch):
    import types

    from app.engines import seq2seq_humanizer as mod

    engine = mod.Seq2SeqHumanizer("flan-t5-base-ft-humanizer")
    src = "Regular exercise offers many benefits for physical and mental health, including better sleep and mood."
    near = "Regular exercise provides many benefits for physical and mental health, including better sleep and mood."
    far = "Working out regularly does a lot for your body and mind, and most people sleep better and feel calmer because of it."
    calls = []

    def fake_generate(text, options, *, greedy=False):
        calls.append({"greedy": greedy, "temperature": round(float(options.temperature), 2)})
        engine._last_truncated = False
        return near if len(calls) <= 2 else far

    monkeypatch.setattr(engine, "_generate", fake_generate)
    monkeypatch.setattr(engine, "_score_detector", lambda text: None)
    monkeypatch.setattr(mod, "score_meaning", lambda a, b: types.SimpleNamespace(score=0.9))
    options = HumanizeOptions(passes=1, temperature=0.9, top_p=0.92)
    out, info = engine._rewrite_chunk(src, options, None, 0, 1)
    assert out == far
    # The second near-copy is identical, so it is deduped before the change check.
    assert info["rejections"].get("too_close") == 1
    assert len(calls) == 3
    assert calls[-1] == {"greedy": False, "temperature": 1.0}
    assert info["chosen_changed"] >= 0.15


def test_one_pass_keeps_original_when_every_draft_is_a_near_copy(monkeypatch):
    import types

    from app.engines import seq2seq_humanizer as mod

    engine = mod.Seq2SeqHumanizer("flan-t5-base-ft-humanizer")
    src = "Regular exercise offers many benefits for physical and mental health, including better sleep and mood."
    near = "Regular exercise provides many benefits for physical and mental health, including better sleep and mood."

    def fake_generate(text, options, *, greedy=False):
        engine._last_truncated = False
        return near

    monkeypatch.setattr(engine, "_generate", fake_generate)
    monkeypatch.setattr(engine, "_score_detector", lambda text: None)
    monkeypatch.setattr(mod, "score_meaning", lambda a, b: types.SimpleNamespace(score=0.9))
    out, info = engine._rewrite_chunk(src, HumanizeOptions(passes=1), None, 0, 1)
    assert out == src
    assert info["note"] == "too_close"
    assert info["generated"] == 4  # sampled + greedy, then two hotter retries
