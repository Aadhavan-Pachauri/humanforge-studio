"""Lightweight T5-base options, multi-pass controls and attribution guard."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.postprocess import added_attributions, postprocess
from app.schemas import HumanizeOptions, HumanizeRequest


def test_request_accepts_t5_base_models_and_passes():
    for model in ("auto", "flan-t5-base", "textsight-t5-base", "t5", "bart", "open4b"):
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
        "flan-t5-base-humanizer",
        "t5-base-humanizer",
        "t5-humanizer",
    )
    assert main._MODEL_TO_SEQ2SEQ["flan-t5-base"] == "flan-t5-base-humanizer"
    assert main._MODEL_TO_SEQ2SEQ["textsight-t5-base"] == "t5-base-humanizer"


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
