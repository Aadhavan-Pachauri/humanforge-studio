"""Tests for the Humanizer Stack: cadence transformer, guards and Critic."""

from __future__ import annotations

from app.core.cadence import apply_cadence, cadence_bonus, cadence_metrics
from app.core.postprocess import added_quotations, adds_persona, postprocess


def test_cadence_turns_formal_markers_into_spoken_ones():
    text = (
        "Furthermore, individuals utilize numerous tools to streamline operations, and they can obtain "
        "additional insights. However, it is important to recognize that approximately half of teams do "
        "not utilize them consistently."
    )
    out = apply_cadence(text)
    assert "Also, people use many tools to simplify operations" in out
    assert "However" not in out and "But " in out
    assert "it's important to recognize" in out
    assert "about half of teams don't use them consistently" in out
    assert "utilize" not in out and "approximately" not in out
    metrics = cadence_metrics(out)
    assert metrics["stock_phrases"] == 0
    assert metrics["contractions_per_100"] > 0
    assert cadence_bonus(out) > cadence_bonus(text)


def test_cadence_removes_leadins_and_keeps_numbers():
    text = (
        "I would like to emphasise that in 2024 regular exercise helped approximately 48,000 residents "
        "across 3 districts. It is worth noting that even short walks help."
    )
    out = apply_cadence(text)
    assert out.startswith("In 2024 regular exercise helped about 48,000 residents")
    assert "worth noting" not in out
    assert "2024" in out and "48,000" in out and "3 districts" in out


def test_cadence_splits_very_long_sentences_at_safe_boundaries():
    text = (
        "Remote teams now depend on clear written updates, shared dashboards, and regular check-ins; "
        "managers who protect focus time get better results, and staff who feel trusted stay longer in "
        "their roles."
    )
    out = apply_cadence(text)
    assert "." in out and cadence_metrics(out)["sentences"] >= 1
    # no words are dropped or duplicated by the split
    assert out.lower().count("managers") == 1 and out.count("dashboards") == 1


def test_invented_quote_and_persona_guards():
    src = "The council approved the plan on Tuesday."
    quoted = 'The mayor said "This is a great day for our city and everyone in it."'
    assert added_quotations(src, quoted) != []
    assert added_quotations(src, "The council approved the plan on Tuesday.") == []
    assert adds_persona("Regular exercise helps the heart.", "I think exercise helps my heart.") is True
    assert adds_persona("I think exercise helps the heart.", "I think exercise helps the heart.") is False
    assert adds_persona("The US economy grew.", "The US economy grew strongly.") is False
    _, warnings = postprocess(src, quoted)
    assert any("Added quotation" in w for w in warnings)
    _, persona_warnings = postprocess("Regular exercise helps the heart.", "I think exercise helps my heart.")
    assert any("first-person" in w for w in persona_warnings)


def test_stack_critic_filters_disfluent_low_score_candidates():
    from app.engines.humanizer_stack import HumanizerStack

    stack = HumanizerStack.__new__(HumanizerStack)  # no model loading needed for the Critic
    pool = [
        {"text": "garbled", "detector": 0.60, "fluency": 2.5, "cadence_bonus": 0.1, "meaning": 0.7},
        {"text": "clean-b", "detector": 0.82, "fluency": 0.9, "cadence_bonus": 0.2, "meaning": 0.8},
        {"text": "clean-c", "detector": 0.80, "fluency": 1.2, "cadence_bonus": 0.5, "meaning": 0.8},
    ]
    chosen = stack._pick(pool)
    assert chosen["text"] == "clean-c"


def test_stack_critic_tie_breaks_on_cadence_bonus():
    from app.engines.humanizer_stack import HumanizerStack

    stack = HumanizerStack.__new__(HumanizerStack)
    pool = [
        {"text": "plain", "detector": 0.80, "fluency": 1.0, "cadence_bonus": 0.1, "meaning": 0.8},
        {"text": "cadenced", "detector": 0.80, "fluency": 1.0, "cadence_bonus": 0.4, "meaning": 0.8},
    ]
    assert stack._pick(pool)["text"] == "cadenced"


def test_stack_strength_floor_prefers_whole_sentence_rewrite():
    from app.engines.humanizer_stack import HumanizerStack
    from app.schemas import HumanizeOptions

    stack = HumanizerStack.__new__(HumanizerStack)
    assert [stack.control_percent(s) for s in (0, 20, 21, 40, 41, 60, 61, 80, 81, 100)] == [
        10, 10, 30, 30, 50, 50, 70, 70, 100, 100,
    ]
    assert stack.min_change_for(HumanizeOptions(strength=100)) == 0.50
    assert stack.min_change_for(HumanizeOptions(strength=70)) == 0.40
    assert stack.min_change_for(HumanizeOptions(strength=50)) == 0.30
    assert stack.min_change_for(HumanizeOptions(strength=10)) == 0.15
    pool = [
        {"text": "light edit", "detector": 0.50, "fluency": 1.0, "cadence_bonus": 0.5, "meaning": 0.9,
         "changed": 0.22, "meets_strength": False},
        {"text": "full rewrite", "detector": 0.74, "fluency": 1.0, "cadence_bonus": 0.1, "meaning": 0.8,
         "changed": 0.61, "meets_strength": True},
    ]
    # A draft meeting the strength-100 floor beats a low-detector 22% edit.
    assert stack._pick(pool)["text"] == "full rewrite"
    # If no draft meets the floor, the Critic returns the highest-change valid draft.
    for row in pool:
        row["meets_strength"] = False
    assert stack._pick(pool)["text"] == "full rewrite"


def test_added_repetitions_guard_catches_model_glitches():
    from app.core.postprocess import added_repetitions

    assert added_repetitions(
        "The ethical challenges need rigorous testing.",
        "The ethical and ethical challenges need rigorous verification, rigorous safety testing.",
    )
    assert added_repetitions(
        "The team investigated the issue.",
        "The team thoroughly investigated and thoroughly investigated the issue.",
    )
    # Clean text, common collocations and repetitions already present in the source are not flagged.
    clean = "The quick brown fox jumps over the lazy dog and runs away fast."
    assert added_repetitions(clean, clean) == []
    assert added_repetitions("AI changes healthcare. AI changes finance.", "AI changes healthcare. AI changes finance.") == []
    assert added_repetitions("Source text.", "Cats such as lions and dogs such as wolves; it depends on A and depends on B.") == []
    assert added_repetitions("Source text.", "The ethical and ethical challenges remain.") == ["ethical and ethical"]


def test_cadence_expanded_phrases_and_contractions():
    from app.core.cadence import apply_cadence

    text = "We have built a system. It will not fail, and they have tested it thoroughly. In order to succeed, a wide range of teams work on a daily basis."
    out = apply_cadence(text, level=2)
    assert "We've built a system." in out and "It won't fail" in out and "they've tested" in out
    assert "To succeed, many teams work daily." in out
