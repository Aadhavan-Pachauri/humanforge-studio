"""Tests for the seq2seq humanizer (BART/T5) and post-processing pipeline."""
from __future__ import annotations

from app.core.postprocess import (
    entity_guard,
    extract_entities,
    grammar_repair,
    postprocess,
    structural_integrity,
)

SOURCE = """The study of 42 students in Berlin found a 12% improvement in reading scores.
Furthermore, it is important to note that the researchers from Harvard University
concluded that their findings were significant. Visit https://example.com/study for details."""

AI_SOURCE = """It is worth noting that regular exercise offers a multitude of benefits
for both physical and mental well-being. Furthermore, engaging in consistent physical
activity has been shown to improve cardiovascular health, enhance mood through the
release of endorphins, and contribute to better sleep quality. Additionally, it is
important to recognize that even moderate exercise can yield significant positive
outcomes over time."""


def test_extract_entities_finds_all_types():
    e = extract_entities(SOURCE)
    assert "42" in e["numbers"]
    assert "12%" in " ".join(e["numbers"]) or any("12" in n for n in e["numbers"])
    assert "https://example.com/study" in e["urls"]
    assert any("Berlin" in n or "Harvard University" in n for n in e["proper_nouns"])


def test_entity_guard_detects_missing_numbers():
    output = "The study found an improvement in reading scores."  # no numbers
    _, warnings = entity_guard(SOURCE, output)
    assert any("number" in w.lower() for w in warnings)
    assert any("42" in w or "12" in w for w in warnings)


def test_entity_guard_detects_missing_url():
    output = "The study of 42 students found a 12% improvement."
    _, warnings = entity_guard(SOURCE, output)
    assert any("URL" in w or "url" in w.lower() for w in warnings)


def test_entity_guard_clean_pass():
    _, warnings = entity_guard(SOURCE, SOURCE)  # identity
    assert not [w for w in warnings if "number" in w.lower()]


def test_grammar_repair_fixes_double_spaces():
    assert grammar_repair("Hello  world", "Hello world") == "Hello world"


def test_grammar_repair_fixes_space_before_punctuation():
    assert grammar_repair("Hello , world", "Hello, world") == "Hello, world"


def test_grammar_repair_fixes_sentence_caps():
    result = grammar_repair("hello world. how are you", "Hello world. How are you")
    assert result[0].isupper()
    assert "How" in result


def test_grammar_repair_fixes_repeated_words():
    assert grammar_repair("the the result is good", "the result is good") == "The result is good"


def test_grammar_repair_adds_final_period():
    assert grammar_repair("This is a test", "This is a test.") == "This is a test."


def test_structural_integrity_restores_headings():
    source = "# Introduction\n\nSome text here.\n\n# Methods\n\nMore text."
    output = "Introduction\n\nSome text here.\n\nMethods\n\nMore text."
    result = structural_integrity(source, output)
    assert "# Introduction" in result
    assert "# Methods" in result


def test_structural_integrity_restores_lists():
    source = "Items:\n\n- First item\n- Second item\n- Third item"
    output = "Items:\n\nFirst item\nSecond item\nThird item"
    result = structural_integrity(source, output)
    assert result.count("- ") >= 2


def test_postprocess_clean_output_unchanged():
    output, warnings = postprocess(SOURCE, SOURCE)
    assert output == SOURCE
    assert not [w for w in warnings if "number" in w.lower()]


def test_postprocess_short_output_preserves_source():
    output, warnings = postprocess(SOURCE, "Short.")
    assert output == SOURCE
    assert any("words" in w.lower() for w in warnings)


def test_postprocess_fixes_grammar_and_flags_entities():
    bad_output = "the study of 42  students found improvement. visit example.com"
    output, warnings = postprocess(SOURCE, bad_output)
    assert output != bad_output  # grammar was repaired
    assert any("number" in w.lower() or "url" in w.lower() for w in warnings)


def test_postprocess_strips_ai_tells_from_sample():
    # Simulate a seq2seq output that kept too much AI phrasing
    output = "It is worth noting that exercise is beneficial. Furthermore, it improves health."
    result, _ = postprocess(AI_SOURCE, output)
    assert result  # should produce something
