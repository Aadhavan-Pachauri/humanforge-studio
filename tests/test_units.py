"""Unit tests for chunking, meaning and the suite engines."""

from app.core.chunking import chunk_text
from app.core.meaning import score_meaning
from app.engines import suite


def test_chunking_covers_text():
    text = " ".join(f"Sentence number {i} has some plain words in it." for i in range(120))
    chunks = chunk_text(text, max_chars=600)
    assert len(chunks) > 1
    assert all(len(c.text) <= 620 for c in chunks)
    assert chunks[1].context  # context carried over


def test_meaning_identity_and_drift():
    text = "The study of 42 students in Berlin found a 12% improvement."
    assert score_meaning(text, text).score > 0.95
    drift = score_meaning(text, "Something entirely different happened elsewhere yesterday.")
    assert drift.score < 0.6
    assert drift.missing_entities  # 42 / 12% / Berlin protected


def test_paraphrase_shorten_expand():
    text = "It is really very important to note that homework just basically helps students learn."
    short = suite.paraphrase_local(text, "shorten")
    assert short["output"]
    expanded = suite.paraphrase_local(text + " Practice builds habits over time every single week.", "expand")
    assert len(expanded["output"].split()) >= len(text.split())


def test_grammar_repeated_word_and_article():
    res = suite.grammar_check("This is a important test. The the result was good.")
    issues = " ".join(i["issue"] for i in res["issues"]).lower()
    assert "article" in issues or "repeated" in issues


def test_summarize_picks_sentences():
    text = "Cats sleep a lot. Dogs bark at mail carriers. Quantum computers use qubits for calculation. Classical computers use bits. Photosynthesis converts sunlight into energy in plants."
    out = suite.summarize_text(text, "short")
    assert out["summary"]
    assert 1 <= len(out["bullets"]) <= 3


def test_citation_styles():
    data = {"authors": ["Jane Smith"], "year": "2020", "title": "On Chips", "source": "Nature", "doi_or_url": "10.1/abc", "style": "APA"}
    assert "Smith" in suite.format_citation(data)["citation"]
    data["style"] = "IEEE"
    assert "[1]" in suite.format_citation(data)["citation"]


def test_writer_sections():
    out = suite.write_article("ocean plastic pollution", "natural", "medium")
    headings = [s["heading"] for s in out["sections"]]
    assert "Introduction" in headings and "Conclusion" in headings
    assert out["words"] > 40
