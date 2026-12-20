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


def test_paraphrase_output_is_clean_prose():
    text = (
        "Moreover, it is important to note that this report delves into a rich tapestry of data. "
        "Furthermore, the robust paradigm leverages cutting-edge solutions to foster seamless synergy."
    )
    for mode in ["standard", "formal", "creative"]:
        out = suite.paraphrase_local(text, mode)["output"]
        assert "  " not in out
        assert " ," not in out and " ." not in out
        assert "{s}" not in out and "{y}" not in out
        assert "Also Worth" not in out and "Notably, Beyond" not in out
        assert "Moreover, it is important" not in out or mode == "standard"


def test_pdf_studio_roundtrip():
    import fitz

    from app.core import pdf_studio
    from app.engines.registry import LazyHumanizer
    from app.schemas import HumanizeOptions

    src = fitz.open()
    page = src.new_page(width=595, height=842)
    page.insert_text((56, 80), "Moreover, this robust report delves into data.", fontsize=18, fontname="hebo")
    page.insert_text((56, 140), "Furthermore, seamless synergy underscores transformative outcomes.", fontsize=12, fontname="tiro")
    doc = pdf_studio.extract_pdf(src.tobytes(), "roundtrip.pdf")
    boxes = [b for p in doc["pages"] for b in p["boxes"]]
    assert len(boxes) == 2
    assert boxes[0]["bold"] is True and boxes[0]["size"] == 18.0
    assert len(doc["styles"]) == 2

    # Lock the heading style: it must be set aside untouched.
    doc["styles"][0]["locked"] = True
    locked_key = doc["styles"][0]["key"]
    updated = pdf_studio.humanize_document(doc, LazyHumanizer("mock"), HumanizeOptions(strength=80))
    for page in updated["pages"]:
        for box in page["boxes"]:
            if box["style_key"] == locked_key:
                assert box["humanized"] is False
    exported = pdf_studio.export_pdf(updated)
    assert exported.exists() and exported.stat().st_size > 200
    reopened = fitz.open(str(exported))
    text = "".join(p.get_text() for p in reopened)
    assert text.strip()


def test_pdf_original_assets_are_preserved():
    import fitz

    from app.core import pdf_studio

    source = fitz.open()
    page = source.new_page(width=300, height=300)
    page.draw_rect(fitz.Rect(20, 20, 100, 100), color=(1, 0, 0), fill=(1, 0, 0))
    page.insert_text((20, 150), "Original text", fontsize=12, fontname="helv")
    doc = pdf_studio.extract_pdf(source.tobytes(), "asset.pdf")
    exported = pdf_studio.export_pdf(doc)
    assert exported.read_bytes() == pdf_studio._original_pdf_path(doc["id"]).read_bytes()  # noqa: SLF001
    doc["pages"][0]["boxes"][0]["text"] = "Short edit"
    edited = pdf_studio.export_pdf(doc)
    result = fitz.open(str(edited))
    assert result[0].get_drawings()  # original vector artwork remains
    assert "Short edit" in result[0].get_text()


def test_pdf_canvas_keeps_artwork_and_editable_span_styles():
    import fitz

    from app.core import pdf_studio

    source = fitz.open()
    page = source.new_page(width=300, height=300)
    page.draw_rect(fitz.Rect(20, 20, 100, 100), color=(1, 0, 0), fill=(1, 0, 0))
    page.insert_text((20, 150), 'Editable words', fontsize=16, fontname='hebo', color=(0, .5, 0))
    doc = pdf_studio.extract_pdf(source.tobytes(), 'canvas.pdf')
    canvas = pdf_studio.canvas_document(doc)
    span = canvas['pages'][0]['spans'][0]
    assert span['text'] == 'Editable words'
    assert span['size'] == 16 and 'Bold' in span['font']
    background = pdf_studio.page_background(doc, 0)
    pixmap = fitz.Pixmap(str(background))
    assert pixmap.pixel(50, 50)[0] > 200  # red artwork remains in the raster
    assert pixmap.pixel(50, 50)[1] < 60
    original = fitz.open(str(pdf_studio._original_pdf_path(doc['id'])))  # noqa: SLF001
    assert 'Editable words' in original[0].get_text()  # extraction never edits source


def test_web_similarity_phrase_selection_and_overlap():
    from app.core.web_similarity import _overlap, search_phrases

    text = "This is a sufficiently long sentence with several unusual words for testing purposes. " * 8
    phrases = search_phrases(text, 3)
    assert 1 <= len(phrases) <= 3
    score, matches = _overlap(text, text)
    assert score == 100.0 and matches
