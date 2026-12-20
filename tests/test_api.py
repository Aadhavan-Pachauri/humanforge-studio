"""API smoke tests — demo engine only, no GPU or downloads required."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def explicit_demo_tests(monkeypatch):
    """These are functional demo tests, not evidence of neural GPU quality."""
    monkeypatch.setenv("HUMANFORGE_ENGINE", "mock")


AI_TEXT = (
    "Artificial intelligence systems can delve into large volumes of information and foster "
    "a rich tapestry of insights. Moreover, they leverage cutting-edge techniques to streamline "
    "workflows. It is important to note that these systems are transformative. Furthermore, "
    "they empower organisations to navigate an ever-evolving landscape. In conclusion, the "
    "paradigm is pivotal."
)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_settings_schema_and_update(client):
    data = client.get("/api/settings").json()
    assert len(data["fields"]) >= 20
    assert all(f["description"] for f in data["fields"])
    key = "interface.tooltip_delay"
    r = client.put("/api/settings", json={"values": {key: 4000}})
    assert r.status_code == 200
    assert r.json()["values"][key] == 4000
    # restore default for other tests
    client.put("/api/settings", json={"values": {key: 3000}})
    bad = client.put("/api/settings", json={"values": {key: 99999}})
    assert bad.status_code == 422


def test_detect_flags_ai_text(client):
    r = client.post("/api/detect", json={"text": AI_TEXT, "sensitivity": 0.5})
    assert r.status_code == 200
    body = r.json()
    assert body["overall"] > 0.3
    assert body["sentences"]
    assert "verdict" in body


def test_gan_reduces_detector_score_and_preserves_meaning(client):
    r = client.post(
        "/api/gan",
        json={"text": AI_TEXT, "options": {"strength": 80, "tone": "natural"}, "max_rounds": 3},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["after"]["overall"] <= body["before"]["overall"] + 0.05
    assert body["meaning"]["score"] >= 0.4
    assert body["rounds"]


def test_paraphrase_modes(client):
    for mode in ["standard", "formal", "simple", "shorten"]:
        r = client.post("/api/paraphrase", json={"text": AI_TEXT, "mode": mode})
        assert r.status_code == 200, mode
        assert r.json()["output"]


def test_grammar(client):
    r = client.post("/api/grammar", json={"text": "teh report was recieved by we. i think its definately good."})
    assert r.status_code == 200
    body = r.json()
    assert body["issues"]
    assert "the" in body["corrected"].lower()


def test_summarize(client):
    text = AI_TEXT + " Human writers vary sentence length. Short ones punch. Long ones wander and explain. " * 3
    r = client.post("/api/summarize", json={"text": text, "level": "short"})
    assert r.status_code == 200
    assert r.json()["summary"]


def test_writer_and_citation(client):
    w = client.post("/api/writer", json={"topic": "why sleep matters for students"})
    assert w.status_code == 200
    assert w.json()["sections"]
    c = client.post(
        "/api/citation",
        json={"authors": ["Jane Smith", "Alex Doe"], "year": "2024", "title": "Deep Learning", "source": "Nature", "style": "APA"},
    )
    assert c.status_code == 200
    assert "Smith" in c.json()["citation"]
    doi = client.post("/api/citation", json={"authors": ["Jane Smith"], "year": "2024", "title": "Deep Learning", "doi_or_url": "10.1/example", "style": "APA"})
    assert "10.1/example" in doi.json()["citation"]


def test_plagiarism_and_translate(client):
    src = "The committee decided that libraries remain essential public spaces because they provide quiet study areas for everyone."
    p = client.post("/api/plagiarism", json={"text": src, "sources": [{"title": "Ref", "text": src}], "include_history": False})
    assert p.status_code == 200
    assert p.json()["overall"] > 50
    t = client.post("/api/translate", json={"text": "Hello and thank you", "source": "en", "target": "es"})
    assert t.status_code == 200
    assert "hola" in t.json()["translation"].lower()


def test_models_and_history(client):
    m = client.get("/api/models")
    assert m.status_code == 200
    keys = {row["key"] for row in m.json()["models"]}
    assert {"humanizer", "detector"} <= keys
    h = client.get("/api/history?limit=5")
    assert h.status_code == 200
    assert "items" in h.json()


def test_writer_rewrite_and_model_selection(client):
    text = "Moreover, this robust paradigm leverages a rich tapestry of solutions."
    rewrite = client.post("/api/writer/rewrite", json={"text": text})
    assert rewrite.status_code == 200
    assert rewrite.json()["output"]
    selected = client.post("/api/humanize", json={"text": text, "model": "auto", "options": {"strength": 60}})
    assert selected.status_code == 200
    assert selected.json()["output"]
    missing = client.post("/api/humanize", json={"text": text, "model": "configured", "options": {}})
    assert missing.status_code == 503


def test_spa_serves(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "HumanForge" in r.text


def test_pdf_upload_canvas_and_download_end_to_end(client):
    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    page.draw_rect(fitz.Rect(25, 25, 100, 100), fill=(1, 0, 0))
    page.insert_text((25, 150), 'Original document text', fontname='hebo', fontsize=16)
    original = pdf.tobytes()
    uploaded = client.post('/api/document/upload', files={'file':('source.pdf', original, 'application/pdf')})
    assert uploaded.status_code == 200
    doc_id = uploaded.json()['id']
    canvas = client.get(f'/api/document/{doc_id}/canvas')
    assert canvas.status_code == 200
    assert canvas.json()['pages'][0]['spans'][0]['text'] == 'Original document text'
    backdrop = client.get(canvas.json()['pages'][0]['background'])
    assert backdrop.status_code == 200 and backdrop.content.startswith(b'\x89PNG')
    assert client.get(f'/api/document/{doc_id}/original.pdf').content == original
    assert client.post(f'/api/document/{doc_id}/export', json={'format':'pdf'}).content == original


def test_background_editor_request_completes_without_sse(client):
    import time

    response = client.post('/api/writing-jobs', json={'kind':'paraphrase','request':{'text':'This is a clear sentence with an important message.','mode':'fluency'}})
    assert response.status_code == 200
    job_id = response.json()['id']
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        row = client.get(f'/api/writing-jobs/{job_id}').json()
        if row['state'] in {'done', 'error'}:
            break
        time.sleep(.01)
    assert row['state'] == 'done' and row['result']['output']
