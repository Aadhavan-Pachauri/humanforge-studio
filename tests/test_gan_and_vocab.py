"""Tests for the AI-word lexicon, GAN arena API and memory telemetry."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_ai_vocab_swaps_llm_typical_words_to_plain_ones():
    from app.core.ai_vocab import find_ai_words, replace_ai_words

    text = (
        "This paper delves into a tapestry of intricate, pivotal ideas and leverages "
        "cutting-edge tools to foster seamless collaboration. Furthermore, it utilizes "
        "comprehensive methods to facilitate significantly better outcomes."
    )
    words_before = find_ai_words(text)
    assert {"delves", "tapestry", "intricate", "pivotal", "leverages", "utilizes"} <= set(words_before)
    out = replace_ai_words(text)
    assert "digs into" in out and "mix of" in out and "complex" in out and "key ideas" in out
    assert "uses new tools" in out and "build smooth collaboration" in out
    assert "uses complete methods" in out
    assert find_ai_words(out) == []
    # Capitalisation is preserved and unrelated words are untouched.
    assert replace_ai_words("Leverage this robust plan.") == "Use this strong plan."


def test_cadence_applies_ai_vocab_cleanup():
    from app.core.cadence import apply_cadence

    text = "This study delves into a plethora of intricate problems and leverages cutting-edge tools."
    out = apply_cadence(text, level=1)
    assert "digs into" in out and "many" in out and "complex" in out and "uses new tools" in out


def test_gan_arena_api_and_memory_telemetry(monkeypatch):
    monkeypatch.setenv("HUMANFORGE_ENGINE", "mock")
    from app.main import app

    client = TestClient(app)
    system = client.get("/api/system")
    assert system.status_code == 200
    mem = system.json().get("memory")
    assert mem is not None and "process_rss_mb" in mem and "loaded_humanizer_models" in mem
    assert "stack2_downloaded" in system.json().get("readiness", {})

    text = (
        "Artificial intelligence is rapidly becoming a fundamental technology to transform modern "
        "global infrastructure. Furthermore, it leverages vast neural networks to streamline operations."
    )
    r = client.post("/api/gan", json={
        "text": text, "model": "auto",
        "options": {"strength": 70, "temperature": 0.7, "passes": 1},
        "max_rounds": 1, "detector_target": 0.2, "meaning_floor": 0.5, "patience": 1,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["output"]
    assert isinstance(body["rounds"], list) and len(body["rounds"]) == 1
    assert "before" in body and "after" in body and "meaning" in body
