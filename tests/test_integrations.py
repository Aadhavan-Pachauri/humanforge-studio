"""Tests for the Clever AI embeddable-widget integration settings."""

from __future__ import annotations

import pytest

from app.core import integrations


def test_clever_embed_url_extraction_and_validation():
    url = "https://cleverhumanizer.ai/embed/widget?token=abc&theme=auto"
    snippet = f'<iframe src="{url.replace("&", "&amp;")}" width="100%" height="800"></iframe>'
    assert integrations.extract_clever_embed_url(snippet) == url
    assert integrations.extract_clever_embed_url(url) == url
    assert integrations.extract_clever_embed_url("https://widgets.cleverhumanizer.ai/w/123") == (
        "https://widgets.cleverhumanizer.ai/w/123"
    )
    with pytest.raises(ValueError):
        integrations.extract_clever_embed_url("http://cleverhumanizer.ai/embed")
    with pytest.raises(ValueError):
        integrations.extract_clever_embed_url("https://evil.example/embed")
    with pytest.raises(ValueError):
        integrations.extract_clever_embed_url('<script src="https://cleverhumanizer.ai/widget.js"></script>')
    with pytest.raises(ValueError):
        integrations.extract_clever_embed_url("")


def test_clever_setting_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(integrations, "_path", lambda: tmp_path / "integrations.json")
    assert integrations.get_clever()["configured"] is False
    saved = integrations.set_clever("https://cleverhumanizer.ai/embed/humanizer?id=42")
    assert saved["configured"] is True
    assert saved["embed_url"].endswith("id=42")
    assert integrations.get_clever()["embed_url"].endswith("id=42")
    cleared = integrations.set_clever("")
    assert cleared["configured"] is False
    assert cleared["embed_url"] == ""
    with pytest.raises(ValueError):
        integrations.set_clever("https://example.com/fake")
