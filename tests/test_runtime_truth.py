"""Regressions for the deployed failures, not just successful demo outputs."""
from __future__ import annotations

import subprocess

import pytest

from app.core import system
from app.engines.base import ModelNotReady


def test_gpu_probe_refreshes_after_first_failure(monkeypatch):
    monkeypatch.setattr(system.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    calls = iter([
        subprocess.CompletedProcess([], 1, stdout="", stderr="not ready"),
        subprocess.CompletedProcess([], 0, stdout="0, Tesla T4, 15360, 100, 15260, 0\n", stderr=""),
    ])
    monkeypatch.setattr(system.subprocess, "run", lambda *a, **kw: next(calls))
    assert system.gpu_info() == []
    assert system.gpu_info()[0]["name"] == "Tesla T4"


def test_humanizer_does_not_fallback_to_rules(monkeypatch):
    from app.engines import registry
    from app.schemas import HumanizeOptions

    monkeypatch.delenv("HUMANFORGE_HUMANIZER_URL", raising=False)
    engine = registry.LazyHumanizer("auto")
    monkeypatch.setattr(engine, "_real_engine", lambda: (_ for _ in ()).throw(ModelNotReady("missing")))
    with pytest.raises(ModelNotReady):
        engine.humanize("This is the original passage.", HumanizeOptions())


def test_humanizer_is_verified_app_checkpoint_not_mistral():
    from app.models import manager

    spec = manager.get_spec("humanizer")
    assert spec.repo == 'jialinyyzz/humanizer-GGUF'
    assert spec.spec['file'] == 'humanizer-12b-IQ2_XS-QAT.gguf'
    assert spec.spec['prompt_format'] == 'humanizer-native'
    assert spec.spec["backend"] == "llama-cpp"


def test_request_prompts_distinguish_editing_from_paraphrasing():
    from app.engines.prompts import HUMANIZE_SYSTEM, PARAPHRASE_SYSTEM

    assert HUMANIZE_SYSTEM != PARAPHRASE_SYSTEM
    assert "selective" in HUMANIZE_SYSTEM.lower()
    assert "substantially" in PARAPHRASE_SYSTEM.lower()


def test_native_humanizer_prompt_matches_author_fingerprint():
    import hashlib

    from app.engines.selective import native_prompt
    assert hashlib.sha256(native_prompt('X').encode()).hexdigest()[:16] == 'cc51d66b4c593fbe'


def test_completion_disables_default_samplers_and_has_no_stop_strings(monkeypatch):
    import io
    import json

    from app.models.runtime import RuntimePool
    pool = RuntimePool()
    monkeypatch.setattr(pool, '_ensure', lambda key: 'http://127.0.0.1:18080')
    def response(request, timeout):
        body = json.loads(request.data)
        assert request.full_url.endswith('/completion')
        assert body['top_k'] == 0 and body['min_p'] == 0 and body['repeat_penalty'] == 1.0
        assert body['temperature'] == 1.0 and body['top_p'] == .95
        assert 'stop' not in body and 'messages' not in body
        return io.BytesIO(json.dumps({'content':'Edited text.', 'stopped_limit':False}).encode())
    monkeypatch.setattr('urllib.request.urlopen', response)
    assert pool.complete('humanizer', 'Prompt') == 'Edited text.'
