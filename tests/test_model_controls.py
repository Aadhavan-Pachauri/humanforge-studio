from __future__ import annotations

from dataclasses import replace

import pytest

from app.models import manager


def test_exact_gguf_not_another_quant(monkeypatch, tmp_path):
    monkeypatch.setattr(manager, "settings", replace(manager.settings, data_dir=tmp_path))
    spec = manager.ModelSpec('humanizer', 'owner/model', {'file': 'chosen-Q2.gguf'})
    folder = manager.repo_cache_path(spec.repo) / 'snapshots' / 'revision'
    folder.mkdir(parents=True)
    (folder / 'README.md').write_text('not model weights')
    (folder / 'other-Q4.gguf').write_bytes(b'placeholder')
    assert manager.downloaded_path(spec) is None
    (folder / 'chosen-Q2.gguf').write_bytes(b'placeholder')
    assert manager.downloaded_path(spec).name == 'chosen-Q2.gguf'


def test_configuration_round_trip_and_path_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(manager, 'settings', replace(manager.settings, data_dir=tmp_path))
    manager.configure_model('humanizer', {'repo': 'owner/specialised-model-GGUF', 'file': 'file-Q2_K.gguf'})
    chosen = manager.get_spec('humanizer')
    assert chosen.repo == 'owner/specialised-model-GGUF'
    assert chosen.spec['file'] == 'file-Q2_K.gguf'
    with pytest.raises(ValueError):
        manager.configure_model('humanizer', {'repo':'owner/model', 'file':'../secret.gguf'})
    with pytest.raises(ValueError):
        manager.configure_model('humanizer', {'repo':'https://example.com/model', 'file':'model.gguf'})


def test_gpu_runtime_refuses_cpu_fallback(monkeypatch, tmp_path):
    from app.engines.base import ModelNotReady
    from app.models import runtime

    spec = manager.ModelSpec('humanizer', 'owner/model', {'file':'model.gguf', 'backend':'llama-cpp'})
    path = tmp_path / 'model.gguf'
    path.write_bytes(b'placeholder')
    monkeypatch.setattr(runtime.manager, 'get_spec', lambda key: spec)
    monkeypatch.setattr(runtime.manager, 'downloaded_path', lambda model: path)
    monkeypatch.setattr(runtime, 'gpu_info', lambda: [])
    pool = runtime.RuntimePool()
    with pytest.raises(ModelNotReady, match='GPU 0 is not visible'):
        pool._ensure('humanizer')
    assert pool.status('humanizer')['state'] != 'loaded'


def test_download_setting_matches_ui_toggle(monkeypatch, tmp_path):
    from app.core import settings_store
    monkeypatch.setattr(manager, 'settings', replace(manager.settings, data_dir=tmp_path, allow_download=False))
    monkeypatch.setattr(settings_store, 'get_value', lambda *args: False)
    with pytest.raises(PermissionError):
        manager.DownloadJobs().start(['grammar'])
