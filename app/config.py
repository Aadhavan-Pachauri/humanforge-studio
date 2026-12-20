"""Application configuration, resolved from the environment once at import time."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
CONFIG_DIR = BASE_DIR / "config"
MODELS_CONFIG_PATH = CONFIG_DIR / "models.yaml"


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (BASE_DIR / p)


@dataclass(frozen=True)
class AppSettings:
    engine_mode: str = field(default_factory=lambda: os.environ.get("HUMANFORGE_ENGINE", "auto").lower())
    data_dir: Path = field(default_factory=lambda: _env_path("HUMANFORGE_DATA_DIR", BASE_DIR / "data"))
    gpu_mode: str = field(default_factory=lambda: os.environ.get("HUMANFORGE_GPU_MODE", "dedicated").lower())
    allow_download: bool = field(
        default_factory=lambda: os.environ.get("HUMANFORGE_ALLOW_DOWNLOAD", "0").lower() in {"1", "true", "yes"}
    )
    host: str = field(default_factory=lambda: os.environ.get("HUMANFORGE_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("HUMANFORGE_PORT", "8787")))
    max_text_chars: int = field(default_factory=lambda: int(os.environ.get("HUMANFORGE_MAX_TEXT_CHARS", "200000")))
    log_level: str = field(default_factory=lambda: os.environ.get("HUMANFORGE_LOG_LEVEL", "info"))

    @property
    def settings_file(self) -> Path:
        return self.data_dir / "settings.json"

    @property
    def history_db(self) -> Path:
        return self.data_dir / "history.db"

    @property
    def model_cache(self) -> Path:
        hf_home = os.environ.get("HF_HOME")
        return Path(hf_home).expanduser() if hf_home else self.data_dir / "models"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)


settings = AppSettings()
