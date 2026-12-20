"""Model registry, on-demand downloads and download-job tracking."""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.config import MODELS_CONFIG_PATH, settings

_DISPLAY = {
    "humanizer": "Mistral Nemo 12B Instruct",
    "detector": "DeBERTa AI-text detector",
    "detector.llm_judge": "Mistral Nemo 12B judge",
    "meaning": "MiniLM meaning encoder",
    "grammar": "Bonsai 4B · grammar",
    "summarizer": "Bonsai 8B · summarizer",
    "writer": "Bonsai 8B · writer",
    "bonsai": "Bonsai 8B · PrismML (shared)",
}


@dataclass
class ModelSpec:
    key: str
    repo: str
    spec: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return _DISPLAY.get(self.key, self.repo.split("/")[-1])

    @property
    def role(self) -> str:
        return str(self.spec.get("role") or ("generator" if "humanizer" in self.key else "discriminator"))

    @property
    def size_gb(self) -> float | None:
        v = self.spec.get("size_gb")
        return float(v) if v is not None else None

    @property
    def download_gb(self) -> float | None:
        v = self.spec.get("download_gb", self.spec.get("size_gb"))
        return float(v) if v is not None else None


def _load_yaml() -> dict:
    if not MODELS_CONFIG_PATH.exists():
        return {}
    with open(MODELS_CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def iter_specs() -> list[ModelSpec]:
    raw = _load_yaml()
    out: list[ModelSpec] = []
    for key, value in raw.items():
        if not isinstance(value, dict) or "id" not in value:
            continue
        env_key = "HUMANFORGE_" + key.upper().replace(".", "_") + "_MODEL"
        repo = os.environ.get(env_key, value["id"])
        out.append(ModelSpec(key=key, repo=repo, spec=value))
        nested = value.get("llm_judge")
        if isinstance(nested, dict) and "id" in nested:
            jkey = f"{key}.llm_judge"
            jenv = "HUMANFORGE_" + jkey.upper().replace(".", "_") + "_MODEL"
            out.append(ModelSpec(key=jkey, repo=os.environ.get(jenv, nested["id"]), spec=nested))
    return out


def get_spec(key: str) -> ModelSpec:
    for spec in iter_specs():
        if spec.key == key:
            return spec
    raise KeyError(f"Unknown model key: {key}")


def hf_cache_dir() -> Path:
    return settings.model_cache


def repo_cache_path(repo: str) -> Path:
    return hf_cache_dir() / ("models--" + repo.replace("/", "--"))


def is_downloaded(repo: str) -> bool:
    base = repo_cache_path(repo)
    snapshots = base / "snapshots"
    if not snapshots.is_dir():
        return False
    for snap in snapshots.iterdir():
        if (snap / "config.json").exists():
            return True
        # GGUF-only repos (Bonsai) have no config.json; a .gguf file is enough.
        if any(p.suffix == ".gguf" for p in snap.iterdir()):
            return True
    return False


def model_status() -> list[dict]:
    rows = []
    for spec in iter_specs():
        rows.append(
            {
                "key": spec.key,
                "name": spec.name,
                "role": spec.role,
                "repo": spec.repo,
                "params_b": spec.spec.get("params_b"),
                "quantization": spec.spec.get("quantization"),
                "size_gb": spec.size_gb,
                "download_gb": spec.download_gb,
                "license": spec.spec.get("license"),
                "downloaded": is_downloaded(spec.repo),
                "file": spec.spec.get("file"),
                "backend": spec.spec.get("backend"),
                "notes": " ".join(str(spec.spec.get("notes", "")).split()),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Download jobs
# ---------------------------------------------------------------------------


class DownloadJobs:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._threads: dict[str, threading.Thread] = {}

    def start(self, keys: list[str]) -> dict:
        if not settings.allow_download:
            raise PermissionError(
                "Runtime downloads are disabled. Start with ./run.sh --download-models "
                "or set HUMANFORGE_ALLOW_DOWNLOAD=1."
            )
        specs = []
        for key in keys:
            try:
                specs.append(get_spec(key))
            except KeyError:
                continue
        if not specs:
            raise ValueError("No valid model keys requested.")
        job_id = "dl_" + uuid.uuid4().hex[:10]
        job = {
            "id": job_id,
            "status": "queued",
            "keys": [s.key for s in specs],
            "repos": [s.repo for s in specs],
            "message": "Queued",
            "started_at": time.time(),
            "finished_at": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        thread = threading.Thread(target=self._run, args=(job_id, specs), daemon=True)
        self._threads[job_id] = thread
        thread.start()
        return job

    def _run(self, job_id: str, specs: list[ModelSpec]) -> None:
        self._update(job_id, status="running", message="Downloading weights from Hugging Face")
        try:
            from huggingface_hub import hf_hub_download, snapshot_download  # lazy: optional

            for spec in specs:
                filename = spec.spec.get("file")
                if filename:
                    hf_hub_download(
                        repo_id=spec.repo,
                        filename=str(filename),
                        cache_dir=str(hf_cache_dir()),
                        token=os.environ.get("HF_TOKEN") or None,
                    )
                else:
                    snapshot_download(
                        repo_id=spec.repo,
                        cache_dir=str(hf_cache_dir()),
                        token=os.environ.get("HF_TOKEN") or None,
                        resume_download=True,
                    )
            self._update(job_id, status="completed", message="All requested models are ready")
        except Exception as exc:  # noqa: BLE001 -- surfaced to the UI
            self._update(job_id, status="failed", message="Download failed", error=str(exc))
        finally:
            with self._lock:
                job = self._jobs.get(job_id)
                if job:
                    job["finished_at"] = time.time()

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list(self) -> list[dict]:
        with self._lock:
            return sorted(
                (dict(j) for j in self._jobs.values()),
                key=lambda j: j["started_at"],
                reverse=True,
            )[:20]


download_jobs = DownloadJobs()
