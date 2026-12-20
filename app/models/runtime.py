"""Managed CUDA llama-server processes. No implicit CPU inference.

One managed generative model per GPU at a time. Model calls and eviction share
a per-GPU lock, so an active request cannot lose its model underneath it.
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from app.config import BASE_DIR, settings
from app.core.system import gpu_info
from app.engines.base import ModelNotReady
from app.models import manager


def server_binary() -> Path:
    return Path(os.environ.get("HUMANFORGE_LLAMA_SERVER_BIN", str(BASE_DIR / "third_party/llama.cpp/build/bin/llama-server")))


class RuntimePool:
    def __init__(self):
        self._guard = threading.RLock()
        self._gpu_locks: dict[int, threading.RLock] = {}
        self._rows: dict[str, dict] = {}

    def _gpu(self, key: str) -> int:
        return int(os.environ.get(f"HUMANFORGE_{key.upper()}_GPU", "0" if key in {"humanizer", "paraphraser"} else "1"))

    def _lock(self, gpu: int):
        with self._guard:
            return self._gpu_locks.setdefault(gpu, threading.RLock())

    def status(self, key: str) -> dict:
        with self._guard:
            row = dict(self._rows.get(key, {}))
        proc = row.pop("process", None)
        if proc and proc.poll() is not None and row.get("state") == "loaded":
            row.update(state="error", message=f"llama-server exited with code {proc.returncode}; inspect its log.")
        row.setdefault("state", "not_loaded")
        row.setdefault("gpu", self._gpu(key))
        row.setdefault("message", "No model process is loaded. Downloading weights does not load a model.")
        return row

    def _update(self, key: str, **fields):
        with self._guard:
            self._rows.setdefault(key, {}).update(fields)

    def load(self, key: str) -> dict:
        spec = manager.get_spec(key)
        if not spec.repo:
            raise ValueError("Choose the exact humanizer checkpoint and GGUF file first.")
        if spec.spec.get("backend") != "llama-cpp":
            raise ValueError("Managed Load supports GGUF models. Transformers models load on their first request.")
        with self._guard:
            if self.status(key)["state"] in {"loading", "queued", "loaded"}:
                return self.status(key)
            self._update(key, state="queued", message="Queued for CUDA model load.")
        def task():
            try:
                with self._lock(self._gpu(key)):
                    self._ensure(key)
            except Exception as exc:
                self._update(key, state="error", message=str(exc))
        threading.Thread(target=task, daemon=True).start()
        return self.status(key)

    def _ensure(self, key: str) -> str:
        spec = manager.get_spec(key)
        path = manager.downloaded_path(spec)
        if not spec.repo:
            raise ModelNotReady("No specialised humanizer is configured.", "Choose the exact repository and 2-bit GGUF file in Models & GPUs.")
        if path is None or path.suffix != ".gguf":
            raise ModelNotReady(f"The exact GGUF file for {key} is not downloaded.", "Download it in Models & GPUs first.")
        gpu = self._gpu(key)
        devices = gpu_info()
        if gpu not in {g["index"] for g in devices}:
            raise ModelNotReady(f"GPU {gpu} is not visible for {key}.", "Enable GPU T4 x2 in Kaggle. No CPU fallback was used.")
        binary = server_binary()
        if not binary.is_file():
            raise ModelNotReady("The CUDA Prism llama-server has not been built.", "Run bash scripts/build_prism_llama.sh on Kaggle, then retry Load.")
        row = self.status(key)
        if row["state"] == "loaded" and row.get("path") == str(path):
            return row["url"]
        # Evict only managed processes assigned to this GPU, never another
        # application's CUDA processes. Caller holds this GPU's request lock.
        for other in list(self._rows):
            if self._gpu(other) == gpu:
                self._stop(other)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        probe = subprocess.run([str(binary), "--list-devices"], env=env, capture_output=True, text=True, timeout=20)
        if probe.returncode or "CUDA" not in probe.stdout + probe.stderr:
            raise ModelNotReady("llama-server does not report a CUDA device.", "Rebuild the Prism backend with GGML_CUDA=ON. CPU inference is disabled here.")
        slot = [s.key for s in manager.iter_specs()].index(key)
        port = 18080 + slot
        context = int(os.environ.get(f"HUMANFORGE_{key.upper()}_CTX", "8192"))
        if not 1024 <= context <= 32768:
            raise ValueError("Context must be between 1024 and 32768 for the managed T4 runtime.")
        log_path = settings.data_dir / "runtime" / f"{key}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [str(binary), "--model", str(path), "--alias", key,
                   "--host", "127.0.0.1", "--port", str(port), "--n-gpu-layers", "999",
                   "--ctx-size", str(context), "--parallel", "1", "--flash-attn", "on",
                   "--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]
        self._update(key, state="loading", message=f"Loading weights on GPU {gpu}; validating GPU offload.", gpu=gpu,
                     path=str(path), context=context, log=str(log_path))
        with log_path.open("w") as logfile:
            proc = subprocess.Popen(command, env=env, stdout=logfile, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        log_path.with_suffix('.pid').write_text(str(proc.pid))
        url = f"http://127.0.0.1:{port}"
        self._update(key, process=proc, url=url, pid=proc.pid)
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        log = log_path.read_text(errors="replace")
                        # NVIDIA visibility alone is not proof that layers were
                        # offloaded. Require the backend's explicit load report.
                        import re
                        if not re.search(r"offloaded\s+[1-9]\d*(?:/\d+)?\s+layers?\s+to\s+GPU", log, re.I):
                            raise ModelNotReady("Server started, but GPU layer offload could not be verified.", "Check the runtime log; the CPU result will not be presented as GPU inference.")
                        self._update(key, state="loaded", message=f"Loaded on GPU {gpu}; GPU layer offload verified.", gpu_offload_verified=True)
                        return url
            except (urllib.error.URLError, TimeoutError):
                pass
            except Exception:
                self._stop(key)
                raise
            time.sleep(0.5)
        self._stop(key)
        tail = log_path.read_text(errors="replace")[-1800:]
        raise ModelNotReady(f"llama-server did not load {key}. {tail}", "Review the model filename, supported architecture, CUDA build, and free VRAM.")

    def chat(self, key: str, messages: list[dict], *, max_tokens: int = 1024, temperature: float = 0.2) -> str:
        with self._lock(self._gpu(key)):
            try:
                url = self._ensure(key)
                request = urllib.request.Request(url + "/v1/chat/completions", method="POST",
                    data=json.dumps({"model": key, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=600) as response:
                    result = json.load(response)
                output = result["choices"][0]["message"]["content"]
                if not isinstance(output, str) or not output.strip():
                    raise ValueError("Model returned no text.")
                return output.strip()
            except Exception as exc:
                self._update(key, state="error", message=str(exc))
                if isinstance(exc, ModelNotReady):
                    raise
                raise ModelNotReady(str(exc), "Inspect the runtime log in Models & GPUs.") from exc

    def _stop(self, key: str):
        with self._guard:
            proc = self._rows.get(key, {}).get("process")
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if proc:
            pidfile = settings.data_dir / 'runtime' / f'{key}.pid'
            if pidfile.exists() and pidfile.read_text().strip() == str(proc.pid):
                pidfile.unlink()
        self._update(key, state="not_loaded", message="Unloaded; VRAM released by the managed process.", process=None, gpu_offload_verified=False)

    def complete(self, key: str, prompt: str, *, max_tokens: int = 2048) -> str:
        """Author's native completion contract: EOS only, no chat templating."""
        with self._lock(self._gpu(key)):
            url = self._ensure(key)
            payload = {"prompt": prompt, "temperature": 1.0, "top_p": 0.95,
                       "top_k": 0, "min_p": 0, "repeat_penalty": 1.0,
                       "n_predict": max_tokens}
            request = urllib.request.Request(url + "/completion", method="POST",
                data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=900) as response:
                    data = json.load(response)
                output = data.get("content", "")
                if not output.strip():
                    raise ValueError("The humanizer returned no text.")
                if data.get("stopped_limit"):
                    raise ValueError("The rewrite hit its output limit. Use a shorter passage; truncated text was not accepted.")
                return output.strip()
            except Exception as exc:
                raise ModelNotReady(f"Native humanizer request failed: {exc}", "Inspect the runtime log and use the checkpoint's native prompt format.") from exc

    def unload(self, key: str) -> dict:
        manager.get_spec(key)
        with self._lock(self._gpu(key)):
            self._stop(key)
        return self.status(key)

    def shutdown(self):
        for key in list(self._rows):
            self._stop(key)


pool = RuntimePool()
atexit.register(pool.shutdown)
