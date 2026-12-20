"""Host/GPU introspection without importing torch (keeps demo mode light)."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
from functools import lru_cache


@lru_cache(maxsize=1)
def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def gpu_info() -> list[dict]:
    """Parse nvidia-smi. Returns [] on machines without NVIDIA GPUs."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if out.returncode != 0:
            return []
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mb": int(float(parts[2])),
                    "memory_used_mb": int(float(parts[3])),
                    "memory_free_mb": int(float(parts[4])),
                    "utilization": int(float(parts[5])),
                }
            )
        return gpus
    except Exception:
        return []


def gpu_diagnostics() -> dict:
    """Fresh NVIDIA telemetry, with an explicit failure reason rather than CPU fiction."""
    executable = shutil.which("nvidia-smi")
    gpus = gpu_info()
    reason = None
    if not executable:
        reason = "nvidia-smi is unavailable. In Kaggle, select Settings > Accelerator > GPU T4 x2, then restart the session."
    elif not gpus:
        reason = "nvidia-smi returned no usable GPU telemetry. Check the notebook accelerator and NVIDIA driver output."
    else:
        reason = "GPU hardware is visible. Zero utilisation when idle does not mean zero GPUs; load a model to allocate VRAM."
    return {"gpus": gpus, "gpu_count": len(gpus), "nvidia_smi": bool(executable),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "message": reason}


def system_info() -> dict:
    gpus = gpu_info()
    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_available": torch_available(),
        "cuda_available": bool(gpus),
        "gpu_count": len(gpus),
        "gpus": gpus,
    }
