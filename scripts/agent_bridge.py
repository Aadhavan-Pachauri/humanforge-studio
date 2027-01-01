"""Token-protected agent bridge: lets a trusted agent run commands on the box.

Endpoints (all require the X-Agent-Token header):
  GET  /status                 -> host, GPU, disk, uptime summary
  POST /run                    -> {"cmd": "...", "timeout": 600, "background": false}
  GET  /log?path=rel&tail=200  -> last N lines of a log file (relative to repo)
  POST /upload                 -> multipart(file=..., path=relative/path.bin)
  GET  /download?path=rel      -> file download

This is an intentional, explicitly-requested remote-control bridge for the
user's own Colab/Kaggle box. Keep the token private.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles  # noqa: F401  (uvicorn needs it bundled)

ROOT = Path(__file__).resolve().parents[1]
AGENT_TOKEN = os.environ.get("AGENT_TOKEN", "").strip()
LOG_DIR = ROOT / "logs" / "agent"

app = FastAPI(title="HumanForge agent bridge", docs_url=None, redoc_url=None)


def _auth(request) -> None:
    if not AGENT_TOKEN:
        raise HTTPException(status_code=503, detail="AGENT_TOKEN is not set; bridge is disabled.")
    if request.headers.get("x-agent-token") != AGENT_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Agent-Token header.")


@app.get("/status")
def status(request: Request):
    _auth(request)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    ).stdout.strip() if shutil.which("nvidia-smi") else "no nvidia-smi"
    disk = shutil.disk_usage(ROOT)
    return {
        "host": os.uname().nodename,
        "cwd": str(ROOT),
        "gpu": gpu,
        "disk_free_gb": round(disk.free / 1e9, 1),
        "python": os.sys.version.split()[0],
    }


@app.post("/run")
def run(request: Request, payload: dict):
    _auth(request)
    cmd = str((payload or {}).get("cmd", "")).strip()
    if not cmd:
        raise HTTPException(status_code=422, detail="cmd is required")
    timeout = min(1800, int((payload or {}).get("timeout", 900) or 900))
    background = bool((payload or {}).get("background", False))
    cwd = ROOT / str((payload or {}).get("cwd", ".") or ".")
    if not cwd.is_absolute():
        cwd = (ROOT / cwd).resolve()
    if not str(cwd).startswith(str(ROOT)):
        cwd = ROOT
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    if background:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        job_id = f"bg_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        log_path = LOG_DIR / f"{job_id}.log"
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                ["bash", "-lc", cmd], cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=env, start_new_session=True,
            )
        return {"id": job_id, "pid": proc.pid, "log": str(log_path.relative_to(ROOT))}
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd], cwd=str(cwd), capture_output=True, text=True,
            timeout=timeout, env=env,
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-200_000:],
            "stderr": proc.stderr[-60_000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {"exit_code": 124, "stdout": (exc.stdout or b"").decode(errors="replace")[-100_000:],
                "stderr": f"timed out after {timeout}s"}


@app.get("/log")
def log(request: Request, path: str, tail: int = 200):
    _auth(request)
    target = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    if not str(target).startswith(str(ROOT)):
        raise HTTPException(status_code=422, detail="path must stay inside the repo")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="log file not found")
    lines = target.read_text(errors="replace").splitlines()[-max(1, min(2000, tail)):]
    return {"path": str(target.relative_to(ROOT)), "lines": lines}


@app.post("/upload")
def upload(request: Request, file: UploadFile = File(...), path: str = Form("")):  # noqa: B008
    _auth(request)
    rel = (path or f"uploads/{file.filename}").strip()
    target = (ROOT / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
    if not str(target).startswith(str(ROOT)):
        raise HTTPException(status_code=422, detail="path must stay inside the repo")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"saved": str(target.relative_to(ROOT)), "bytes": target.stat().st_size}


@app.get("/download")
def download(request: Request, path: str):
    _auth(request)
    target = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    if not str(target).startswith(str(ROOT)):
        raise HTTPException(status_code=422, detail="path must stay inside the repo")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target, filename=target.name)
