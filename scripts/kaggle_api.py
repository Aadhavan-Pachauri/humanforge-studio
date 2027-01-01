#!/usr/bin/env python3
"""Minimal Kaggle API client using the new-style KGAT bearer token.

Subcommands (all speak to https://www.kaggle.com/api/v1):
  status <kernel-slug>            -> run status + message
  log <kernel-slug>               -> run log text
  output-list <kernel-slug>       -> output files of the latest version
  output-download <kernel-slug> <dest-dir> -> download output files
  push <metadata-json>            -> create a new kernel version (save & run)
  datasets-create <owner-slug> <title> <dir> <text> -> version a dataset
"""

from __future__ import annotations

import base64
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://www.kaggle.com/api/v1"
# Per the user's explicit instruction the KGAT token lives in code, not in
# Kaggle secrets. Treat it as a credential: if it ever leaks, rotate it at
# kaggle.com -> Settings -> API.
TOKEN_FILE = ROOT / "scripts/kaggle_token.json"
DEFAULT_TOKEN = "KGAT_603f0c933f3385ae3a08d507ae2db38d"
OWNER = "dakshpachauri12344"


def token() -> str:
    if TOKEN_FILE.is_file():
        data = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
        return str(data.get("token", DEFAULT_TOKEN))
    return DEFAULT_TOKEN


def _request(path: str, *, method: str = "GET", body: dict | None = None, raw: bool = False):
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {token()}",
            "Content-Type": "application/json",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    if raw:
        return payload
    return json.loads(payload) if payload else {}


def kernels_push(slug: str, title: str, code_path: str, *, accelerator: str = "tpu",
                 datasets_in: list[str] | None = None, kernel_sources: list[str] | None = None) -> dict:
    code = Path(code_path).read_text(encoding="utf-8")
    body = {
        "ID": f"{OWNER}/{slug}",
        "TITLE": title,
        "CODE_FILE": "humanforge_train.py",
        "KERNEL_FILE": base64.b64encode(code.encode()).decode(),
        "LANGUAGE": "python",
        "KERNEL_TYPE": "script",
        "IS_PRIVATE": False,
        "ENABLE_GPU": accelerator == "gpu",
        "ENABLE_TPU": accelerator == "tpu",
        "ENABLE_INTERNET": True,
        "DATASET_SOURCES": datasets_in or [],
        "KERNEL_SOURCES": kernel_sources or [],
    }
    return _request("/kernels/push", method="POST", body=body)


def kernels_status(slug: str) -> dict:
    return _request(f"/kernels/status?script={OWNER}/{slug}")


def kernels_log(slug: str) -> str:
    payload = _request(f"/kernels/output?script={OWNER}/{slug}", raw=False)
    return str(payload)


def kernels_output_download(slug: str, dest: Path) -> list[str]:
    listing = _request(f"/kernels/output?script={OWNER}/{slug}")
    files = [f["name"] for f in listing.get("files", [])]
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    for name in files:
        payload = _request(f"/kernels/output?script={OWNER}/{slug}&file={name}", raw=True)
        out = dest / Path(name).name
        out.write_bytes(payload)
        saved.append(str(out))
    return saved


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    cmd, *rest = sys.argv[1:]
    if cmd == "push" and rest:
        slug, title, code_path = rest[0], rest[1], rest[2]
        accelerator = rest[3] if len(rest) > 3 else "tpu"
        print(json.dumps(kernels_push(slug, title, code_path, accelerator=accelerator), indent=2))
    elif cmd == "status" and rest:
        print(json.dumps(kernels_status(rest[0]), indent=2))
    elif cmd == "output-download" and len(rest) >= 2:
        for path in kernels_output_download(rest[0], Path(rest[1])):
            print(path)
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
