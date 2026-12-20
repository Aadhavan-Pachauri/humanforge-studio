from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# This CLI is invoked by file path, not -m: ensure the project package can
# be imported from Kaggle's Python regardless of the caller's directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models import manager


def main(keys: list[str]) -> int:
    if not keys:
        keys = ["humanizer", "detector"]
    specs = []
    for key in keys:
        try:
            spec = manager.get_spec(key)
            if not spec.repo:
                print(f"{key} has no checkpoint selected. Configure it before downloading.", file=sys.stderr)
                return 2
            specs.append(spec)
        except KeyError:
            print(f"Unknown model key: {key}", file=sys.stderr)
            return 2
    total_gb = sum((s.download_gb or 0) for s in specs)
    print("HumanForge model download")
    print("Cache:", manager.hf_cache_dir())
    for spec in specs:
        print(f"- {spec.key}: {spec.repo} ({spec.download_gb or '?'} GB download)")
    if total_gb:
        print(f"Total download: ~{total_gb:.1f} GB")
    print("This can take a while on the first run. Press Ctrl+C to cancel.\n")

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except Exception:
        print("huggingface_hub is not installed. Run ./run.sh --download-models", file=sys.stderr)
        return 1

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    started = time.time()
    for spec in specs:
        print(f"Downloading {spec.repo} ...", flush=True)
        filename = spec.spec.get("file")
        if filename:
            hf_hub_download(repo_id=spec.repo, filename=str(filename), revision=spec.spec.get("revision"), cache_dir=str(manager.hf_cache_dir()), token=os.environ.get("HF_TOKEN") or None)
        else:
            snapshot_download(repo_id=spec.repo, cache_dir=str(manager.hf_cache_dir()), token=os.environ.get("HF_TOKEN") or None, resume_download=True)
        print(f"Ready: {spec.key} ({'downloaded' if manager.is_downloaded(spec.repo) else 'check cache'})")
    print(f"\nDone in {time.time() - started:.1f}s. Start the app with ./run.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
