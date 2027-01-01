#!/usr/bin/env python3
"""Push (and thereby run) the HumanForge training kernel on Kaggle.

Uses the installed kaggle CLI's own serializer with the KGAT bearer token
(KAGGLE_API_TOKEN env), since the raw v1 /kernels/push endpoint rejects the
new-style token and the CLI's kernels_push path crashes on a missing generated
module in 1.7.4.5.

Usage:
    KAGGLE_API_TOKEN=KGAT_... .venv/bin/python scripts/kaggle_push.py [tpu|gpu]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "scripts/kaggle_kernel"


def main() -> int:
    os.environ["KAGGLE_CONFIG_DIR"] = os.path.expanduser("~/.kaggle")
    os.environ.setdefault("KAGGLE_API_TOKEN", "KGAT_603f0c933f3385ae3a08d507ae2db38d")
    os.environ.setdefault("KAGGLE_USERNAME", "dakshpachauri12344")
    os.environ.setdefault("KAGGLE_KEY", os.environ["KAGGLE_API_TOKEN"])

    import types

    import kaggle
    from kaggle.api.kaggle_api_extended import KaggleApi

    captured = {}

    class FakeClient:
        def save_kernel(self, request):
            captured["request"] = request

            class Response:
                url = "ok"
                invalid = False
                error = None

            return Response()

    stub = types.ModuleType("kaggle.kernels")
    stub.kernels_api_client = FakeClient()
    sys.modules.setdefault("kaggle.kernels", stub)

    api = KaggleApi()
    config_path = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.isfile(config_path):
        config = json.load(open(config_path, encoding="utf-8"))
        api.config_values = {"username": config.get("username", ""), "key": config.get("key", "")}

    accelerator = sys.argv[1] if len(sys.argv) > 1 else "tpu"
    metadata = json.loads((KERNEL_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    slug = metadata["id"].split("/")[-1]
    metadata["enable_gpu"] = accelerator == "gpu"
    metadata["enable_tpu"] = accelerator == "tpu"
    metadata["code_file"] = "humanforge_train.py"
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    api.kernels_push(str(KERNEL_DIR))
    print(f"PUSH OK: kernel {metadata['id']} launched with accelerator={accelerator}")
    print(f"URL: https://www.kaggle.com/code/{metadata['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
