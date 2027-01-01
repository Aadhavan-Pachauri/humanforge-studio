#!/usr/bin/env python3
"""HumanForge training kernel for Kaggle (TPU v3-8 / T4 / CPU auto-detect).

Runs the full custom-humanizer pipeline with Kaggle-native persistence:

  * device auto-detect: torch_xla TPU -> CUDA -> CPU
  * XLA-safe training loop: fixed-shape 288-token padding, one compile,
    xm.mark_step() per optimizer step, no gradient checkpointing on TPU
  * persistence: snapshots the whole training state (checkpoints, phase
    markers, datasets, logs) into /kaggle/working/humanforge-snapshot, which
    Kaggle saves automatically as the kernel version's output. The next run
    mounts that output as an input dataset and resumes from the markers.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/kaggle/working/humanforge-studio")
SNAPSHOT = Path("/kaggle/working/humanforge-snapshot")
INPUT_CANDIDATES = [
    Path("/kaggle/input/humanforge-train/humanforge-snapshot"),
    Path("/kaggle/input/humanforge-train"),
]
REPO = "https://github.com/Aadhavan-Pachauri/humanforge-studio.git"
TOKEN_BEARER = "KGAT_603f0c933f3385ae3a08d507ae2db38d"  # rotate at kaggle.com if leaked


def sh(cmd: str, **kwargs):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(["bash", "-lc", cmd], shell=False, **kwargs)


def log(msg: str) -> None:
    print(f"[humanforge] {msg}", flush=True)


def detect_device():
    try:
        import torch_xla.core.xla_model as xm

        device = xm.xla_device()
        log(f"XLA device detected: {device}")
        return "xla", device
    except Exception as exc:  # noqa: BLE001
        log(f"XLA unavailable ({type(exc).__name__}: {str(exc)[:120]})")
    import torch

    if torch.cuda.is_available():
        log(f"CUDA device: {torch.cuda.get_device_name(0)}")
        return "cuda", torch.device("cuda")
    log("No TPU/CUDA found; falling back to CPU.")
    return "cpu", torch.device("cpu")


def restore_snapshot() -> None:
    for candidate in INPUT_CANDIDATES:
        if candidate.is_dir():
            snapshot_tar = candidate / "humanforge-snapshot.tar.gz"
            if snapshot_tar.is_file():
                log(f"Restoring snapshot: {snapshot_tar}")
                sh(f"tar xzf '{snapshot_tar}' -C /kaggle/working")
                return
            if (candidate / "markers.json").is_file():
                log(f"Restoring raw snapshot dir: {candidate}")
                shutil.copytree(candidate, SNAPSHOT, dirs_exist_ok=True)
                return
    log("No previous snapshot found; starting from scratch.")


def save_snapshot() -> None:
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    files = [
        "data/finetuned",
        "data/training_data",
        "logs/train.log",
    ]
    for rel in files:
        src = ROOT / rel
        if src.exists():
            dst = SNAPSHOT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True) if dst.is_dir() else dst.unlink(missing_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=src.is_dir())
    markers = {p.name: True for p in (ROOT / "data/finetuned").glob(".phase*_done")}
    markers["rnn_done"] = (ROOT / "data/finetuned/.rnn_done").exists()
    (SNAPSHOT / "markers.json").write_text(json.dumps(markers, indent=2), encoding="utf-8")
    log(f"Snapshot saved: {SNAPSHOT} ({sum(1 for _ in SNAPSHOT.rglob('*'))} entries)")


def env_setup(device_kind: str) -> None:
    log("Cloning/updating the repo")
    if not (ROOT / ".git").is_dir():
        sh(f"git clone {REPO} '{ROOT}'")
    os.chdir(ROOT)
    sh("git pull -q || true")
    log("Installing Python deps")
    sh("pip install -q -r requirements.txt 2>&1 | tail -2 || true")
    if device_kind == "xla":
        sh("pip install -q 'datasets' 2>&1 | tail -1 || true")
    else:
        sh("pip install -q datasets 2>&1 | tail -1 || true")


def extra_training_data(device_kind: str) -> None:
    # SciDet-Bench parquets (MIT) for the restructuring phase.
    target = ROOT / "data/training_data"
    target.mkdir(parents=True, exist_ok=True)
    if not (target / "scidet_ai_attack.parquet").is_file():
        log("Fetching SciDet-Bench parquets")
        sh(
            "python3 - <<'PY'\n"
            "from huggingface_hub import hf_hub_download\n"
            "for name in ('ai-attack', 'ai'):\n"
            "    p = hf_hub_download('SpeedAI-Lab/SciDet-Bench', f'data/{name}.parquet', repo_type='dataset', local_dir='data/training_data')\n"
            "    import pathlib, shutil\n"
            "    shutil.copyfile(p, f'data/training_data/scidet_{name}.parquet')\n"
            "print('scidet parquets ok')\n"
            "PY",
            check=False,
        )
    # PAWS human->human paraphrases.
    if not (target / "humanizer_phase4b_paws.jsonl").is_file():
        log("Building PAWS slice")
        sh("python3 scripts/build_phase4_paws.py 2>&1 | tail -3", check=False)
    # Phase 4 combined file.
    if not (target / "humanizer_phase4_restructure.jsonl").is_file():
        sh(
            "python3 - <<'PY'\n"
            "import json, random, pathlib\n"
            "root = pathlib.Path('data/training_data')\n"
            "sci = [json.loads(l) for l in open(root / 'humanizer_phase4_restructure.jsonl', encoding='utf-8')] if (root / 'humanizer_phase4_restructure.jsonl').exists() else []\n"
            "paws = [json.loads(l) for l in open(root / 'humanizer_phase4b_paws.jsonl', encoding='utf-8')] if (root / 'humanizer_phase4b_paws.jsonl').exists() else []\n"
            "combined = sci + paws\n"
            "random.Random(7).shuffle(combined)\n"
            "with open(root / 'humanizer_phase4_restructure.jsonl', 'w', encoding='utf-8') as f:\n"
            "    for r in combined:\n"
            "        f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n"
            "print('phase4 combined:', len(combined), '| sci', len(sci), '| paws', len(paws))\n"
            "PY",
            check=False,
        )


def xla_patch_trainer() -> None:
    """Patch the finetune trainer for XLA: fixed shapes, mark_step, no ckpt."""
    trainer = ROOT / "scripts/finetune_flan_t5_base_humanizer.py"
    text = trainer.read_text(encoding="utf-8")
    if "XLA_PATCHED" in text:
        return
    text = text.replace(
        "os.environ.setdefault(\"PYTORCH_MPS_HIGH_WATERMARK_RATIO\", \"0.75\")",
        "os.environ.setdefault(\"PYTORCH_MPS_HIGH_WATERMARK_RATIO\", \"0.75\")\n# XLA_PATCHED",
    )
    text = text.replace(
        'ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])',
        'ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "xla"])',
    )
    text = text.replace(
        '        elif torch.backends.mps.is_available():\n            device = torch.device("mps")\n        else:\n            device = torch.device("cpu")',
        '        elif torch.backends.mps.is_available():\n            device = torch.device("mps")\n        else:\n            device = torch.device("cpu")\n    if args.device == "xla":\n        import torch_xla.core.xla_model as xm\n\n        device = xm.xla_device()',
    )
    # Fixed-shape collate for XLA (one compile, no dynamic shapes).
    text = text.replace(
        "            batch = collate_indices(idxs, train_ex, pad_id, device)",
        "            import os as _os\n"
        "            batch = collate_indices(idxs, train_ex, pad_id, device)\n"
        "            if device.type == 'xla':\n"
        "                fixed = _os.environ.get('HUMANFORGE_XLA_LEN', '288')\n"
        "                for key, pad in ((\"input_ids\", pad_id), (\"attention_mask\", 0)):\n"
        "                    batch[key] = torch.nn.functional.pad(batch[key], (0, int(fixed) - batch[key].shape[1]))\n"
        "                lab = batch[\"labels\"]\n"
        "                batch[\"labels\"] = torch.nn.functional.pad(lab, (0, int(fixed) - lab.shape[1]), value=-100)",
    )
    # mark_step after every optimizer step; skip MPS watermarks on XLA.
    text = text.replace(
        "                opt.step()\n                sched.step()\n                opt.zero_grad(set_to_none=True)\n                step += 1",
        "                opt.step()\n                sched.step()\n                opt.zero_grad(set_to_none=True)\n                if device.type == 'xla':\n                    import torch_xla.core.xla_model as xm\n\n                    xm.mark_step()\n                step += 1",
    )
    text = text.replace(
        "    if not args.no_checkpointing:\n        try:\n            model.gradient_checkpointing_enable()",
        "    if not args.no_checkpointing and device.type != 'xla':\n        try:\n            model.gradient_checkpointing_enable()",
    )
    trainer.write_text(text, encoding="utf-8")
    log("Trainer patched for XLA")


def run_pipeline(device_kind: str) -> None:
    device_arg = "--device xla" if device_kind == "xla" else ""
    phases = [
        ("build", "python3 scripts/build_humanizer_sft_dataset.py 2>&1 | tail -4"),
        ("phase1", f"python3 scripts/finetune_flan_t5_base_humanizer.py --epochs 1 {device_arg} --no-checkpointing --output data/finetuned/flan-t5-base-humanizer 2>&1 | tail -4"),
        ("phase2", f"python3 scripts/finetune_flan_t5_base_humanizer.py --epochs 1 --lr 1.5e-4 {device_arg} --no-checkpointing --init-from data/finetuned/flan-t5-base-humanizer --train-file data/training_data/humanizer_sft_gohumanize_train.jsonl --output data/finetuned/flan-t5-base-humanizer 2>&1 | tail -4"),
        ("rnn", f"python3 scripts/train_rnn_refiner.py {device_arg} --output data/finetuned/rnn-humanizer-t5-base 2>&1 | tail -4"),
        ("phase4", f"python3 scripts/finetune_flan_t5_base_humanizer.py --epochs 1 --lr 2e-4 {device_arg} --no-checkpointing --init-from data/finetuned/flan-t5-base-humanizer --train-file data/training_data/humanizer_phase4_restructure.jsonl --output data/finetuned/flan-t5-base-humanizer 2>&1 | tail -4"),
    ]
    if device_kind == "xla":
        xla_patch_trainer()
    # The RNN trainer needs the same XLA treatment.
    if device_kind == "xla":
        rnn = ROOT / "scripts/train_rnn_refiner.py"
        text = rnn.read_text(encoding="utf-8")
        if "XLA_PATCHED" not in text:
            text = text.replace(
                'ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])',
                'ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "xla"])',
            )
            text = text.replace(
                '    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")',
                '    import torch_xla.core.xla_model as xm\n\n    device = xm.xla_device() if _os.environ.get("HUMANFORGE_TPU", "1") == "1" else torch.device("mps" if torch.backends.mps.is_available() else "cpu")',
            )
            text = text.replace(
                'import os\nimport random',
                'import os\nimport random\nimport os as _os',
            )
            text = text.replace(
                "                step += 1\n                if step % 10 == 0:",
                "                if device.type == 'xla':\n                    import torch_xla.core.xla_model as xm\n\n                    xm.mark_step()\n                step += 1\n                if step % 10 == 0:",
            )
            text = text.replace(
                'print(f"epoch {epoch+1} step {step} loss {avg:.4f} RSS {rss_mb():.0f} MB "',
                'print(f"epoch {epoch+1} step {step} loss {avg:.4f} RSS {rss_mb():.0f} MB ",\n                          end="")\n                    print(',
            )
            rnn.write_text(text, encoding="utf-8")
            log("RNN trainer patched for XLA")

    for name, cmd in phases:
        marker = ROOT / f"data/finetuned/.{name}_done"
        if marker.exists() and name != "build":
            log(f"Phase {name} already done (marker); skipping")
            continue
        log(f"=== PHASE {name} starting ===")
        sh(cmd, check=False)
        if name != "build":
            marker.touch()
        save_snapshot()
        log(f"=== PHASE {name} finished; snapshot saved ===")
    log("ALL_PHASES_DONE")


def main() -> int:
    device_kind, device = detect_device()
    log(f"Device: {device_kind}")
    restore_snapshot()
    env_setup(device_kind)
    extra_training_data(device_kind)
    run_pipeline(device_kind)
    save_snapshot()
    log("Kernel complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
