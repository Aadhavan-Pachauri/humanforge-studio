#!/usr/bin/env bash
# Full custom-humanizer training pipeline for a cloud GPU box (Colab T4/Kaggle).
# Safe to re-run: each phase skips nothing, but checkpoints overwrite in place.
#
#   python3 build dataset -> SFT phase 1 (mixed) -> phase 2 (goHumanize)
#   -> RNN refiner -> phase 4 (SciDet-Bench restructuring)
set -e
cd "$(dirname "$0")/.."

echo "==> [0/5] building the SFT dataset (downloads goHumanize + jialinyyzz if missing)"
if [[ -f data/finetuned/.phase4_done && -f data/finetuned/rnn-humanizer-t5-base/rnn_refiner.pt ]]; then
  echo "==> All phases already complete (phase markers present). Nothing to train."
  echo CLOUD_PIPELINE_DONE
  exit 0
fi
python3 scripts/build_humanizer_sft_dataset.py

if [[ ! -f data/training_data/humanizer_sft_gohumanize_train.jsonl ]]; then
  python3 - <<'PY'
import json
rows = [json.loads(line) for line in open("data/training_data/humanizer_sft_train.jsonl", encoding="utf-8") if line.strip()]
go = [r for r in rows if r.get("source", "").startswith("gohumanize")]
with open("data/training_data/humanizer_sft_gohumanize_train.jsonl", "w", encoding="utf-8") as fh:
    for r in go:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"goHumanize phase-2 slice: {len(go)} rows")
PY
fi

echo "==> [1/5] SFT phase 1 (mixed 4.3k pairs)"
if [[ -f data/finetuned/.phase1_done ]]; then
  echo "    already done (marker present)"
else
  python3 scripts/finetune_flan_t5_base_humanizer.py --epochs 1 --output data/finetuned/flan-t5-base-humanizer \
    && touch data/finetuned/.phase1_done
fi

echo "==> [2/5] SFT phase 2 (goHumanize modern-human pairs)"
if [[ -f data/finetuned/.phase2_done ]]; then
  echo "    already done (marker present)"
else
  python3 scripts/finetune_flan_t5_base_humanizer.py --epochs 1 --lr 1.5e-4 \
    --init-from data/finetuned/flan-t5-base-humanizer \
    --train-file data/training_data/humanizer_sft_gohumanize_train.jsonl \
    --output data/finetuned/flan-t5-base-humanizer \
    && touch data/finetuned/.phase2_done
fi

echo "==> [3/5] RNN refiner SFT (voice/strength/temperature controls)"
if [[ -f data/finetuned/.rnn_done && -f data/finetuned/rnn-humanizer-t5-base/rnn_refiner.pt ]]; then
  echo "    already done (marker present)"
else
  python3 scripts/train_rnn_refiner.py --output data/finetuned/rnn-humanizer-t5-base \
    && touch data/finetuned/.rnn_done
fi

if [[ -f data/training_data/humanizer_phase4_restructure.jsonl ]]; then
  echo "==> [4/5] SFT phase 4 (SciDet-Bench restructuring, 6 humanizer systems)"
  if [[ -f data/finetuned/.phase4_done ]]; then
    echo "    already done (marker present)"
  else
    python3 scripts/finetune_flan_t5_base_humanizer.py --epochs 1 --lr 2e-4 \
      --init-from data/finetuned/flan-t5-base-humanizer \
      --train-file data/training_data/humanizer_phase4_restructure.jsonl \
      --output data/finetuned/flan-t5-base-humanizer \
      && touch data/finetuned/.phase4_done
  fi
else
  echo "==> [4/5] phase-4 file missing; skipping (upload humanizer_phase4_restructure.jsonl first)"
fi

echo "==> [5/5] verifying checkpoint files"
ls -lh data/finetuned/flan-t5-base-humanizer/model.safetensors data/finetuned/rnn-humanizer-t5-base/rnn_refiner.pt
echo CLOUD_PIPELINE_DONE
