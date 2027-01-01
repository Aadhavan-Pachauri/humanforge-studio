#!/usr/bin/env bash
# Phase-4 paraphrasing/restructuring SFT on Colab T4.
#
# Run in ONE Colab cell (Runtime > T4 GPU first):
#   !git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git /content/humanforge-studio
#   %cd /content/humanforge-studio
#   !bash scripts/colab_phase4_sft.sh
#
# What it does:
#   1. installs deps
#   2. downloads the base model (danibor/flan-t5-base-humanizer) from HF
#   3. downloads SciDet-Bench parquets + builds PAWS slice from HF
#   4. builds the combined restructuring dataset (SciDet 4k + PAWS 5k)
#   5. runs the SFT with 2 epochs (~20-25 min on T4)
#   6. starts a download tunnel for the fine-tuned model
#   7. prints the download URL
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data/training_data data/finetuned logs

echo "==> [1/7] Installing deps"
python3 -m pip install -q -r requirements.txt 2>&1 | tail -2 || true
python3 -m pip install -q datasets pyarrow pandas 2>&1 | tail -1 || true

echo "==> [2/7] Downloading the base model (danibor/flan-t5-base-humanizer)"
python3 - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("danibor/flan-t5-base-humanizer", cache_dir="data/models")
print("base model:", p)
PY

echo "==> [3/7] Downloading SciDet-Bench parquets"
python3 - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
for name in ("ai-attack", "ai"):
    p = hf_hub_download("SpeedAI-Lab/SciDet-Bench", f"data/{name}.parquet", repo_type="dataset", local_dir="data/training_data")
    shutil.copyfile(p, f"data/training_data/scidet_{name}.parquet")
    print(f"  scidet_{name}.parquet ok")
PY

echo "==> [4/7] Building SciDet + PAWS restructuring dataset"
python3 scripts/build_phase4_restructure.py 2>&1 | tail -4
python3 scripts/build_phase4_paws.py 2>&1 | tail -4
python3 - <<'PY'
import json, random
root = "data/training_data"
sci = [json.loads(l) for l in open(f"{root}/humanizer_phase4_restructure.jsonl") if l.strip()]
paws = [json.loads(l) for l in open(f"{root}/humanizer_phase4b_paws.jsonl") if l.strip()]
combined = sci + paws
random.Random(7).shuffle(combined)
with open(f"{root}/humanizer_phase4_full.jsonl", "w") as f:
    for r in combined:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"phase4 full dataset: {len(combined)} pairs (sci {len(sci)} + paws {len(paws)})")
PY

echo "==> [5/7] Running the restructuring SFT (2 epochs, ~20-25 min on T4)"
python3 scripts/finetune_flan_t5_base_humanizer.py \
  --epochs 2 \
  --lr 2e-4 \
  --batch 4 \
  --token-budget 2048 \
  --grad-accum 4 \
  --max-in 320 \
  --max-out 320 \
  --train-file data/training_data/humanizer_phase4_full.jsonl \
  --output data/finetuned/paraphrase-sft-model \
  2>&1 | tail -12

echo "==> [6/7] Model saved:"
ls -lh data/finetuned/paraphrase-sft-model/model.safetensors
cp data/finetuned/paraphrase-sft-model/finetune-report.json data/finetuned/paraphrase-sft-model/report.json 2>/dev/null || true

echo "==> [7/7] Starting download tunnel"
if [[ ! -x third_party/cloudflared ]]; then
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o third_party/cloudflared
  chmod +x third_party/cloudflared
fi
cd data/finetuned/paraphrase-sft-model
nohup python3 -m http.server 8888 > /dev/null 2>&1 &
cd "$ROOT"
nohup third_party/cloudflared tunnel --url http://127.0.0.1:8888 --no-autoupdate > logs/tunnel.log 2>&1 &
sleep 6
DL_URL="$(grep -Eo 'https://[-a-z0-9]+\.trycloudflare\.com' logs/tunnel.log | head -1 || true)"

cat <<EOF

================================================================
Phase-4 restructuring SFT COMPLETE.

Download the fine-tuned model:
  model.safetensors: ${DL_URL}/model.safetensors
  config.json:       ${DL_URL}/config.json
  tokenizer:         ${DL_URL}/tokenizer.json

Example download:
  curl -o model.safetensors "${DL_URL}/model.safetensors"

Training report:
$(cat data/finetuned/paraphrase-sft-model/finetune-report.json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); [print(f'  {k}: {v}') for k,v in d.get('history',[{}])[-1].items()]" 2>/dev/null || echo '  (see finetune-report.json)')
================================================================
EOF
