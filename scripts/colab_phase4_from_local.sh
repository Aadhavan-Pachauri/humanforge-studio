#!/usr/bin/env bash
# Phase-4 restructuring SFT on Colab, starting from the LOCAL custom SFT model.
#
# Prerequisite: model.safetensors must already be uploaded to
#   data/finetuned/flan-t5-base-humanizer/model.safetensors
# (done via the agent bridge /upload endpoint)
#
# Run in ONE Colab cell (T4 GPU):
#   !bash /content/humanforge-studio/scripts/colab_phase4_from_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data/training_data data/finetuned logs

MODEL_DIR="data/finetuned/flan-t5-base-humanizer"
if [[ ! -f "$MODEL_DIR/model.safetensors" ]]; then
  echo "ERROR: $MODEL_DIR/model.safetensors not found." >&2
  echo "Upload it first via the agent bridge /upload endpoint." >&2
  exit 1
fi
echo "==> Base model found: $(ls -lh "$MODEL_DIR/model.safetensors" | awk '{print $5, $9}')"

echo "==> [1/5] Installing deps"
python3 -m pip install -q -r requirements.txt 2>&1 | tail -2 || true
python3 -m pip install -q datasets pyarrow pandas 2>&1 | tail -1 || true

echo "==> [2/5] Downloading SciDet-Bench parquets"
python3 - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
for name in ("ai-attack", "ai"):
    p = hf_hub_download("SpeedAI-Lab/SciDet-Bench", f"data/{name}.parquet", repo_type="dataset", local_dir="data/training_data")
    shutil.copyfile(p, f"data/training_data/scidet_{name}.parquet")
    print(f"  scidet_{name}.parquet ok")
PY

echo "==> [3/7] Building SciDet + PAWS restructuring dataset"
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

echo "==> [4/5] Running the PAWS paraphrasing SFT (1 epoch, ~10 min on T4)"
# This CONTINUES from the local model (which already has phases 1+2+SciDet done)
# and adds the PAWS human->human paraphrase learning on top.
python3 scripts/finetune_flan_t5_base_humanizer.py \
  --epochs 1 \
  --lr 1.5e-4 \
  --batch 4 \
  --token-budget 2048 \
  --grad-accum 4 \
  --max-in 320 \
  --max-out 320 \
  --init-from "$MODEL_DIR" \
  --train-file data/training_data/humanizer_phase4b_paws.jsonl \
  --output "$MODEL_DIR" \
  2>&1 | tail -12

echo "==> [5/5] Model saved:"
# This CONTINUES from the local model (which already has phases 1+2+4 SciDet done)
# and adds the PAWS paraphrase learning on top.
echo "==> [5/5] Model saved:"
ls -lh "$MODEL_DIR/model.safetensors"

echo "==> Starting download tunnel"
if [[ ! -x third_party/cloudflared ]]; then
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o third_party/cloudflared
  chmod +x third_party/cloudflared
fi
cd "$MODEL_DIR"
nohup python3 -m http.server 8888 > /dev/null 2>&1 &
cd "$ROOT"
nohup third_party/cloudflared tunnel --url http://127.0.0.1:8888 --no-autoupdate > logs/tunnel.log 2>&1 &
sleep 6
DL_URL="$(grep -Eo 'https://[-a-z0-9]+\.trycloudflare\.com' logs/tunnel.log | head -1 || true)"

cat <<EOF

================================================================
Restructuring SFT COMPLETE.

Download the fine-tuned model:
  model.safetensors: ${DL_URL}/model.safetensors
  config.json:       ${DL_URL}/config.json
  tokenizer.json:    ${DL_URL}/tokenizer.json

Training report:
$(python3 -c "import json; d=json.load(open('$MODEL_DIR/finetune-report.json')); [print(f'  {k}: {v}') for k,v in d.get('history',[{}])[-1].items()]" 2>/dev/null || echo '  (see finetune-report.json)')
================================================================
EOF
