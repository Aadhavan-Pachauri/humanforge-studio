#!/usr/bin/env bash
# HumanForge connected cloud box (Google Colab / Kaggle T4).
#
# Run in a Colab cell (Runtime > Change runtime type > T4 GPU first):
#   !git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git /content/humanforge-studio
#   %cd /content/humanforge-studio
#   !bash scripts/colab_setup.sh
#
# What it does:
#   1. installs the Python deps that Colab does not ship (torch stays)
#   2. starts the HumanForge API + a Cloudflare quick tunnel -> public URL
#   3. protects every /api call with a random X-HumanForge-Token header
#   4. trains the custom humanizer on the GPU in the background
#      (data build -> T5 SFT phase 1 -> phase 2 -> RNN refiner); the running
#      API picks new checkpoints up automatically, no restart needed
#   5. prints the URL + token to paste back to your agent
#
# This is the API box (curl-friendly). For the full website with the design
# editor, use ./run.sh --cloud instead (heavier: HyCanvas + Postgres + Go).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data logs third_party

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: no NVIDIA GPU visible. In Colab use Runtime > Change runtime type > T4 GPU." >&2
fi

echo "==> Installing Python dependencies"
python3 -m pip install -q -r requirements.txt 2>&1 | tail -2 || true

CLOUD_TOKEN="${HUMANFORGE_CLOUD_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')}"

# Stop previous instances from an earlier cell run.
pkill -f "uvicorn app.main:app" 2>/dev/null || true
pkill -f "cloudflared tunnel --url http://127.0.0.1:8787" 2>/dev/null || true
sleep 1
: > logs/cloud-box.pids

echo "==> Starting the HumanForge API (token-protected)"
HUMANFORGE_ENGINE="${HUMANFORGE_ENGINE:-real}" HUMANFORGE_CLOUD_TOKEN="$CLOUD_TOKEN" \
  nohup python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8787 > logs/writer.log 2>&1 &
echo $! >> logs/cloud-box.pids

if [[ ! -x third_party/cloudflared ]] && ! command -v cloudflared >/dev/null 2>&1; then
  echo "==> Fetching cloudflared"
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o third_party/cloudflared
  chmod +x third_party/cloudflared
fi
CLOUDFLARED="$(command -v cloudflared || echo "$ROOT/third_party/cloudflared")"
nohup "$CLOUDFLARED" tunnel --url http://127.0.0.1:8787 --no-autoupdate > logs/cloudflared.log 2>&1 &
echo $! >> logs/cloud-box.pids

PUBLIC_URL=""
for _ in {1..90}; do
  PUBLIC_URL="$(grep -Eo 'https://[-a-z0-9]+\.trycloudflare\.com' logs/cloudflared.log | head -1 || true)"
  [[ -n "$PUBLIC_URL" ]] && break
  kill -0 "$(head -n1 logs/cloud-box.pids)" 2>/dev/null || break
  sleep 1
done
if [[ -z "$PUBLIC_URL" ]]; then
  echo "Cloudflare tunnel failed. See logs/cloudflared.log and logs/writer.log" >&2
  exit 1
fi
sleep 2
curl -fsS --max-time 5 "$PUBLIC_URL/api/health" >/dev/null 2>&1 && echo "==> API reachable through the tunnel" || echo "==> API still warming up; try again in a minute"

# Train the custom humanizer stack on the GPU if it is not there yet.
if [[ ! -f data/finetuned/rnn-humanizer-t5-base/rnn_refiner.pt ]]; then
  echo "==> Training in the background: data build -> T5 SFT phases 1+2 -> RNN refiner (logs/train.log)"
  nohup bash -c '
    set -e
    python3 scripts/build_humanizer_sft_dataset.py
    python3 scripts/finetune_flan_t5_base_humanizer.py --epochs 1 --output data/finetuned/flan-t5-base-humanizer
    python3 scripts/train_rnn_refiner.py --output data/finetuned/rnn-humanizer-t5-base
    echo TRAINING_DONE
  ' > logs/train.log 2>&1 &
  echo $! >> logs/cloud-box.pids
else
  echo "==> Custom checkpoints already present; skipping background training."
fi

cat <<EOF

================================================================
HumanForge cloud box is connected.

Public URL: $PUBLIC_URL
API token:  $CLOUD_TOKEN

Paste BOTH lines back to your agent. Authenticated calls look like:
  curl "$PUBLIC_URL/api/health" -H "X-HumanForge-Token: $CLOUD_TOKEN"
  curl -X POST "$PUBLIC_URL/api/humanize" -H "X-HumanForge-Token: $CLOUD_TOKEN" \\
       -H "Content-Type: application/json" \\
       -d '{"text":"paste your draft","model":"rnn","options":{"strength":80,"passes":2}}'

- /api/health needs no token; every other /api call does.
- The browser UI on this URL is NOT usable without the token header (by design).
- Background training writes to logs/train.log; new checkpoints are picked up
  automatically by the running API.
- Stop everything with: kill \$(cat logs/cloud-box.pids)
================================================================
EOF
