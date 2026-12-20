#!/usr/bin/env bash
# HumanForge Studio — one-command setup + launch.
#
#   ./run.sh                       set up (if needed) and start in demo-capable auto mode
#   ./run.sh --kaggle              Kaggle-only: HyCanvas + API + Cloudflare tunnel
#   ./run.sh --download-models     install neural runtime + download 12B Q4 weights
#   ./run.sh --demo                force local demo engine (no GPU/downloads needed)
#   ./run.sh --port 9000 --host 0.0.0.0
#   ./run.sh --gpu-mode split      shard the humanizer across both T4s
#   ./run.sh --allow-download      permit in-app model downloads from the Models page
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

MODE="auto"
KAGGLE=0
PORT="${HUMANFORGE_PORT:-8787}"
HOST="${HUMANFORGE_HOST:-127.0.0.1}"
GPU_MODE="${HUMANFORGE_GPU_MODE:-dedicated}"
DOWNLOAD=0
ALLOW_DL="${HUMANFORGE_ALLOW_DOWNLOAD:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --kaggle) KAGGLE=1; shift ;;
    --download-models) DOWNLOAD=1; shift ;;
    --demo) MODE="demo"; shift ;;
    --real) MODE="real"; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --gpu-mode) GPU_MODE="$2"; shift 2 ;;
    --allow-download) ALLOW_DL=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) echo "Unknown option: $1 (try --help)"; exit 2 ;;
  esac
done

# Load .env if present (without printing secrets).
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env || true
  set +a
fi
PORT="${PORT:-8787}"; HOST="${HOST:-127.0.0.1}"; GPU_MODE="${GPU_MODE:-dedicated}"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "error: python3 not found. Install Python 3.10+ and re-run." >&2
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "==> Creating virtual environment (.venv)"
  "$PY" -m venv .venv
fi
PYBIN=".venv/bin/python"
PIP=".venv/bin/pip"

echo "==> Installing core dependencies"
"$PIP" install -q --upgrade pip
"$PIP" install -q -r requirements.txt

if [[ "$DOWNLOAD" == "1" ]]; then
  echo "==> Installing neural runtime (torch / transformers / bitsandbytes)"
  echo "    This is a large download on CUDA hosts. On CPU-only machines it still installs a CPU build."
  "$PIP" install -q -r requirements-models.txt || echo "warning: neural runtime install had issues; demo mode will still work" >&2
  echo "==> Downloading model weights (resumable, cached in data/models)"
  "$PYBIN" scripts/download_models.py humanizer detector grammar summarizer writer
  ALLOW_DL=1
fi

mkdir -p data

if [[ "$KAGGLE" == "1" ]]; then
  exec "$ROOT/scripts/kaggle.sh"
fi

export HUMANFORGE_GPU_MODE="$GPU_MODE"
export HUMANFORGE_ALLOW_DOWNLOAD="$ALLOW_DL"
export HUMANFORGE_HOST="$HOST"
export HUMANFORGE_PORT="$PORT"
case "$MODE" in
  demo) export HUMANFORGE_ENGINE="mock" ;;
  real) export HUMANFORGE_ENGINE="real" ;;
  *)    export HUMANFORGE_ENGINE="${HUMANFORGE_ENGINE:-auto}" ;;
esac

echo ""
echo "    HumanForge Studio"
echo "    -----------------"
echo "    URL:        http://$HOST:$PORT"
echo "    Engine:     $HUMANFORGE_ENGINE (GPU mode: $GPU_MODE)"
echo "    Downloads:  $( [[ "$ALLOW_DL" == "1" ]] && echo enabled || echo disabled )"
echo "    Data dir:   $ROOT/data"
echo ""
exec "$PYBIN" -m uvicorn app.main:app --host "$HOST" --port "$PORT"
