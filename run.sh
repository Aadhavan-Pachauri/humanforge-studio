#!/usr/bin/env bash
# HumanForge Studio — one-command setup + launch.
#
#   ./run.sh                       set up (if needed) and start in demo-capable auto mode
#   ./run.sh --cloud               Colab or Kaggle: HyCanvas + API + Cloudflare tunnel (detached)
#   ./run.sh --kaggle              alias of --cloud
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
CLOUD=0
PORT="${HUMANFORGE_PORT:-8787}"
HOST="${HUMANFORGE_HOST:-127.0.0.1}"
GPU_MODE="${HUMANFORGE_GPU_MODE:-dedicated}"
DOWNLOAD=0
ALLOW_DL="${HUMANFORGE_ALLOW_DOWNLOAD:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --kaggle|--cloud) KAGGLE=1; CLOUD=1; shift ;;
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

# Prefer an isolated venv, but Kaggle images often ship Python without
# ensurepip, so fall back to the notebook's own environment instead of failing.
PYBIN=""
if [[ -x .venv/bin/python ]] && .venv/bin/python -m pip --version >/dev/null 2>&1; then
  PYBIN=".venv/bin/python"
elif [[ "${HUMANFORGE_NO_VENV:-0}" != "1" ]]; then
  echo "==> Creating virtual environment (.venv)"
  rm -rf .venv
  if "$PY" -m venv .venv >/dev/null 2>&1 && .venv/bin/python -m pip --version >/dev/null 2>&1; then
    PYBIN=".venv/bin/python"
  else
    echo "warning: virtual environment unavailable (Kaggle images often lack ensurepip);" >&2
    echo "         using the current Python environment instead." >&2
    rm -rf .venv
  fi
fi
if [[ -z "$PYBIN" ]]; then
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    echo "error: $PY has no pip. Install pip or provide PYTHON=/path/to/python with pip." >&2
    exit 1
  fi
  PYBIN="$PY"
fi
echo "==> Python: $PYBIN"

echo "==> Installing core dependencies"
"$PYBIN" -m pip install -q --upgrade pip || true
"$PYBIN" -m pip install -q -r requirements.txt

if [[ "$DOWNLOAD" == "1" ]]; then
  echo "==> Installing neural runtime (torch / transformers / bitsandbytes)"
  echo "    This is a large download on CUDA hosts. On CPU-only machines it still installs a CPU build."
  "$PYBIN" -m pip install -q -r requirements-models.txt || echo "warning: neural runtime install had issues; demo mode will still work" >&2
  echo "==> Downloading model weights (resumable, cached in data/models)"
  "$PYBIN" scripts/download_models.py humanizer detector grammar summarizer writer
  ALLOW_DL=1
fi

mkdir -p data

export HUMANFORGE_GPU_MODE="$GPU_MODE"
export HUMANFORGE_ALLOW_DOWNLOAD="$ALLOW_DL"
export HUMANFORGE_PYTHON="$(command -v "$PYBIN" || echo "$ROOT/$PYBIN")"
if [[ "$MODE" == "demo" ]]; then
  export HUMANFORGE_ENGINE=mock
elif [[ "$MODE" == "real" || "$KAGGLE" == "1" ]]; then
  export HUMANFORGE_ENGINE=real
fi
if [[ "$KAGGLE" == "1" ]]; then
  export HUMANFORGE_REQUIRE_CUDA=1
  exec bash "$ROOT/scripts/kaggle.sh"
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
