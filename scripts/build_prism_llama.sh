#!/usr/bin/env bash
# Build the actual PrismML CUDA backend for T4 (sm75), not a CPU pip wheel.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/llama.cpp"
PIN="751851bfd6e0cb217eadcb5d086b5affc391db66"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "CUDA compiler nvcc is missing. Enable a Kaggle GPU session and check /usr/local/cuda/bin." >&2
  exit 1
fi
if ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  echo "cmake and g++ are required to build the CUDA runtime." >&2
  exit 1
fi
mkdir -p "$ROOT/third_party"
if [[ ! -d "$DEST/.git" ]]; then
  git clone --filter=blob:none https://github.com/PrismML-Eng/llama.cpp.git "$DEST"
fi
if [[ -n "$(git -C "$DEST" status --porcelain --untracked-files=no)" ]]; then
  echo "The Prism checkout has local changes; refusing to overwrite it." >&2
  exit 1
fi
git -C "$DEST" fetch --depth 1 origin "$PIN"
git -C "$DEST" checkout --detach "$PIN"
cmake -S "$DEST" -B "$DEST/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$DEST/build" -j"${HUMANFORGE_BUILD_JOBS:-2}" --target llama-server
"$DEST/build/bin/llama-server" --list-devices
echo "Prism CUDA backend built. Download a GGUF and press Load in Models & GPUs."
