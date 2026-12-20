#!/usr/bin/env bash
# Build the PrismML llama.cpp backend for Bonsai (ternary GGUF) on a CUDA host.
#
# Target: 2x Tesla T4 (sm75). Produces third_party/llama.cpp/build/bin/llama-server
# plus a llama-cpp-python install for in-process use when available.
#
#   ./scripts/build_prism_llama.sh
#   HUMANFORGE_LLAMA_SERVER_URL=http://127.0.0.1:8080 ./run.sh
#
# Server flags used by HumanForge (see printed instructions at the end):
#   --cache-type-k q4_0 --cache-type-v q4_0 --split-mode layer --tensor-split 1,1
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/llama.cpp"
mkdir -p "$ROOT/third_party"

clone_any() {
  for url in \
    "https://github.com/PrismML-Eng/llama.cpp.git" \
    "https://github.com/prism-ml-eng/llama.cpp.git" \
    "https://github.com/ggml-org/llama.cpp.git"; do
    echo "Trying $url"
    if git clone --depth 1 "$url" "$DEST" 2>/dev/null; then
      echo "Cloned $url"
      return 0
    fi
    rm -rf "$DEST"
  done
  echo "error: could not clone any llama.cpp remote" >&2
  return 1
}

if [[ ! -d "$DEST/.git" ]]; then
  clone_any
else
  echo "Using existing checkout at $DEST"
fi
cd "$DEST"

ARCH="${CMAKE_CUDA_ARCHITECTURES:-75}"
echo "==> Configuring (CUDA, sm$ARCH for T4)"
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_TYPE=Release

echo "==> Building llama-server (this takes a while on first run)"
cmake --build build -j"$(nproc 2>/dev/null || echo 4)" --target llama-server

echo "==> Installing llama-cpp-python for in-process Bonsai loads (best effort)"
"$ROOT/.venv/bin/pip" install -q llama-cpp-python 2>/dev/null \
  || echo "warning: llama-cpp-python install failed; use HUMANFORGE_LLAMA_SERVER_URL mode instead" >&2

cat <<'EOF'

Done. Run the Prism server (both T4s, Q4_0 KV cache):

  ./third_party/llama.cpp/build/bin/llama-server \
    -m data/models/models--prism-ml--Bonsai-8B-gguf/snapshots/*/Bonsai-8B.gguf \
    --host 127.0.0.1 --port 8080 \
    -c 65536 --cache-type-k q4_0 --cache-type-v q4_0 \
    --split-mode layer --tensor-split 1,1 -ngl 999

Then start HumanForge against it:

  HUMANFORGE_LLAMA_SERVER_URL=http://127.0.0.1:8080 ./run.sh --download-models
EOF
