#!/usr/bin/env bash
# Install a prebuilt macOS arm64 llama.cpp (Metal) into third_party/llama.cpp/build/bin.
# No compilation, no CUDA, no Homebrew required.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/llama.cpp/build/bin"
TAG="${LLAMA_CPP_TAG:-b13866}"
URL="https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/llama-${TAG}-bin-macos-arm64.tar.gz"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [[ -x "$DEST/llama-server" ]]; then
  echo "llama-server already present: $DEST/llama-server"
  "$DEST/llama-server" --version | head -1
  exit 0
fi

echo "Downloading $URL"
curl -fsSL "$URL" -o "$TMP/llama.tar.gz"
mkdir -p "$TMP/x" "$DEST"
tar -xzf "$TMP/llama.tar.gz" -C "$TMP/x"
cp -a "$TMP/x"/llama-*/. "$DEST"/
chmod +x "$DEST/llama-server"
VERSION=$("$DEST/llama-server" --version 2>&1 | head -1)
echo "Installed: ${VERSION}"
echo "Devices:"
"$DEST/llama-server" --list-devices 2>&1 | head -6
