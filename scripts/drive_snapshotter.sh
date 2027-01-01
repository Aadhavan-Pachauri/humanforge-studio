#!/usr/bin/env bash
# Drive snapshotter: packages the training state into Google Drive every
# SNAPSHOT_INTERVAL seconds so a dead Colab VM never loses progress.
#
# Saved: data/finetuned (all custom checkpoints), data/training_data (datasets
# incl. SciDet/PAWS/jialinyyzz), phase markers, train logs, history db.
# NOT saved: data/models HF cache, third_party, .git (all re-downloadable).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
INTERVAL="${SNAPSHOT_INTERVAL:-600}"
MNT="${HUMANFORGE_SNAPSHOT_DIR:-/content/drive/MyDrive/humanforge_snapshot}"

while true; do
  if [[ -d /content/drive/MyDrive ]]; then
    mkdir -p "$MNT"
    tmp="$MNT/snapshot.tmp.tar.gz"
    latest="$MNT/snapshot-latest.tar.gz"
    prev="$MNT/snapshot-previous.tar.gz"
    if tar czf "$tmp" \
        data/finetuned \
        data/training_data \
        logs/train.log logs/writer.log \
        .env.kaggle 2>/dev/null; then
      [[ -f "$latest" ]] && mv "$latest" "$prev"
      mv "$tmp" "$latest"
      echo "$(date '+%H:%M:%S') snapshot ok: $(du -h "$latest" | cut -f1)"
    else
      echo "$(date '+%H:%M:%S') snapshot tar failed (drive may be busy)"
    fi
  else
    echo "$(date '+%H:%M:%S') Drive not mounted; snapshot skipped"
  fi
  sleep "$INTERVAL"
done
