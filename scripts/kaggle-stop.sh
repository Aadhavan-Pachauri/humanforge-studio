#!/usr/bin/env bash
# Stop the services started by scripts/kaggle.sh (detached mode).
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIDFILE="$ROOT/logs/pids"

known_process() {
  local command
  command="$(ps -p "$1" -o command= 2>/dev/null || true)"
  [[ "$command" == *"uvicorn app.main"* || "$command" == *"app.gateway"* ||
     "$command" == *"cloudflared"* || "$command" == *"hycanvas"* ]]
}

if [[ ! -s "$PIDFILE" ]]; then
  echo "No running HumanForge Kaggle services (missing $PIDFILE)."
  exit 0
fi

mapfile -t PIDS < "$PIDFILE"
for pid in "${PIDS[@]}"; do
  [[ "$pid" =~ ^[0-9]+$ ]] || continue
  if known_process "$pid"; then
    kill "$pid" 2>/dev/null || true
  fi
done
sleep 1
for pid in "${PIDS[@]}"; do
  [[ "$pid" =~ ^[0-9]+$ ]] || continue
  if known_process "$pid"; then
    kill -9 "$pid" 2>/dev/null || true
  fi
done
rm -f "$PIDFILE"
echo "Stopped HumanForge Kaggle services."
