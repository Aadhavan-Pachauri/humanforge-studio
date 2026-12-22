#!/usr/bin/env bash
# Stop the services started by scripts/kaggle.sh / --cloud (detached mode).
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIDFILE="$ROOT/logs/pids"

known_process() {
  local command
  command="$(ps -p "$1" -o command= 2>/dev/null || true)"
  [[ "$command" == *"uvicorn app.main"* || "$command" == *"app.gateway"* ||
     "$command" == *"cloudflared"* || "$command" == *"hycanvas"* ]]
}

PIDS=()
if [[ -s "$PIDFILE" ]]; then
  mapfile -t PIDS < "$PIDFILE"
fi
for pid in "${PIDS[@]}"; do
  [[ "$pid" =~ ^[0-9]+$ ]] || continue
  if known_process "$pid"; then
    kill "$pid" 2>/dev/null || true
  fi
done
# Give uvicorn's shutdown hook time to release managed GPU processes.
for _ in {1..12}; do
  alive=0
  for pid in "${PIDS[@]}"; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    if known_process "$pid"; then alive=1; fi
  done
  [[ "$alive" == 0 ]] && break
  sleep 1
done
for pid in "${PIDS[@]}"; do
  [[ "$pid" =~ ^[0-9]+$ ]] || continue
  if known_process "$pid"; then
    kill -9 "$pid" 2>/dev/null || true
  fi
done
# Stop the repo-local embedded PostgreSQL, if running (pidfile-managed).
if [[ -x "$ROOT/third_party/postgres-embedded/bin/pg_ctl" && -f "$ROOT/data/postgres/postmaster.pid" ]]; then
  if [[ "$(id -u)" == "0" ]] && command -v runuser >/dev/null 2>&1; then
    runuser -u nobody -- "$ROOT/third_party/postgres-embedded/bin/pg_ctl" -D "$ROOT/data/postgres" -w -m fast stop >/dev/null 2>&1 || true
  else
    "$ROOT/third_party/postgres-embedded/bin/pg_ctl" -D "$ROOT/data/postgres" -w -m fast stop >/dev/null 2>&1 || true
  fi
fi

# A crashed API may leave a model server behind. Stop only our own recorded
# llama-server children, never unrelated NVIDIA/Python processes.
for pidfile in "${HUMANFORGE_DATA_DIR:-$ROOT/data}"/runtime/*.pid; do
  [[ -f "$pidfile" ]] || continue
  pid="$(cat "$pidfile")"
  [[ "$pid" =~ ^[0-9]+$ ]] || continue
  command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  if [[ "$command" == *"$ROOT/third_party/llama.cpp/build/bin/llama-server"* ]]; then
    kill "$pid" 2>/dev/null || true
  fi
  rm -f "$pidfile"
done
rm -f "$PIDFILE"
echo "Stopped HumanForge Kaggle services."
