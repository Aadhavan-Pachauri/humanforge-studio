#!/usr/bin/env bash
# Cloud-notebook deployment (Google Colab or Kaggle): build HyCanvas +
# HumanForge, then expose one shared public Cloudflare quick tunnel.
# Services start detached, so this script prints the URL and returns;
# the notebook cell does not need to stay alive.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Cloud deployment requires Linux (Colab/Kaggle). Use ./run.sh for local development." >&2
  exit 1
fi
if [[ -d /content ]]; then CLOUD_ENV="Google Colab"
elif [[ -d /kaggle ]]; then CLOUD_ENV="Kaggle"
else CLOUD_ENV="Linux cloud notebook"; fi
echo "==> Environment: $CLOUD_ENV"

export DEBIAN_FRONTEND=noninteractive
mkdir -p data logs third_party
if [[ -f "$ROOT/.env.kaggle" ]]; then
  set -a; . "$ROOT/.env.kaggle"; set +a
fi
export HUMANFORGE_ACCESS="${HUMANFORGE_ACCESS:-public}"
export HUMANFORGE_ENGINE="${HUMANFORGE_ENGINE:-real}"
echo "==> Access: $HUMANFORGE_ACCESS. In public mode anyone with the URL can view/edit the shared workspace and use the GPUs."
echo "==> Checking GPUs (visible hardware is not the same as a loaded model)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv || true
else
  echo "No NVIDIA GPU detected. Enable a T4 GPU runtime (Colab: Runtime > Change runtime type; Kaggle: Settings > Accelerator). Models will not silently run as CPU rules."
fi
DB_PASSWORD="${HYCANVAS_DB_PASSWORD:-$(python3 -c 'import secrets; print(secrets.token_hex(16))')}"
if [[ -x "$ROOT/.venv/bin/python" ]] && "$ROOT/.venv/bin/python" -m pip --version >/dev/null 2>&1; then
  PYBIN="$ROOT/.venv/bin/python"
else
  PYBIN="${PYTHON:-python3}"
fi
"$PYBIN" -c 'import fastapi, aiohttp' >/dev/null 2>&1 || {
  echo "Python dependencies are missing. Run ./run.sh --cloud first." >&2
  exit 1
}

# curl is needed for the pinned Node/Go/cloudflared downloads. PostgreSQL is
# handled below: managed DATABASE_URL first, then system PostgreSQL, then a
# repo-local embedded server. Docker is never assumed available.
if ! command -v curl >/dev/null 2>&1; then
  if [[ "$(id -u)" == "0" ]] && command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq curl ca-certificates tar xz-utils >/dev/null
  else
    echo "curl is required. Install it in the notebook image or set DATABASE_URL to skip local downloads." >&2
    exit 1
  fi
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) GOARCH=amd64; NODEARCH=x64 ;;
  aarch64|arm64) GOARCH=arm64; NODEARCH=arm64 ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

# HyCanvas is pinned so the humanizer patch cannot silently apply to a
# different upstream layout. Go's toolchain directive handles the compiler
# version when a recent Go is available; otherwise fetch the pinned toolchain.
HYC_DIR="$ROOT/third_party/HyCanvas"
HYC_PIN="1d253dc6f6e6e8baff49d5dbff44f11058e4e50d"
if [[ ! -d "$HYC_DIR/.git" ]]; then
  git clone --filter=blob:none https://github.com/hyscaler/HyCanvas.git "$HYC_DIR"
fi
cd "$HYC_DIR"
git fetch --depth 1 origin "$HYC_PIN"
CURRENT="$(git rev-parse HEAD)"
if [[ "$CURRENT" != "$HYC_PIN" ]]; then
  if [[ -n "$(git status --porcelain)" ]]; then
    echo "HyCanvas checkout has local changes; refusing to replace them." >&2
    exit 1
  fi
  git checkout --detach "$HYC_PIN"
fi
"$PYBIN" "$ROOT/integrations/hycanvas/apply.py" "$HYC_DIR"
INTEGRATION_VERSION="$(cat .humanforge-integration-version)"

# Use a local Node 24 when the image has an older release. This stays inside
# the repository and does not modify the viewer's computer.
NODE_BIN="$(command -v node || true)"
if [[ -z "$NODE_BIN" ]] || [[ "$(node -p 'Number(process.versions.node.split(".")[0])' 2>/dev/null || echo 0)" -lt 24 ]]; then
  NODE_VERSION="${HUMANFORGE_NODE_VERSION:-v24.11.1}"
  NODE_HOME="$ROOT/third_party/node-$NODE_VERSION"
  if [[ ! -x "$NODE_HOME/bin/node" ]]; then
    mkdir -p "$NODE_HOME"
    curl -fsSL "https://nodejs.org/dist/$NODE_VERSION/node-$NODE_VERSION-linux-$NODEARCH.tar.xz" -o /tmp/humanforge-node.tar.xz
    tar -xJf /tmp/humanforge-node.tar.xz -C "$NODE_HOME" --strip-components=1
  fi
  export PATH="$NODE_HOME/bin:$PATH"
fi

# Go 1.26 is required by the pinned HyCanvas go.mod. A recent system Go can
# download that toolchain itself; otherwise install a repo-local toolchain.
if ! command -v go >/dev/null 2>&1; then
  GO_VERSION="${HUMANFORGE_GO_VERSION:-go1.26.12}"
  GO_HOME="$ROOT/third_party/$GO_VERSION"
  if [[ ! -x "$GO_HOME/bin/go" ]]; then
    mkdir -p "$GO_HOME"
    curl -fsSL "https://go.dev/dl/$GO_VERSION.linux-$GOARCH.tar.gz" -o /tmp/humanforge-go.tar.gz
    tar -xzf /tmp/humanforge-go.tar.gz -C "$GO_HOME" --strip-components=1
  fi
  export PATH="$GO_HOME/bin:$PATH"
fi

if [[ ! -x dist/hycanvas ]] || [[ "$(cat .humanforge-build 2>/dev/null || true)" != "$INTEGRATION_VERSION" ]] || [[ "${HUMANFORGE_REBUILD_HYCANVAS:-0}" == "1" ]]; then
  echo "==> Installing HyCanvas dependencies"
  npm ci --no-audit --no-fund
  echo "==> Building HyCanvas packages, frontend and production binary"
  npm run build:dist
  echo "$INTEGRATION_VERSION" > .humanforge-build
fi

# Start PostgreSQL. A managed DATABASE_URL can be supplied instead.
# Order: external DATABASE_URL -> already-running system server -> apt system
# package (root only) -> repo-local embedded PostgreSQL (no systemd needed).
PG_EMBEDDED_HOME="$ROOT/third_party/postgres-embedded"
PGDATA="$ROOT/data/postgres"
PGPORT_EMBEDDED=55432
pg_ready_on() { pg_isready -h 127.0.0.1 -p "$1" -q >/dev/null 2>&1; }

start_embedded_postgres() {
  local version="16.4.0" arch="$GOARCH" url="" ok=0
  mkdir -p "$PG_EMBEDDED_HOME" "$PGDATA"
  if [[ ! -x "$PG_EMBEDDED_HOME/bin/pg_ctl" ]]; then
    for mirror in \
      "https://repo1.maven.org/maven2/io/zonky/test/postgres/embedded-postgres-binaries-linux-$arch/$version/embedded-postgres-binaries-linux-$arch-$version.txz" \
      "https://maven-central.storage-download.googleapis.com/maven2/io/zonky/test/postgres/embedded-postgres-binaries-linux-$arch/$version/embedded-postgres-binaries-linux-$arch-$version.txz" \
      "https://repo.maven.apache.org/maven2/io/zonky/test/postgres/embedded-postgres-binaries-linux-$arch/$version/embedded-postgres-binaries-linux-$arch-$version.txz"; do
      echo "==> Downloading embedded PostgreSQL from $mirror"
      if curl -fsSL "$mirror" -o /tmp/humanforge-postgres.txz && tar -xJf /tmp/humanforge-postgres.txz -C "$PG_EMBEDDED_HOME"; then
        ok=1; break
      fi
    done
    [[ "$ok" == "1" ]] || return 1
  fi
  # PostgreSQL refuses to run as root; drop to nobody when root (Colab).
  local run_as=()
  if [[ "$(id -u)" == "0" ]]; then
    local pg_group
    pg_group="$(id -gn nobody 2>/dev/null || echo nogroup)"
    chown -R "$(id -u nobody):$(id -gn nobody 2>/dev/null || echo "$pg_group")" "$PGDATA" "$PG_EMBEDDED_HOME" 2>/dev/null || chown -R nobody "$PGDATA" "$PG_EMBEDDED_HOME" || true
    chmod 700 "$PGDATA"
    run_as=(runuser -u nobody --)
  fi
  if [[ ! -s "$PGDATA/PG_VERSION" ]]; then
    "${run_as[@]}" "$PG_EMBEDDED_HOME/bin/initdb" -D "$PGDATA" -U postgres \
      --auth-local=trust --auth-host=trust -E UTF8 --locale=C >/dev/null || return 1
  fi
  if ! pg_ready_on "$PGPORT_EMBEDDED"; then
    "${run_as[@]}" "$PG_EMBEDDED_HOME/bin/pg_ctl" -D "$PGDATA" -l "$ROOT/logs/postgres.log" -w \
      -o "-p $PGPORT_EMBEDDED -h 127.0.0.1 -k $PGDATA" start || return 1
  fi
  pg_ready_on "$PGPORT_EMBEDDED" || return 1
  "$PG_EMBEDDED_HOME/bin/psql" -h 127.0.0.1 -p "$PGPORT_EMBEDDED" -U postgres -tc "SELECT 1 FROM pg_database WHERE datname='hycanvas'" | grep -q 1 || \
    "$PG_EMBEDDED_HOME/bin/createdb" -h 127.0.0.1 -p "$PGPORT_EMBEDDED" -U postgres hycanvas
  export DATABASE_URL="postgresql://postgres@127.0.0.1:$PGPORT_EMBEDDED/hycanvas?schema=public"
  echo "==> Using embedded PostgreSQL on 127.0.0.1:$PGPORT_EMBEDDED (data: $PGDATA)"
}

if [[ -z "${DATABASE_URL:-}" ]]; then
  system_pg=0
  if command -v pg_isready >/dev/null 2>&1 && pg_ready_on 5432; then
    system_pg=1
  elif command -v pg_isready >/dev/null 2>&1; then
    if command -v psql >/dev/null 2>&1 && [[ "$(id -u)" == "0" ]] && command -v service >/dev/null 2>&1; then
      service postgresql start >/dev/null 2>&1 || true
      pg_ready_on 5432 && system_pg=1
    fi
    if [[ "$system_pg" == "0" && "$(id -u)" == "0" ]] && command -v apt-get >/dev/null 2>&1 && ! command -v psql >/dev/null 2>&1; then
      apt-get update -qq && apt-get install -y -qq postgresql >/dev/null 2>&1 || true
      command -v service >/dev/null 2>&1 && service postgresql start >/dev/null 2>&1 || true
      pg_ready_on 5432 && system_pg=1
    fi
  fi
  if [[ "$system_pg" == "1" ]]; then
    if [[ "$(id -u)" == "0" ]]; then
      runuser -u postgres -- psql -tAc "SELECT 1 FROM pg_roles WHERE rolname='hycanvas'" | grep -q 1 || \
        runuser -u postgres -- psql -c "CREATE ROLE hycanvas LOGIN PASSWORD '$DB_PASSWORD'" >/dev/null
      runuser -u postgres -- psql -tAc "SELECT 1 FROM pg_database WHERE datname='hycanvas'" | grep -q 1 || \
        runuser -u postgres -- createdb -O hycanvas hycanvas
    else
      psql -tAc "SELECT 1 FROM pg_roles WHERE rolname='hycanvas'" | grep -q 1 || \
        psql -c "CREATE ROLE hycanvas LOGIN PASSWORD '$DB_PASSWORD'" >/dev/null
      psql -tAc "SELECT 1 FROM pg_database WHERE datname='hycanvas'" | grep -q 1 || createdb -O hycanvas hycanvas
    fi
    export DATABASE_URL="postgresql://hycanvas:${DB_PASSWORD}@127.0.0.1:5432/hycanvas?schema=public"
  elif start_embedded_postgres; then
    :
  else
    echo "PostgreSQL could not start (system and embedded paths failed)." >&2
    echo "Set DATABASE_URL to a managed PostgreSQL instance and rerun." >&2
    tail -n 40 "$ROOT/logs/postgres.log" >&2 2>/dev/null || true
    exit 1
  fi
fi

# Internal application/database secrets remain private to Kaggle. They do not
# create a viewer username/password or ask the browser for an API key.
if [[ ! -f "$ROOT/.env.kaggle" ]]; then
  umask 077
  {
    echo "JWT_SECRET=$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
    echo "HYCANVAS_DB_PASSWORD=$DB_PASSWORD"
  } > "$ROOT/.env.kaggle"
fi
if ! grep -q '^HUMANFORGE_SHARED_DESIGN_PASSWORD=' "$ROOT/.env.kaggle"; then
  echo "HUMANFORGE_SHARED_DESIGN_PASSWORD=$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >> "$ROOT/.env.kaggle"
fi
if ! grep -q '^HYCANVAS_DB_PASSWORD=' "$ROOT/.env.kaggle"; then
  echo "HYCANVAS_DB_PASSWORD=$DB_PASSWORD" >> "$ROOT/.env.kaggle"
fi
set -a; . "$ROOT/.env.kaggle"; set +a
export JWT_SECRET HUMANFORGE_SHARED_DESIGN_PASSWORD
export HUMANFORGE_WRITER_ORIGIN="http://127.0.0.1:8787"
export HUMANFORGE_DESIGN_ORIGIN="http://127.0.0.1:8005"
export HUMANFORGE_GATEWAY_PORT=8790

# The HyCanvas build above runs inside its checkout. Return to the project
# root before importing the `app` package for the writing API and gateway.
cd "$ROOT"

if command -v nvidia-smi >/dev/null 2>&1 && [[ ! -x "$ROOT/third_party/llama.cpp/build/bin/llama-server" ]]; then
  echo "==> Building the Prism CUDA model runtime (required for GGUF GPU inference)"
  if ! bash "$ROOT/scripts/build_prism_llama.sh"; then
    echo "CUDA backend build failed. The UI can start, but Load will show the error rather than use CPU inference." >&2
  fi
fi

PIDS=()
FOREGROUND="${HUMANFORGE_KAGGLE_FOREGROUND:-0}"
STARTUP_COMPLETE=0
PIDFILE="$ROOT/logs/pids"
if [[ -s "$PIDFILE" ]] && kill -0 "$(head -n1 "$PIDFILE")" 2>/dev/null; then
  echo "==> Stopping services from a previous run"
  bash "$ROOT/scripts/kaggle-stop.sh" || true
fi
: > "$PIDFILE"
cleanup() {
  trap - EXIT INT TERM
  if [[ "$STARTUP_COMPLETE" == "0" || "$FOREGROUND" == "1" ]]; then
    for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
    bash "$ROOT/scripts/kaggle-stop.sh" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

# In detached mode (default), nohup keeps services alive after the notebook
# cell returns, so its buffered output is actually shown. Stop them with
# scripts/kaggle-stop.sh or HUMANFORGE_KAGGLE_FOREGROUND=1 to supervise here.
LAST_PID=""
start_bg() {
  local name="$1"; shift
  if [[ -f "$ROOT/logs/$name.log" ]]; then
    mv "$ROOT/logs/$name.log" "$ROOT/logs/$name.previous.log"
  fi
  if [[ "$FOREGROUND" == "1" ]]; then
    "$@" >> "$ROOT/logs/$name.log" 2>&1 & LAST_PID=$!
    PIDS+=("$LAST_PID")
  else
    nohup "$@" </dev/null >> "$ROOT/logs/$name.log" 2>&1 & LAST_PID=$!
    echo "$LAST_PID" >> "$PIDFILE"
    PIDS+=("$LAST_PID")
  fi
}

# The writing API and gateway bind to loopback only. The tunnel is the only
# public path. Default access is the requested public shared workspace.
start_bg writer env HUMANFORGE_HOST=127.0.0.1 HUMANFORGE_PORT=8787 PYTHONPATH="$ROOT" \
  "$PYBIN" -m uvicorn app.main:app --app-dir "$ROOT" --host 127.0.0.1 --port 8787
WRITER_PID="$LAST_PID"
start_bg gateway env PYTHONPATH="$ROOT" "$PYBIN" -m app.gateway
GATEWAY_PID="$LAST_PID"

writer_healthy() { curl -fsS --max-time 2 http://127.0.0.1:8787/api/health >/dev/null 2>&1; }
for _ in {1..120}; do
  writer_healthy && break
  kill -0 "$WRITER_PID" 2>/dev/null || break
  sleep 1
done
if ! writer_healthy; then
  echo "The writing API did not start on 127.0.0.1:8787." >&2
  echo "--- logs/writer.log ---" >&2
  tail -n 60 "$ROOT/logs/writer.log" >&2 2>/dev/null || true
  echo "Stopping the services started by this run…" >&2
  bash "$ROOT/scripts/kaggle-stop.sh" >/dev/null 2>&1 || true
  exit 1
fi

gateway_code() { curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:8790/__workspace_health 2>/dev/null || true; }
for _ in {1..30}; do
  [[ "$(gateway_code)" == "200" ]] && break
  kill -0 "$GATEWAY_PID" 2>/dev/null || break
  sleep 1
done
if [[ "$(gateway_code)" != "200" ]]; then
  echo "The workspace gateway did not start on 127.0.0.1:8790." >&2
  echo "--- logs/gateway.log ---" >&2
  tail -n 60 "$ROOT/logs/gateway.log" >&2 2>/dev/null || true
  bash "$ROOT/scripts/kaggle-stop.sh" >/dev/null 2>&1 || true
  exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  CLOUDFLARED="$ROOT/third_party/cloudflared"
  if [[ ! -x "$CLOUDFLARED" ]]; then
    curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$GOARCH" -o "$CLOUDFLARED"
    chmod +x "$CLOUDFLARED"
  fi
else
  CLOUDFLARED="$(command -v cloudflared)"
fi
start_bg cloudflared "$CLOUDFLARED" tunnel --url http://127.0.0.1:8790 --no-autoupdate

PUBLIC_URL=""
for _ in {1..90}; do
  PUBLIC_URL="$(grep -Eo 'https://[-a-z0-9]+\.trycloudflare\.com' "$ROOT/logs/cloudflared.log" | head -1 || true)"
  [[ -n "$PUBLIC_URL" ]] && break
  sleep 1
done
if [[ -z "$PUBLIC_URL" ]]; then
  echo "Cloudflare did not provide a tunnel URL. See logs/cloudflared.log" >&2
  exit 1
fi

# HyCanvas gets the public URL only after the authenticated gateway exists.
cat > "$HYC_DIR/.env" <<EOF
NODE_ENV=production
DATABASE_URL=$DATABASE_URL
JWT_SECRET=$JWT_SECRET
APP_URL=$PUBLIC_URL
BIND_HOST=127.0.0.1
PORT=8005
COOKIE_SECURE=true
LOCAL_STORAGE_PATH=$ROOT/data/hycanvas-storage
DB_AUTO_MIGRATE=true
EOF
mkdir -p "$ROOT/data/hycanvas-storage"
start_bg hycanvas bash -c 'cd "$1" && exec ./dist/hycanvas' _ "$HYC_DIR"

for _ in {1..90}; do
  curl -fsS http://127.0.0.1:8005/healthz >/dev/null 2>&1 && break
  sleep 1
done
if ! curl -fsS http://127.0.0.1:8005/healthz >/dev/null 2>&1; then
  echo "HyCanvas did not become healthy. See logs/hycanvas.log" >&2
  exit 1
fi

STARTUP_COMPLETE=1
cat <<EOF

HumanForge cloud workspace is ready ($CLOUD_ENV).

Public URL:   $PUBLIC_URL
Writing app:  $PUBLIC_URL/writing
Design app:   $PUBLIC_URL/
Access:       public shared workspace (no viewer login or API key)

The design workspace signs in internally. Anyone with this URL can access it.
Weights are NOT loaded merely because the website is running. Use Models & GPUs.
Logs: $ROOT/logs
Stop:  bash $ROOT/scripts/kaggle-stop.sh
Services keep running after this cell returns (detached with nohup).
EOF

if [[ "$FOREGROUND" == "1" ]]; then
  # Keep the supervisor alive and fail loudly if any service exits.
  while true; do
    for pid in "${PIDS[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "A service stopped unexpectedly. Inspect logs/ before restarting." >&2
        exit 1
      fi
    done
    sleep 5
  done
fi
exit 0
