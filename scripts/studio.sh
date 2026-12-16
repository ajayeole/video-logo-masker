#!/usr/bin/env bash
# Video Logo Masking Studio launcher: FastAPI backend (serves the built React app) + three separate workers:
#   train (training + evaluation, GPU) | video (masking, GPU) | cpu (dataset import/validation)
# GPU jobs are serialised by the shared GpuLease + free-VRAM check, so training and video never run on the GPU together.
#
#   scripts/studio.sh            run in the foreground (Ctrl+C stops everything)
#   scripts/studio.sh start      start in the background      scripts/studio.sh stop | status | build
#
# Env: VLM_PYTHON (python with ultralytics/torch + studio extra), VLM_ASSET_ROOT (models/, datasets/, data/input),
#      VLM_STUDIO_HOME, STUDIO_HOST (default 127.0.0.1), STUDIO_PORT (default 8765), ROBOFLOW_API_KEY.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# In a git worktree, reuse the main checkout's venv and (gitignored) models/datasets unless overridden.
MAIN="$(cd "$(git rev-parse --git-common-dir 2>/dev/null || echo .git)/.." 2>/dev/null && pwd || echo "$REPO")"
if [ -z "${VLM_PYTHON:-}" ]; then
  for c in "$REPO/.venv-training/bin/python" "$MAIN/.venv-training/bin/python"; do
    [ -x "$c" ] && VLM_PYTHON="$c" && break
  done
fi
VLM_PYTHON="${VLM_PYTHON:-python3}"
if [ -z "${VLM_ASSET_ROOT:-}" ] && [ ! -d "$REPO/models" ] && [ -d "$MAIN/models" ]; then export VLM_ASSET_ROOT="$MAIN"; fi
if [ -z "${ROBOFLOW_API_KEY:-}" ] && [ -f "$HOME/.bashrc" ] && grep -qE '^export ROBOFLOW_API_KEY=' "$HOME/.bashrc"; then
  eval "$(grep -E '^export ROBOFLOW_API_KEY=' "$HOME/.bashrc" | tail -1)"   # never printed or logged
fi
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
HOME_DIR="${VLM_STUDIO_HOME:-$REPO/data/studio}"
RUN="$HOME_DIR/run"; LOGS="$HOME_DIR/logs"
mkdir -p "$RUN" "$LOGS"
HOST="${STUDIO_HOST:-127.0.0.1}"; PORT="${STUDIO_PORT:-8765}"
NAMES=(api worker-train worker-video worker-cpu)

cmd_for() {
  case "$1" in
    api) echo "$VLM_PYTHON -m video_logo_masker.studio api --host $HOST --port $PORT" ;;
    worker-*) echo "$VLM_PYTHON -m video_logo_masker.studio worker --queue ${1#worker-}" ;;
  esac
}

build() {
  if ! command -v npm >/dev/null; then echo "npm not found: install Node.js >= 20 to build the frontend" >&2; return 1; fi
  [ -d frontend/node_modules ] || npm --prefix frontend ci
  npm --prefix frontend run build
}

running() { [ -f "$RUN/$1.pid" ] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

start_all() {
  "$VLM_PYTHON" -c "import fastapi, uvicorn, ultralytics" 2>/dev/null || {
    echo "missing deps in $VLM_PYTHON: uv pip install --python $VLM_PYTHON -e '.[studio]'" >&2; exit 1; }
  [ -f frontend/dist/index.html ] || [ ! -f frontend/package.json ] || build
  for n in "${NAMES[@]}"; do
    if running "$n"; then echo "$n already running (pid $(cat "$RUN/$n.pid"))"; continue; fi
    # shellcheck disable=SC2046
    setsid $(cmd_for "$n") >>"$LOGS/$n.log" 2>&1 < /dev/null &
    echo $! > "$RUN/$n.pid"
    echo "started $n (pid $!, log $LOGS/$n.log)"
  done
  echo "Studio: http://$HOST:$PORT   (python $VLM_PYTHON, assets ${VLM_ASSET_ROOT:-$REPO})"
}

stop_all() {
  for n in "${NAMES[@]}"; do
    if running "$n"; then
      pid="$(cat "$RUN/$n.pid")"; kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
      echo "stopped $n"
    fi
    rm -f "$RUN/$n.pid"
  done
}

status_all() {
  for n in "${NAMES[@]}"; do
    if running "$n"; then echo "$n: running (pid $(cat "$RUN/$n.pid"))"; else echo "$n: stopped"; fi
  done
}

case "${1:-run}" in
  start) start_all ;;
  stop) stop_all ;;
  status) status_all ;;
  build) build ;;
  run) start_all; trap 'echo; stop_all; exit 0' INT TERM; echo "Ctrl+C to stop"; tail -n 0 -F "$LOGS"/api.log "$LOGS"/worker-*.log ;;
  *) echo "usage: $0 [run|start|stop|status|build]"; exit 2 ;;
esac
