#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8042}"

if [ ! -d "$ROOT_DIR/frontend/dist" ]; then
  echo "Building React frontend..."
  (cd "$ROOT_DIR/frontend" && npm run build)
fi

echo "Starting AksharaScan React + FastAPI Workbench at http://127.0.0.1:${PORT}"
exec "$ROOT_DIR/.venv/bin/uvicorn" aksharascan.server:app --host 127.0.0.1 --port "$PORT"

