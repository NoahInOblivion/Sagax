#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/.venv/bin/python"
CF="$ROOT/.bin/cloudflared"
PORT="${PORT:-8000}"

if [[ ! -x "$PY" ]]; then
  echo "Error: Python venv not found at $PY"
  exit 1
fi

if command -v cloudflared >/dev/null 2>&1; then
  CF="cloudflared"
elif [[ ! -x "$CF" ]]; then
  echo "Error: cloudflared not found. Install it or place binary at $CF"
  exit 1
fi

"$PY" "$ROOT/web/app.py" --host 127.0.0.1 --port "$PORT" --workers "${SAGAX_WORKERS:-2}" &
SERVER_PID=$!

cleanup() {
  echo ""
  echo "Stopping Sagax Arena server..."
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 30); do
  if "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health')" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

echo "Local URL:  http://127.0.0.1:${PORT}"
echo "Opening Cloudflare Tunnel (look for https://*.trycloudflare.com below)..."
echo "Press Ctrl+C to stop both server and tunnel."
echo ""

"$CF" tunnel --url "http://127.0.0.1:${PORT}"
