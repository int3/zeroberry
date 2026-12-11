#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${DASHBOARD_HOST:-0.0.0.0}"
PORT="${DASHBOARD_PORT:-8000}"
cd "$REPO_ROOT"
exec .venv/bin/uvicorn zeroberry.dashboard:app --host "$HOST" --port "$PORT"
