#!/usr/bin/env bash
set -euo pipefail
LOCK_FILE="/tmp/zeroberry-gpu.lock"
if [ "$#" -eq 0 ]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi
exec flock -x "$LOCK_FILE" "$@"
