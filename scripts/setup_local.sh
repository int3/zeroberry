#!/usr/bin/env bash
# One-shot setup for running Zeroberry locally (native Python backend + web UI).
#
# Usage:
#   ./scripts/setup_local.sh
#   .venv/bin/python scripts/serve_web.py
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

WEIGHTS_REVISION="${WEIGHTS_REVISION:-v1.6}"
WEIGHTS_DIR="${ROOT_DIR}/artifacts/weights/${WEIGHTS_REVISION}/nwl23"
OS="$(uname -s)"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: '$1' is required but was not found on PATH." >&2
    if [ -n "${2:-}" ]; then
      echo "  $2" >&2
    fi
    exit 1
  fi
}

echo "==> [1/5] Checking prerequisites"
need_cmd git
need_cmd make
need_cmd node "Install Node.js 20+ (e.g. 'brew install node' or https://nodejs.org/)."
need_cmd npm

if command -v uv >/dev/null 2>&1; then
  USE_UV=1
else
  USE_UV=0
  need_cmd python3 "Install Python 3.12+ or uv (https://docs.astral.sh/uv/)."
fi

echo "==> [2/5] Setting up Python virtual environment (.venv)"
if [ "${OS}" = "Darwin" ]; then
  EXTRAS="web,ane"
else
  EXTRAS="web"
fi

if [ "${USE_UV}" = "1" ]; then
  if [ ! -d ".venv" ]; then
    uv venv --python ">=3.12" .venv
  fi
  uv pip install --python .venv/bin/python -e ".[${EXTRAS}]"
else
  if [ ! -d ".venv" ]; then
    python3 -m venv .venv
  fi
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -e ".[${EXTRAS}]"
fi

echo "==> [3/5] Downloading NWL23 lexicon and building MIT Blood engine + native libraries"
./scripts/download_lexicon.sh
make all

echo "==> [4/5] Downloading Zeroberry ${WEIGHTS_REVISION} weights (~140 MB)"
.venv/bin/python scripts/download_weights.py --revision "${WEIGHTS_REVISION}"

echo "==> [5/5] Building web frontend (web/app/dist)"
(cd web/app && npm ci && npm run build)

echo ""
echo "======================================================================"
echo "Zeroberry local setup complete!"
echo "Launch the local web UI with:"
echo ""
echo "  .venv/bin/python scripts/serve_web.py"
echo ""
if [ "${OS}" = "Darwin" ]; then
  echo "(First launch on Apple Silicon compiles & caches CoreML Neural Engine"
  echo " bundles once in ~45s; subsequent startups take ~1.5s.)"
fi
echo "======================================================================"
