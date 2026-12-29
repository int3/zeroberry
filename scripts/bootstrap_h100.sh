#!/usr/bin/env bash
# Bootstrap ZeroBerry on a fresh Linux 8xH100 (or single-GPU) VM.
# Downloads NWL23 lexicon + builds MIT Blood engine (libblood_endgame.so), sets up .venv,
# installs PyTorch CUDA + zeroberry, and runs CPU unit tests.
#
# Usage:
#   ./scripts/bootstrap_h100.sh
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ./scripts/bootstrap_h100.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARCH="$(uname -m)"
if [ -z "${TORCH_INDEX_URL:-}" ]; then
  if [ "$ARCH" = "aarch64" ]; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"
  else
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
  fi
fi

echo "==> [1/5] Host & GPU check"
echo "    arch=${ARCH} cpus=$(nproc)"
free -h | sed 's/^/    /'
df -h . | sed 's/^/    /'
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/    GPU /' || echo "    (nvidia-smi unavailable)"

echo "==> [2/5] Setting up Python .venv"
if [ ! -d ".venv" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv || uv venv .venv
  else
    python3 -m venv .venv
  fi
fi

if command -v uv >/dev/null 2>&1; then
  uv pip install --python .venv/bin/python torch --index-url "$TORCH_INDEX_URL"
  uv pip install --python .venv/bin/python -e ".[dev,train,web]"
else
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install torch --index-url "$TORCH_INDEX_URL"
  .venv/bin/pip install -e ".[dev,train,web]"
fi

echo "==> [3/5] Downloading NWL23 lexicon and building MIT Blood engine (libblood_endgame.so)"
./scripts/download_lexicon.sh
make all

echo "==> [4/5] Verifying PyTorch CUDA & NCCL visibility"
.venv/bin/python - <<'PY'
import torch
print(f"    torch={torch.__version__} cuda_avail={torch.cuda.is_available()} gpus={torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"    cuda:{i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
PY

echo "==> [5/5] Running unit tests (CPU)"
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q

echo ""
echo "==> Bootstrap complete! Next steps:"
echo "    1. Pull starting checkpoints: RCLONE_REMOTE=dropbox:ZeroBerry ./scripts/sync_dropbox.sh pull-seed"
echo "    2. Verify ~/wb-key (optional W&B) and rclone remote."
echo "    3. Follow H100_RUNBOOK.md."
