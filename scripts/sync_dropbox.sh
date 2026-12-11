#!/usr/bin/env bash
# Bandwidth-capped rclone sync helper for Dropbox (or S3/GCS) artifact transfer.
# Default cap: 250M (250 MB/s = 2.0 Gbps), safely below a 10 Gbps network ceiling.
#
# Usage:
#   RCLONE_REMOTE=dropbox:ZeroBerry ./scripts/sync_dropbox.sh push-seed [--with-gen0]
#   RCLONE_REMOTE=dropbox:ZeroBerry ./scripts/sync_dropbox.sh pull-seed [--with-gen0]
#   RCLONE_REMOTE=dropbox:ZeroBerry ./scripts/sync_dropbox.sh push-h100 [--with-shards]
#   RCLONE_REMOTE=dropbox:ZeroBerry ./scripts/sync_dropbox.sh status
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

REMOTE="${RCLONE_REMOTE:?Set RCLONE_REMOTE (e.g. RCLONE_REMOTE=dropbox:ZeroBerry)}"
BWLIMIT="${BWLIMIT:-250M}"
TRANSFERS="${TRANSFERS:-4}"

if ! command -v rclone >/dev/null 2>&1; then
  echo "ERROR: rclone not found. Install via: curl https://rclone.org/install.sh | sudo bash" >&2
  exit 1
fi

CMD="${1:-}"
shift || true

WITH_GEN0=0
WITH_SHARDS=0
for arg in "$@"; do
  case "$arg" in
    --with-gen0) WITH_GEN0=1 ;;
    --with-shards) WITH_SHARDS=1 ;;
    *) echo "Unknown flag: $arg" >&2; exit 2 ;;
  esac
done

SEED_CKPTS=(
  "2026-12-11-r3-gen2-1.78M-leavepres"
  "2026-12-11-r3-gen2-1.78M"
  "2026-12-11-r3-gen2-4.30M-6L256"
)

RCLONE_ARGS=(
  --bwlimit "$BWLIMIT"
  --transfers "$TRANSFERS"
  --checkers 8
  --progress
  --stats-one-line
  --stats 10s
)

case "$CMD" in
  push-seed)
    echo "==> Uploading Spark seed checkpoints to ${REMOTE}/seed_checkpoints/ (bwlimit=${BWLIMIT})"
    for run in "${SEED_CKPTS[@]}"; do
      if [ -f "artifacts/checkpoints/${run}/ckpt_best.pt" ]; then
        rclone copy "${RCLONE_ARGS[@]}" \
          "artifacts/checkpoints/${run}/ckpt_best.pt" \
          "${REMOTE}/seed_checkpoints/${run}/"
      else
        echo "  [warn] missing artifacts/checkpoints/${run}/ckpt_best.pt"
      fi
    done
    if [ "$WITH_GEN0" -eq 1 ] && [ -d "artifacts/selfplay_data/gen0" ]; then
      echo "==> Uploading gen0 replay (~7.1 GB) to ${REMOTE}/seed_data/gen0/ (bwlimit=${BWLIMIT})"
      rclone copy "${RCLONE_ARGS[@]}" \
        "artifacts/selfplay_data/gen0/" \
        "${REMOTE}/seed_data/gen0/"
    fi
    ;;

  pull-seed)
    echo "==> Pulling Spark seed checkpoints from ${REMOTE}/seed_checkpoints/ (bwlimit=${BWLIMIT})"
    mkdir -p artifacts/checkpoints
    rclone copy "${RCLONE_ARGS[@]}" \
      "${REMOTE}/seed_checkpoints/" \
      "artifacts/checkpoints/"
    if [ "$WITH_GEN0" -eq 1 ]; then
      echo "==> Pulling gen0 replay from ${REMOTE}/seed_data/gen0/ (bwlimit=${BWLIMIT})"
      mkdir -p artifacts/selfplay_data/gen0
      rclone copy "${RCLONE_ARGS[@]}" \
        "${REMOTE}/seed_data/gen0/" \
        "artifacts/selfplay_data/gen0/"
    fi
    ls -lh artifacts/checkpoints/*/ckpt_best.pt 2>/dev/null || true
    ;;

  push-h100)
    echo "==> Uploading H100 checkpoints to ${REMOTE}/h100_checkpoints/ (bwlimit=${BWLIMIT})"
    for d in artifacts/checkpoints/h100-*; do
      [ -d "$d" ] || continue
      name="$(basename "$d")"
      rclone copy "${RCLONE_ARGS[@]}" \
        "$d/" \
        "${REMOTE}/h100_checkpoints/${name}/" \
        --include "ckpt_best.pt" --include "ckpt_final.pt"
    done
    if [ "$WITH_SHARDS" -eq 1 ]; then
      echo "==> Uploading H100 self-play/CRN shards to ${REMOTE}/h100_data/ (bwlimit=${BWLIMIT})"
      for d in artifacts/selfplay_data/h100_* artifacts/selfplay_data/gen5_*; do
        [ -d "$d" ] || continue
        name="$(basename "$d")"
        rclone copy "${RCLONE_ARGS[@]}" \
          "$d/" \
          "${REMOTE}/h100_data/${name}/"
      done
    fi
    ;;

  status)
    echo "==> Remote contents at ${REMOTE}:"
    rclone size "${REMOTE}" || true
    rclone lsd "${REMOTE}" || true
    ;;

  *)
    echo "Usage: RCLONE_REMOTE=dropbox:ZeroBerry $0 {push-seed|pull-seed|push-h100|status} [--with-gen0|--with-shards]" >&2
    exit 2
    ;;
esac
