#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOLCHAIN_DIR="$REPO_ROOT/artifacts/tmp/blood-toolchain"
BLOOD="$TOOLCHAIN_DIR/blood"
DB="$TOOLCHAIN_DIR/store"
OUT_DIR="$TOOLCHAIN_DIR/build"
mkdir -p "$OUT_DIR"

cd "$SCRIPT_DIR"
"$BLOOD" --db "$DB" test
"$BLOOD" --db "$DB" build blood_endgame \
    --opt 3 \
    --lto full \
    --emit cdylib \
    --emit-header "$OUT_DIR/blood_endgame.h" \
    -o "$OUT_DIR/libblood_endgame.so"
echo "Built $OUT_DIR/libblood_endgame.so and $OUT_DIR/blood_endgame.h"
