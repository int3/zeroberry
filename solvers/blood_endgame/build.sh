#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOLCHAIN_DIR="$REPO_ROOT/artifacts/tmp/blood-toolchain"
if [ -n "${BLOOD_BIN:-}" ]; then
    BLOOD="$BLOOD_BIN"
elif [ -x "$TOOLCHAIN_DIR/blood" ]; then
    BLOOD="$TOOLCHAIN_DIR/blood"
elif command -v blood >/dev/null 2>&1; then
    BLOOD="$(command -v blood)"
else
    echo "Error: Blood compiler not found (checked \$BLOOD_BIN, $TOOLCHAIN_DIR/blood, PATH)." >&2
    exit 1
fi
DB="${BLOOD_DB:-$TOOLCHAIN_DIR/store}"
OUT_DIR="$TOOLCHAIN_DIR/build"
BUILD_DIR="$REPO_ROOT/build"
mkdir -p "$OUT_DIR" "$BUILD_DIR"

UNAME_S="$(uname -s)"
if [ "$UNAME_S" = "Darwin" ]; then
    CANONICAL_LIB="$BUILD_DIR/libblood_endgame.dylib"
else
    CANONICAL_LIB="$BUILD_DIR/libblood_endgame.so"
fi

cd "$SCRIPT_DIR"
"$BLOOD" --db "$DB" test
"$BLOOD" --db "$DB" build blood_endgame \
    --opt 3 \
    --lto full \
    --emit cdylib \
    --emit-header "$OUT_DIR/blood_endgame.h" \
    -o "$OUT_DIR/libblood_endgame.so"

cp -f "$OUT_DIR/libblood_endgame.so" "$CANONICAL_LIB"
echo "Built $CANONICAL_LIB (and $OUT_DIR/libblood_endgame.so + blood_endgame.h)"
