#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAGPIE_DIR="${ROOT_DIR}/third_party/MAGPIE"
MAGPIE_REPO="https://github.com/jvc56/MAGPIE.git"
MAGPIE_COMMIT="${MAGPIE_COMMIT:-b94dae9}"
LEXICON="${LEXICON:-NWL23}"
THREADS="${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}"

mkdir -p "${ROOT_DIR}/third_party"

if [ ! -d "${MAGPIE_DIR}/.git" ]; then
  echo "==> Cloning MAGPIE into ${MAGPIE_DIR}"
  git clone "${MAGPIE_REPO}" "${MAGPIE_DIR}"
fi

cd "${MAGPIE_DIR}"

echo "==> Checking out pinned MAGPIE commit ${MAGPIE_COMMIT}"
git fetch --quiet origin || true
git checkout --force "${MAGPIE_COMMIT}"
echo "MAGPIE HEAD: $(git rev-parse HEAD)"

for patch in "${ROOT_DIR}"/csrc/patches/*.patch; do
  [ -f "${patch}" ] || continue
  if git apply --reverse --check "${patch}" 2>/dev/null; then
    echo "==> Patch already applied: $(basename "${patch}")"
  else
    echo "==> Applying patch: $(basename "${patch}")"
    git apply "${patch}"
  fi
done

echo "==> Downloading MAGPIE data (NWL23, layouts, letter distributions, leaves)"
./download_data.sh

echo "==> Building MAGPIE native release binary (BUILD=no_pgo_release)"
make -j"${THREADS}" magpie BUILD=no_pgo_release

if [ ! -f "data/lexica/${LEXICON}.wmp" ]; then
  echo "==> Generating ${LEXICON}.wmp wordmap"
  ./bin/magpie convert dawg2text "${LEXICON}"
  ./bin/magpie convert text2wordmap "${LEXICON}" -threads "${THREADS}"
else
  echo "==> Found existing data/lexica/${LEXICON}.wmp"
fi

echo "==> Building static core archive libmagpie_core.a (BUILD=lib)"
make -j"${THREADS}" libmagpie_core.a BUILD=lib

echo "==> MAGPIE setup complete:"
ls -lh bin/magpie libmagpie_core.a data/lexica/"${LEXICON}"* data/leaves/"${LEXICON}"* 2>/dev/null || true
