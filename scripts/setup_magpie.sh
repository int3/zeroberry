#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAGPIE_DIR="${ROOT_DIR}/third_party/MAGPIE"
MAGPIE_REPO="https://github.com/jvc56/MAGPIE.git"
MAGPIE_COMMIT="${MAGPIE_COMMIT:-b94dae9}"
LEXICON="${LEXICON:-NWL23}"
THREADS="${THREADS:-$(nproc)}"
WITH_RIT=0

for arg in "$@"; do
  case "$arg" in
    --with-rit) WITH_RIT=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--with-rit]" >&2
      exit 1
      ;;
  esac
done

mkdir -p "${ROOT_DIR}/third_party"

if [ ! -d "${MAGPIE_DIR}/.git" ]; then
  echo "==> Cloning MAGPIE into ${MAGPIE_DIR}"
  git clone "${MAGPIE_REPO}" "${MAGPIE_DIR}"
fi

cd "${MAGPIE_DIR}"

echo "==> Checking out pinned MAGPIE commit ${MAGPIE_COMMIT}"
git fetch --quiet origin || true
git checkout "${MAGPIE_COMMIT}"
echo "MAGPIE HEAD: $(git rev-parse HEAD)"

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

if [ "${WITH_RIT}" -eq 1 ]; then
  if [ ! -f "data/leaves/${LEXICON}.rit" ] && [ ! -f "data/lexica/${LEXICON}.rit" ]; then
    echo "==> Building magpie_convert and generating ${LEXICON}.rit (~1.9 GB)"
    make -j"${THREADS}" magpie_convert BUILD=no_pgo_release
    ./bin/magpie_convert klvwmp2rit "${LEXICON}" ./data
  else
    echo "==> Found existing ${LEXICON}.rit"
  fi
fi

echo "==> Building static core archive libmagpie_core.a (BUILD=lib)"
make -j"${THREADS}" libmagpie_core.a BUILD=lib

echo "==> MAGPIE setup complete:"
ls -lh bin/magpie libmagpie_core.a data/lexica/"${LEXICON}"* data/leaves/"${LEXICON}"* 2>/dev/null || true
