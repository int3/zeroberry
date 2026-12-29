#!/usr/bin/env bash
# Download standalone NWL23 lexicon data (NWL23.kwg and optional NWL23.klv2)
# into data/lexica/ with zero third-party GPL code dependencies.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEX_DIR="${ROOT_DIR}/data/lexica"
LEXICON="${LEXICON:-NWL23}"
DATA_VERSION="20260925"
DATA_COMMIT="3b1623500183f37d7b2374a8532ea3c93ae915cf"
TARBALL_URL="https://github.com/jvc56/MAGPIE-DATA/raw/${DATA_COMMIT}/versioned-tarballs/data-${DATA_VERSION}.tar.gz"

mkdir -p "${LEX_DIR}"

if [ -f "${LEX_DIR}/${LEXICON}.kwg" ] && [ -f "${LEX_DIR}/${LEXICON}.klv2" ]; then
  echo "==> Found existing ${LEX_DIR}/${LEXICON}.kwg and ${LEX_DIR}/${LEXICON}.klv2"
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> Downloading ${LEXICON} lexicon data (${DATA_VERSION}) into ${LEX_DIR}"
curl -fsSL "${TARBALL_URL}" -o "${TMP_DIR}/data.tar.gz"
tar -xzf "${TMP_DIR}/data.tar.gz" -C "${TMP_DIR}" \
  "data/lexica/${LEXICON}.kwg" \
  "data/lexica/${LEXICON}.klv2" 2>/dev/null || \
  tar -xzf "${TMP_DIR}/data.tar.gz" -C "${TMP_DIR}" "data/lexica/${LEXICON}.kwg"

cp -f "${TMP_DIR}/data/lexica/${LEXICON}.kwg" "${LEX_DIR}/${LEXICON}.kwg"
if [ -f "${TMP_DIR}/data/lexica/${LEXICON}.klv2" ]; then
  cp -f "${TMP_DIR}/data/lexica/${LEXICON}.klv2" "${LEX_DIR}/${LEXICON}.klv2"
fi

ls -lh "${LEX_DIR}/${LEXICON}".*
