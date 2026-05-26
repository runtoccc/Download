#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$SCRIPT_DIR"

mkdir -p \
  data/archive \
  data/cache \
  data/exports \
  data/input \
  data/raw/pmc/logs \
  data/raw/pmc/oa_tgz \
  data/raw/pmc/pdf \
  data/raw/pmc/xml \
  outputs

"$PYTHON_BIN" "$SCRIPT_DIR/1.py" "$@"
