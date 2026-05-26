#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${1:-$SCRIPT_DIR/nohup.out}"

if [[ ! -f "$LOG_FILE" ]]; then
  echo "log file not found: $LOG_FILE"
  exit 1
fi

tail -n 80 -f "$LOG_FILE" | sed \
  -e 's/\(downloaded\)/\x1b[32m\1\x1b[0m/g' \
  -e 's/\(already_exists\)/\x1b[36m\1\x1b[0m/g' \
  -e 's/\(download_failed\|error\|Traceback\)/\x1b[31m\1\x1b[0m/g' \
  -e 's/\(warning\|skipped\)/\x1b[33m\1\x1b[0m/g'
