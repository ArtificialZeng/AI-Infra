#!/usr/bin/env bash
set -euo pipefail
SCRIPT="$1"
SESSION="${2:-tpu-research}"
TIMEOUT="${3:-240}"

for attempt in 1 2 3; do
  if colab exec -s "$SESSION" -f "$SCRIPT" --timeout "$TIMEOUT"; then
    exit 0
  fi
  echo "[run_tpu] attempt $attempt failed, retrying in 3s..." >&2
  sleep 3
done
exit 1
