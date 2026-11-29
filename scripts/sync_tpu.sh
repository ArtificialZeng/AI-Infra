#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${1:-tpu-research}"
COPYFILE_DISABLE=1 tar -C "$ROOT" --no-xattrs -czf - dynasplash | colab ssh -s "$SESSION" -- "tar -xzf - -C /content"
echo "[sync_tpu] Synced dynasplash/ to /content/dynasplash on $SESSION"
