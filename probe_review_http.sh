#!/usr/bin/env bash
set +x
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LIVE=0
for argument in "$@"; do
  [[ "$argument" == --live ]] && LIVE=1
done
for argument in "$@"; do
  case "$argument" in --help|-h) LIVE=0 ;; esac
done
if [[ "$LIVE" == 1 ]]; then
  KEYS_FILE=${KEYS_FILE:-"$ROOT/keys_pool/set_keys.sh"}
  [[ -f "$KEYS_FILE" ]] || { echo "ERROR: missing key bootstrap file: $KEYS_FILE" >&2; exit 1; }
  if ! source "$KEYS_FILE" >/dev/null 2>&1; then
    echo "ERROR: failed to load key bootstrap file" >&2
    exit 1
  fi
fi
set +x
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec python3 "$ROOT/evaluation/probe_review_http.py" "$@"
