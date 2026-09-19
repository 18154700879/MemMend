#!/usr/bin/env bash
set +x
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LIVE=0
for argument in "$@"; do
  case "$argument" in --live) LIVE=1 ;; esac
done
# Let argparse display help without loading credentials, even with --live.
for argument in "$@"; do
  case "$argument" in --help|-h) LIVE=0 ;; esac
done

if [[ "$LIVE" == 1 ]]; then
  KEYS_FILE=${KEYS_FILE:-"$ROOT/keys_pool/set_keys.sh"}
  [[ -f "$KEYS_FILE" ]] || { echo "ERROR: missing key bootstrap file: $KEYS_FILE" >&2; exit 1; }
  if ! source "$KEYS_FILE" >/dev/null 2>&1; then
    set +x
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

# The Python driver owns argument validation and defaults.
exec python3 "$ROOT/evaluation/probe_web_evidence_http.py" "$@"
