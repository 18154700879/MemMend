#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
KEYS_FILE=${KEYS_FILE:-"$ROOT/keys_pool/set_keys.sh"}
[[ -f "$KEYS_FILE" ]] || { echo "ERROR: missing key bootstrap file: $KEYS_FILE" >&2; exit 1; }
set +x
if ! source "$KEYS_FILE" >/dev/null 2>&1; then
  echo "ERROR: failed to load key bootstrap file" >&2
  exit 1
fi
# Match the original evaluation launcher: role-specific credentials, when
# populated, are retained; otherwise use the existing shared gateway keys.
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec python3 "$ROOT/evaluation/replay_reader.py" "$@"
