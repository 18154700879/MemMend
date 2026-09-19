#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Original preserves the old path; control and focused share output recovery.
TOP10_VARIANT=${TOP10_VARIANT:-focused}
case "$TOP10_VARIANT" in
  original) export TOP10_FOCUSED_SEARCH=0 TOP10_MEMORY_OUTPUT_TOOL=0 TOP10_QUERY_IMAGE_INPUT=0 ;;
  control) export TOP10_FOCUSED_SEARCH=0 TOP10_MEMORY_OUTPUT_TOOL=1 TOP10_QUERY_IMAGE_INPUT=${TOP10_QUERY_IMAGE_INPUT:-1} ;;
  focused) export TOP10_FOCUSED_SEARCH=1 TOP10_MEMORY_OUTPUT_TOOL=1 TOP10_QUERY_IMAGE_INPUT=${TOP10_QUERY_IMAGE_INPUT:-1} ;;
  *) echo "ERROR: TOP10_VARIANT must be original, control, or focused" >&2; exit 2 ;;
esac
export NAVIGATION_MODE=semantic_top10
export READER_EVIDENCE_MODE=agent_spans
# Apply exactly the same operational settings to all variants.
export PROMPT_WORKERS=${PROMPT_WORKERS:-4}
export RETRIEVAL_TIMEOUT_SECONDS=${RETRIEVAL_TIMEOUT_SECONDS:-1200}
export RETRIEVAL_MAX_ATTEMPTS=${RETRIEVAL_MAX_ATTEMPTS:-2}
export RETRIEVAL_API_MAX_RETRIES=${RETRIEVAL_API_MAX_RETRIES:-1}
exec bash "$ROOT/run_navigation_mode_foreground.sh" "$@"
