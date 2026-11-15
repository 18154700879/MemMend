#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Recovery profile: lower concurrency and allow a fresh retrieval attempt.
# Defaults can be overridden. Two 1200s attempts have a 2400s outer budget.
export PROMPT_WORKERS=${PROMPT_WORKERS:-4}
export RETRIEVAL_TIMEOUT_SECONDS=${RETRIEVAL_TIMEOUT_SECONDS:-1200}
export RETRIEVAL_MAX_ATTEMPTS=${RETRIEVAL_MAX_ATTEMPTS:-2}
export RETRIEVAL_API_MAX_RETRIES=${RETRIEVAL_API_MAX_RETRIES:-1}
exec bash "$ROOT/run_evidence_first_foreground.sh" "$@"
