#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export KEYS_FILE=${KEYS_FILE:-/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh}
export PROPMEM_PYTHON=${PROPMEM_PYTHON:-/opt/anaconda3/envs/MABench/bin/python}
export PROPMEM_PROFILE=published_concurrent
export PROPMEM_RETRIEVAL=a3_raw_sessions_adjacent
export PROPMEM_PAIRED=1
export OPENAI_TIMEOUT_SECONDS=${OPENAI_TIMEOUT_SECONDS:-90}
export OPENAI_MAX_RETRIES=${OPENAI_MAX_RETRIES:-1}
exec bash "$ROOT/scripts/run_propmem_locomo_gateway_foreground.sh" "$@"
