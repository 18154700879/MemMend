#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="$ROOT/data/longmemeval-v2"
DOMAIN=${DOMAIN:-enterprise}
TRAJECTORY_PREFILTER_ENABLED=${TRAJECTORY_PREFILTER_ENABLED:-0}
[[ "$DOMAIN" == web || "$DOMAIN" == enterprise ]] || { echo "ERROR: DOMAIN must be web or enterprise" >&2; exit 2; }
[[ "$TRAJECTORY_PREFILTER_ENABLED" == 0 || "$TRAJECTORY_PREFILTER_ENABLED" == 1 ]] || { echo "ERROR: TRAJECTORY_PREFILTER_ENABLED must be 0 or 1" >&2; exit 2; }
RUN_SUFFIX=
[[ "$TRAJECTORY_PREFILTER_ENABLED" == 1 ]] && RUN_SUFFIX=_prefilter_top18
OUT_DIR="$ROOT/runs/upstream_gateway_${DOMAIN}${RUN_SUFFIX}_$(date +%Y%m%d_%H%M%S)"
KEYS_FILE="$ROOT/keys_pool/set_keys.sh"

[[ $# -eq 0 ]] || { echo "Usage: DOMAIN=web|enterprise TRAJECTORY_PREFILTER_ENABLED=0|1 $0" >&2; exit 2; }
[[ -f "$KEYS_FILE" ]] || { echo "ERROR: missing key bootstrap file: $KEYS_FILE" >&2; exit 1; }
[[ -f "$DATA_ROOT/questions.jsonl" ]] || { echo "ERROR: invalid data root: $DATA_ROOT" >&2; exit 1; }

set +x
# shellcheck disable=SC1090
if ! source "$KEYS_FILE" >/dev/null 2>&1; then
  echo "ERROR: failed to load key bootstrap file" >&2
  exit 1
fi
set +x

export RETRIEVAL_AGENT_API_KEYS=${RETRIEVAL_AGENT_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EMBEDDING_API_KEYS=${EMBEDDING_API_KEYS:-${OPENAI_API_KEYS:-}}
export EMBEDDING_API_KEY=${EMBEDDING_API_KEY:-${OPENAI_API_KEY:-}}

has_credentials() {
  local plural_name=$1
  local singular_name=$2
  [[ -n ${!plural_name:-} || -n ${!singular_name:-} ]]
}

has_credentials RETRIEVAL_AGENT_API_KEYS RETRIEVAL_AGENT_API_KEY || {
  echo "ERROR: missing Retrieval credentials" >&2
  exit 1
}
has_credentials READER_API_KEYS READER_API_KEY || {
  echo "ERROR: missing Reader credentials" >&2
  exit 1
}
has_credentials EVALUATOR_API_KEYS EVALUATOR_API_KEY || {
  echo "ERROR: missing Judge credentials" >&2
  exit 1
}
if [[ "$TRAJECTORY_PREFILTER_ENABLED" == 1 ]]; then
  has_credentials EMBEDDING_API_KEYS EMBEDDING_API_KEY || {
    echo "ERROR: missing Embedding credentials" >&2
    exit 1
  }
fi

GATEWAY_BASE_URL=${GATEWAY_BASE_URL:-https://aigc.sankuai.com/v1/openai/native}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENAI_SDK_MODEL=gpt-5.4-mini
export OPENAI_SDK_REASONING_EFFORT=xhigh
export OPENAI_SDK_BASE_URL="$GATEWAY_BASE_URL"
export OPENAI_SDK_API_KEYS_ENV=RETRIEVAL_AGENT_API_KEYS
export OPENAI_SDK_API_KEY_ENV=RETRIEVAL_AGENT_API_KEY
export OPENAI_SDK_MAX_RETRIES=3
export OPENAI_SDK_API_MAX_RETRIES=2
export OPENAI_SDK_MAX_TURNS=none
export OPENAI_SDK_MAX_TOOL_OUTPUT_CHARS=24000
export READER_MODEL=userprofile_reader_2
export READER_BASE_URL="$GATEWAY_BASE_URL"
export READER_API_KEYS_ENV=READER_API_KEYS
export READER_API_KEY_ENV=READER_API_KEY
export EVALUATOR_MODEL=gpt-5.2
export EVALUATOR_BASE_URL="$GATEWAY_BASE_URL"
export EVALUATOR_API_KEYS_ENV=EVALUATOR_API_KEYS
export EVALUATOR_API_KEY_ENV=EVALUATOR_API_KEY
export LME_EMBEDDING_MODEL=userprofile_gotchas
export LME_EMBEDDING_BASE_URL="$GATEWAY_BASE_URL"
export LME_EMBEDDING_API_KEYS_ENV=EMBEDDING_API_KEYS
export LME_EMBEDDING_API_KEY_ENV=EMBEDDING_API_KEY
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy

PREFILTER_ARGS=()
if [[ "$TRAJECTORY_PREFILTER_ENABLED" == 1 ]]; then
  PREFILTER_ARGS=(
    --c-v2-trajectory-prefilter
    --c-v2-prefilter-top-k 18
    --c-v2-prefilter-max-trajectory-chars 16000
    --c-v2-prefilter-batch-size 8
  )
fi

mkdir -p "$OUT_DIR"
printf 'Starting upstream c_v2 %s evaluation in foreground\n' "$DOMAIN"
printf '  Retrieval: %s | Reader: %s | Judge: %s\n' "$OPENAI_SDK_MODEL" "$READER_MODEL" "$EVALUATOR_MODEL"
printf '  Prompt workers: 8 | Reader workers: 8\n'
printf '  Retrieval limits: turns=%s | timeout=1200s (xhigh) | tool output=%s chars\n' "$OPENAI_SDK_MAX_TURNS" "$OPENAI_SDK_MAX_TOOL_OUTPUT_CHARS"
printf '  Context compaction: soft=500000 | hard=750000 | recent=4 | receipt=1200\n'
if [[ "$TRAJECTORY_PREFILTER_ENABLED" == 1 ]]; then
  printf '  Trajectory prefilter: userprofile_gotchas | top_k=18 | max_chars=16000 | batch=8\n'
else
  printf '  Trajectory prefilter: off\n'
fi
printf '  Output: %s\n\n' "$OUT_DIR"

cd "$ROOT"
exec python3 -u evaluation/run_eval.py \
  --data-root "$DATA_ROOT" \
  --domain "$DOMAIN" \
  --tier small \
  --method agentrunbook_c_v2 \
  --output-dir "$OUT_DIR" \
  "${PREFILTER_ARGS[@]}" \
  --prompt-build-max-workers 8 \
  --reader-max-concurrent-requests 8 \
  --reader-temperature 0.6 \
  --reader-top-p 0.95 \
  --reader-top-k 20 \
  --reader-enable-thinking \
  --reader-timeout-seconds 43200 \
  --max-completion-tokens 20000 \
  --memory-context-max-tokens 200000 \
  --evaluator-reasoning-effort medium \
  --evaluator-max-completion-tokens 4096 \
  --evaluator-timeout-seconds 43200 \
  --openai-sdk-context-soft-chars 500000 \
  --openai-sdk-context-hard-chars 750000 \
  --openai-sdk-context-recent-tool-outputs 4 \
  --openai-sdk-context-receipt-chars 1200
