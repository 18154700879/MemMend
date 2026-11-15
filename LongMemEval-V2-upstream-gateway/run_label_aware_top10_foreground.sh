#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="$ROOT/data/longmemeval-v2"
DOMAIN=${DOMAIN:-enterprise}
RESUME=${RESUME:-0}
RUN_DIR=${RUN_DIR:-}
QUESTION_IDS=${QUESTION_IDS:-}
PROMPT_WORKERS=${PROMPT_WORKERS:-8}
RETRIEVAL_TIMEOUT_SECONDS=${RETRIEVAL_TIMEOUT_SECONDS:-1800}
RETRIEVAL_MAX_ATTEMPTS=${RETRIEVAL_MAX_ATTEMPTS:-1}
RETRIEVAL_API_MAX_RETRIES=${RETRIEVAL_API_MAX_RETRIES:-2}
EVIDENCE_SLICING=${EVIDENCE_SLICING:-0}
EVIDENCE_SLICE_RADIUS=${EVIDENCE_SLICE_RADIUS:-1}
EVIDENCE_SLICE_TOP_K=${EVIDENCE_SLICE_TOP_K:-12}
EVIDENCE_SLICES_PER_TRAJECTORY=${EVIDENCE_SLICES_PER_TRAJECTORY:-3}
EVIDENCE_SLICE_MAX_CHARS=${EVIDENCE_SLICE_MAX_CHARS:-6000}
READER_EVIDENCE_PACKET=${READER_EVIDENCE_PACKET:-0}
READER_PACKET_MAX_ITEMS=${READER_PACKET_MAX_ITEMS:-12}
READER_PACKET_MAX_ITEM_CHARS=${READER_PACKET_MAX_ITEM_CHARS:-6000}
READER_PACKET_MAX_TOTAL_CHARS=${READER_PACKET_MAX_TOTAL_CHARS:-72000}
KEYS_FILE="$ROOT/keys_pool/set_keys.sh"

[[ $# -eq 0 ]] || { echo "Usage: DOMAIN=enterprise|web [QUESTION_IDS='id1,id2'] [EVIDENCE_SLICING=1] [READER_EVIDENCE_PACKET=1] [RESUME=1 RUN_DIR=/path/to/run] $0" >&2; exit 2; }
[[ "$DOMAIN" == enterprise || "$DOMAIN" == web ]] || { echo "ERROR: DOMAIN must be enterprise or web" >&2; exit 2; }
[[ "$RESUME" == 0 || "$RESUME" == 1 ]] || { echo "ERROR: RESUME must be 0 or 1" >&2; exit 2; }
[[ "$PROMPT_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: PROMPT_WORKERS must be positive" >&2; exit 2; }
[[ "$RETRIEVAL_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*([.][0-9]+)?$ ]] || { echo "ERROR: RETRIEVAL_TIMEOUT_SECONDS must be positive" >&2; exit 2; }
[[ "$RETRIEVAL_MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: RETRIEVAL_MAX_ATTEMPTS must be positive" >&2; exit 2; }
[[ "$RETRIEVAL_API_MAX_RETRIES" =~ ^[0-9]+$ ]] || { echo "ERROR: RETRIEVAL_API_MAX_RETRIES must be non-negative" >&2; exit 2; }
[[ "$EVIDENCE_SLICING" == 0 || "$EVIDENCE_SLICING" == 1 ]] || { echo "ERROR: EVIDENCE_SLICING must be 0 or 1" >&2; exit 2; }
[[ "$EVIDENCE_SLICE_RADIUS" =~ ^[0-9]+$ ]] || { echo "ERROR: EVIDENCE_SLICE_RADIUS must be non-negative" >&2; exit 2; }
[[ "$EVIDENCE_SLICE_TOP_K" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: EVIDENCE_SLICE_TOP_K must be positive" >&2; exit 2; }
[[ "$EVIDENCE_SLICES_PER_TRAJECTORY" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: EVIDENCE_SLICES_PER_TRAJECTORY must be positive" >&2; exit 2; }
[[ "$EVIDENCE_SLICE_MAX_CHARS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: EVIDENCE_SLICE_MAX_CHARS must be positive" >&2; exit 2; }
[[ "$READER_EVIDENCE_PACKET" == 0 || "$READER_EVIDENCE_PACKET" == 1 ]] || { echo "ERROR: READER_EVIDENCE_PACKET must be 0 or 1" >&2; exit 2; }
[[ "$READER_PACKET_MAX_ITEMS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: READER_PACKET_MAX_ITEMS must be positive" >&2; exit 2; }
[[ "$READER_PACKET_MAX_ITEM_CHARS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: READER_PACKET_MAX_ITEM_CHARS must be positive" >&2; exit 2; }
[[ "$READER_PACKET_MAX_TOTAL_CHARS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: READER_PACKET_MAX_TOTAL_CHARS must be positive" >&2; exit 2; }
[[ "$READER_EVIDENCE_PACKET" == 0 || "$EVIDENCE_SLICING" == 1 ]] || { echo "ERROR: READER_EVIDENCE_PACKET=1 requires EVIDENCE_SLICING=1" >&2; exit 2; }
if [[ "$RESUME" == 1 ]]; then
  [[ -n "$RUN_DIR" ]] || { echo "ERROR: RESUME=1 requires RUN_DIR" >&2; exit 2; }
  [[ -f "$RUN_DIR/prompt_build_manifest.json" ]] || { echo "ERROR: RUN_DIR is not a resumable run" >&2; exit 2; }
  OUT_DIR="$RUN_DIR"
else
  [[ -z "$RUN_DIR" ]] || { echo "ERROR: RUN_DIR requires RESUME=1" >&2; exit 2; }
  RUN_SUFFIX=label_aware_top10
  [[ "$EVIDENCE_SLICING" == 1 ]] && RUN_SUFFIX=label_aware_top10_evidence_slices
  [[ "$READER_EVIDENCE_PACKET" == 1 ]] && RUN_SUFFIX=label_aware_top10_reader_evidence_packet
  [[ -n "$QUESTION_IDS" ]] && RUN_SUFFIX=${RUN_SUFFIX}_selected
  OUT_DIR="$ROOT/runs/upstream_gateway_${DOMAIN}_${RUN_SUFFIX}_$(date +%Y%m%d_%H%M%S)"
  [[ ! -e "$OUT_DIR" ]] || { echo "ERROR: output directory already exists: $OUT_DIR" >&2; exit 1; }
fi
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
export RETRIEVAL_AGENT_API_KEY=${RETRIEVAL_AGENT_API_KEY:-${OPENAI_API_KEY:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}
export EMBEDDING_API_KEY=${EMBEDDING_API_KEY:-${OPENAI_API_KEY:-}}

has_credentials() {
  local plural_name=$1
  local singular_name=$2
  [[ -n ${!plural_name:-} || -n ${!singular_name:-} ]]
}

has_credentials RETRIEVAL_AGENT_API_KEYS RETRIEVAL_AGENT_API_KEY || { echo "ERROR: missing Retrieval credentials" >&2; exit 1; }
has_credentials READER_API_KEYS READER_API_KEY || { echo "ERROR: missing Reader credentials" >&2; exit 1; }
has_credentials EVALUATOR_API_KEYS EVALUATOR_API_KEY || { echo "ERROR: missing Judge credentials" >&2; exit 1; }
has_credentials EMBEDDING_API_KEYS EMBEDDING_API_KEY || { echo "ERROR: missing Embedding credentials" >&2; exit 1; }

GATEWAY_BASE_URL=${GATEWAY_BASE_URL:-${OPENAI_BASE_URL:-https://aigc.sankuai.com/v1/openai/native}}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENAI_SDK_MODEL=gpt-5.4-mini
export OPENAI_SDK_REASONING_EFFORT=xhigh
export OPENAI_SDK_BASE_URL="$GATEWAY_BASE_URL"
export OPENAI_SDK_API_KEYS_ENV=RETRIEVAL_AGENT_API_KEYS
export OPENAI_SDK_API_KEY_ENV=RETRIEVAL_AGENT_API_KEY
export OPENAI_SDK_TIMEOUT_SECONDS="$RETRIEVAL_TIMEOUT_SECONDS"
export OPENAI_SDK_MAX_RETRIES="$RETRIEVAL_MAX_ATTEMPTS"
export OPENAI_SDK_API_MAX_RETRIES="$RETRIEVAL_API_MAX_RETRIES"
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

mkdir -p "$OUT_DIR"
printf 'Starting label-aware AgentRunbook-C v2 %s Small evaluation in foreground\n' "$DOMAIN"
printf '  Mode: %s\n' "$([[ "$RESUME" == 1 ]] && printf resume || printf fresh)"
printf '  Retrieval: %s | Reader: %s | Judge: %s\n' "$OPENAI_SDK_MODEL" "$READER_MODEL" "$EVALUATOR_MODEL"
printf '  Prompt workers: %s | Retrieval attempts: %s | Reader workers: 4\n' "$PROMPT_WORKERS" "$RETRIEVAL_MAX_ATTEMPTS"
printf '  Retrieval timeout: %ss per attempt | HTTP retries per request: %s\n' "$RETRIEVAL_TIMEOUT_SECONDS" "$RETRIEVAL_API_MAX_RETRIES"
printf '  Label-aware trajectory prefilter: userprofile_gotchas | top_k=10 | max_chars=16000 | batch=8\n'
if [[ "$EVIDENCE_SLICING" == 1 ]]; then
  printf '  Evidence slicing: on | radius=%s | top_k=%s | per_trajectory=%s | max_chars=%s\n' \
    "$EVIDENCE_SLICE_RADIUS" "$EVIDENCE_SLICE_TOP_K" \
    "$EVIDENCE_SLICES_PER_TRAJECTORY" "$EVIDENCE_SLICE_MAX_CHARS"
else
  printf '  Evidence slicing: off\n'
fi
if [[ "$READER_EVIDENCE_PACKET" == 1 ]]; then
  printf '  Reader evidence packet: on | max_items=%s | max_item_chars=%s | max_total_chars=%s\n' \
    "$READER_PACKET_MAX_ITEMS" "$READER_PACKET_MAX_ITEM_CHARS" \
    "$READER_PACKET_MAX_TOTAL_CHARS"
else
  printf '  Reader evidence packet: off\n'
fi
printf '  Output: %s\n\n' "$OUT_DIR"

cd "$ROOT"
RUN_ARGS=(
  --data-root "$DATA_ROOT"
  --domain "$DOMAIN"
  --tier small
  --method agentrunbook_c_v2
  --output-dir "$OUT_DIR"
  --c-v2-trajectory-prefilter
  --c-v2-prefilter-label-aware
  --c-v2-prefilter-top-k 10
  --c-v2-prefilter-max-trajectory-chars 16000
  --c-v2-prefilter-batch-size 8
  --prompt-build-max-workers "$PROMPT_WORKERS"
  --reader-max-concurrent-requests 4
  --reader-temperature 0.6
  --reader-top-p 0.95
  --reader-top-k 20
  --reader-enable-thinking
  --reader-timeout-seconds 43200
  --max-completion-tokens 20000
  --memory-context-max-tokens 200000
  --evaluator-reasoning-effort medium
  --evaluator-max-completion-tokens 4096
  --evaluator-timeout-seconds 43200
  --openai-sdk-context-soft-chars 500000
  --openai-sdk-context-hard-chars 750000
  --openai-sdk-context-recent-tool-outputs 4
  --openai-sdk-context-receipt-chars 1200
)
if [[ "$EVIDENCE_SLICING" == 1 ]]; then
  RUN_ARGS+=(
    --c-v2-prefilter-evidence-slicing
    --c-v2-prefilter-slice-radius "$EVIDENCE_SLICE_RADIUS"
    --c-v2-prefilter-slice-top-k "$EVIDENCE_SLICE_TOP_K"
    --c-v2-prefilter-slices-per-trajectory "$EVIDENCE_SLICES_PER_TRAJECTORY"
    --c-v2-prefilter-slice-max-chars "$EVIDENCE_SLICE_MAX_CHARS"
  )
fi
if [[ "$READER_EVIDENCE_PACKET" == 1 ]]; then
  RUN_ARGS+=(
    --c-v2-reader-evidence-packet
    --c-v2-reader-packet-max-items "$READER_PACKET_MAX_ITEMS"
    --c-v2-reader-packet-max-item-chars "$READER_PACKET_MAX_ITEM_CHARS"
    --c-v2-reader-packet-max-total-chars "$READER_PACKET_MAX_TOTAL_CHARS"
  )
fi
[[ -n "$QUESTION_IDS" ]] && RUN_ARGS+=(--question-ids "$QUESTION_IDS")
[[ "$RESUME" == 1 ]] && RUN_ARGS+=(--resume-prompt-build)

exec python3 -u evaluation/run_eval.py "${RUN_ARGS[@]}"
