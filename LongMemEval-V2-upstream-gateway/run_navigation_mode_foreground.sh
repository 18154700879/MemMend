#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT=${DATA_ROOT:-"$ROOT/data/longmemeval-v2"}
DOMAIN=${DOMAIN:-enterprise}
NAVIGATION_MODE=${NAVIGATION_MODE:-agent_only}
READER_EVIDENCE_MODE=${READER_EVIDENCE_MODE:-agent_spans}
TOP10_FOCUSED_SEARCH=${TOP10_FOCUSED_SEARCH:-0}
TOP10_MEMORY_OUTPUT_TOOL=${TOP10_MEMORY_OUTPUT_TOOL:-0}
TOP10_QUERY_IMAGE_INPUT=${TOP10_QUERY_IMAGE_INPUT:-0}
BASELINE_RUN_DIR=${BASELINE_RUN_DIR:-}
RESUME=${RESUME:-0}
RUN_DIR=${RUN_DIR:-}
QUESTION_IDS=${QUESTION_IDS:-}
PROMPT_WORKERS=${PROMPT_WORKERS:-8}
RETRIEVAL_TIMEOUT_SECONDS=${RETRIEVAL_TIMEOUT_SECONDS:-1800}
RETRIEVAL_MAX_ATTEMPTS=${RETRIEVAL_MAX_ATTEMPTS:-1}
RETRIEVAL_API_MAX_RETRIES=${RETRIEVAL_API_MAX_RETRIES:-2}
KEYS_FILE=${KEYS_FILE:-"$ROOT/keys_pool/set_keys.sh"}

[[ $# -eq 0 ]] || { echo "Usage: DOMAIN=enterprise|web NAVIGATION_MODE=agent_only|semantic_top10|label_aware_top10 [QUESTION_IDS='id1,id2'] [RESUME=1 RUN_DIR=/path/to/run] $0" >&2; exit 2; }
[[ "$DOMAIN" == enterprise || "$DOMAIN" == web ]] || { echo "ERROR: DOMAIN must be enterprise or web" >&2; exit 2; }
case "$NAVIGATION_MODE" in
  agent_only|semantic_top10|label_aware_top10) ;;
  *) echo "ERROR: NAVIGATION_MODE must be agent_only, semantic_top10, or label_aware_top10" >&2; exit 2 ;;
esac
case "$READER_EVIDENCE_MODE" in
  agent_spans|complete_units|evidence_first) ;;
  *) echo "ERROR: READER_EVIDENCE_MODE must be agent_spans, complete_units, or evidence_first" >&2; exit 2 ;;
esac
if [[ "$READER_EVIDENCE_MODE" == complete_units ]]; then
  [[ "$NAVIGATION_MODE" == semantic_top10 ]] || { echo "ERROR: B requires NAVIGATION_MODE=semantic_top10" >&2; exit 2; }
else
  [[ -z "$BASELINE_RUN_DIR" ]] || { echo "ERROR: BASELINE_RUN_DIR is only supported for B" >&2; exit 2; }
fi
if [[ "$READER_EVIDENCE_MODE" == evidence_first ]]; then
  [[ "$NAVIGATION_MODE" == semantic_top10 ]] || { echo "ERROR: evidence_first requires semantic_top10" >&2; exit 2; }
fi
[[ "$TOP10_FOCUSED_SEARCH" == 0 || "$TOP10_FOCUSED_SEARCH" == 1 ]] || { echo "ERROR: TOP10_FOCUSED_SEARCH must be 0 or 1" >&2; exit 2; }
[[ "$TOP10_MEMORY_OUTPUT_TOOL" == 0 || "$TOP10_MEMORY_OUTPUT_TOOL" == 1 ]] || { echo "ERROR: TOP10_MEMORY_OUTPUT_TOOL must be 0 or 1" >&2; exit 2; }
[[ "$TOP10_QUERY_IMAGE_INPUT" == 0 || "$TOP10_QUERY_IMAGE_INPUT" == 1 ]] || { echo "ERROR: TOP10_QUERY_IMAGE_INPUT must be 0 or 1" >&2; exit 2; }
if [[ "$TOP10_FOCUSED_SEARCH" == 1 ]]; then
  [[ "$NAVIGATION_MODE" == semantic_top10 && "$READER_EVIDENCE_MODE" == agent_spans ]] || { echo "ERROR: focused search requires semantic_top10 and agent_spans" >&2; exit 2; }
fi
[[ "$RESUME" == 0 || "$RESUME" == 1 ]] || { echo "ERROR: RESUME must be 0 or 1" >&2; exit 2; }
[[ "$PROMPT_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: PROMPT_WORKERS must be positive" >&2; exit 2; }
[[ "$RETRIEVAL_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*([.][0-9]+)?$ ]] || { echo "ERROR: RETRIEVAL_TIMEOUT_SECONDS must be positive" >&2; exit 2; }
[[ "$RETRIEVAL_MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: RETRIEVAL_MAX_ATTEMPTS must be positive" >&2; exit 2; }
[[ "$RETRIEVAL_API_MAX_RETRIES" =~ ^[0-9]+$ ]] || { echo "ERROR: RETRIEVAL_API_MAX_RETRIES must be non-negative" >&2; exit 2; }
if [[ "$RESUME" == 1 ]]; then
  [[ -n "$RUN_DIR" ]] || { echo "ERROR: RESUME=1 requires RUN_DIR" >&2; exit 2; }
  if [[ ! -f "$RUN_DIR/prompt_build_manifest.json" ]]; then
    printf 'ERROR: resume manifest not found at the supplied RUN_DIR.\n' >&2
    case "$RUN_DIR" in
      *$'\n'*|*$'\r'*)
        printf '  RUN_DIR contains a newline or carriage return; check pasted line breaks and indentation.\n' >&2
        ;;
    esac
    printf '  Launcher: %q\n' "$ROOT/run_navigation_mode_foreground.sh" >&2
    printf '  Working directory: %q\n' "$PWD" >&2
    printf '  RUN_DIR (shell escaped): %q\n' "$RUN_DIR" >&2
    printf '  Expected manifest (shell escaped): %q\n' "$RUN_DIR/prompt_build_manifest.json" >&2
    if [[ -d "$RUN_DIR" ]]; then
      if resume_physical_dir=$(cd -- "$RUN_DIR" && pwd -P); then
        printf '  Resolved run directory: %q\n' "$resume_physical_dir" >&2
      fi
    fi
    ls -ld -- "$RUN_DIR" "$RUN_DIR/prompt_build_manifest.json" >&2 || true
    exit 2
  fi
  OUT_DIR="$RUN_DIR"
else
  [[ -z "$RUN_DIR" ]] || { echo "ERROR: RUN_DIR requires RESUME=1" >&2; exit 2; }
  RUN_SUFFIX="${NAVIGATION_MODE}"
  [[ "$READER_EVIDENCE_MODE" == complete_units ]] && RUN_SUFFIX="${RUN_SUFFIX}_complete_units_b"
  [[ "$READER_EVIDENCE_MODE" == evidence_first ]] && RUN_SUFFIX="${RUN_SUFFIX}_evidence_first"
  [[ "$TOP10_MEMORY_OUTPUT_TOOL" == 1 ]] && RUN_SUFFIX="${RUN_SUFFIX}_saved"
  [[ "$TOP10_FOCUSED_SEARCH" == 1 ]] && RUN_SUFFIX="${RUN_SUFFIX}_focused"
  [[ "$TOP10_QUERY_IMAGE_INPUT" == 1 ]] && RUN_SUFFIX="${RUN_SUFFIX}_vision"
  [[ -n "$QUESTION_IDS" ]] && RUN_SUFFIX="${RUN_SUFFIX}_selected"
  OUT_DIR="$ROOT/runs/upstream_gateway_${DOMAIN}_${RUN_SUFFIX}_$(date -u +%Y%m%d_%H%M%S)_$$"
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
if [[ "$NAVIGATION_MODE" != agent_only ]]; then
  has_credentials EMBEDDING_API_KEYS EMBEDDING_API_KEY || { echo "ERROR: missing Embedding credentials" >&2; exit 1; }
fi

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
export READER_MODEL=${READER_MODEL:-userprofile_reader_2}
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

printf 'Starting AgentRunbook-C v2 %s Small evaluation in foreground\n' "$DOMAIN"
printf '  Navigation: %s\n' "$NAVIGATION_MODE"
printf '  Reader evidence: %s\n' "$READER_EVIDENCE_MODE"
printf '  Retrieval: %s | Reader: %s | Judge: %s\n' "$OPENAI_SDK_MODEL" "$READER_MODEL" "$EVALUATOR_MODEL"
printf '  Focused search: %s | Save-memory tool: %s\n' "$TOP10_FOCUSED_SEARCH" "$TOP10_MEMORY_OUTPUT_TOOL"
printf '  Question image supplied to retrieval model: %s\n' "$TOP10_QUERY_IMAGE_INPUT"
printf '  Prompt workers: %s | Retrieval attempts: %s | Reader workers: 4\n' "$PROMPT_WORKERS" "$RETRIEVAL_MAX_ATTEMPTS"
printf '  Retrieval timeout: %ss per attempt | HTTP retries per request: %s\n' "$RETRIEVAL_TIMEOUT_SECONDS" "$RETRIEVAL_API_MAX_RETRIES"
printf '  Output: %s\n\n' "$OUT_DIR"

cd "$ROOT"
RUN_ARGS=(
  --data-root "$DATA_ROOT"
  --domain "$DOMAIN"
  --tier small
  --method agentrunbook_c_v2
  --output-dir "$OUT_DIR"
  --c-v2-navigation-mode "$NAVIGATION_MODE"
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
if [[ "$READER_EVIDENCE_MODE" == complete_units ]]; then
  RUN_ARGS+=(
    --c-v2-complete-evidence
    --c-v2-complete-max-items "${B_MAX_ITEMS:-24}"
    --c-v2-complete-max-unit-chars "${B_MAX_UNIT_CHARS:-60000}"
    --c-v2-complete-max-total-chars "${B_MAX_TOTAL_CHARS:-200000}"
    --c-v2-complete-max-event-steps "${B_MAX_EVENT_STEPS:-6}"
  )
  [[ -n "$BASELINE_RUN_DIR" ]] && RUN_ARGS+=(--c-v2-baseline-run-dir "$BASELINE_RUN_DIR")
fi
if [[ "$READER_EVIDENCE_MODE" == evidence_first ]]; then
  RUN_ARGS+=(
    --c-v2-evidence-first
    --c-v2-evidence-first-action-alignment "${EVIDENCE_ACTION_ALIGNMENT:-auto}"
    --c-v2-evidence-first-max-items "${EVIDENCE_MAX_ITEMS:-16}"
    --c-v2-evidence-first-max-unit-chars "${EVIDENCE_MAX_UNIT_CHARS:-40000}"
    --c-v2-evidence-first-max-total-chars "${EVIDENCE_MAX_TOTAL_CHARS:-160000}"
    --c-v2-evidence-first-max-event-steps "${EVIDENCE_MAX_EVENT_STEPS:-6}"
  )
fi
[[ -n "$QUESTION_IDS" ]] && RUN_ARGS+=(--question-ids "$QUESTION_IDS")
[[ "$TOP10_FOCUSED_SEARCH" == 1 ]] && RUN_ARGS+=(--c-v2-focused-search)
[[ "$TOP10_MEMORY_OUTPUT_TOOL" == 1 ]] && RUN_ARGS+=(--c-v2-memory-output-tool)
[[ "$TOP10_QUERY_IMAGE_INPUT" == 1 ]] && RUN_ARGS+=(--c-v2-query-image-input)
[[ "$RESUME" == 1 ]] && RUN_ARGS+=(--resume-prompt-build)

exec python3 -u evaluation/run_eval.py "${RUN_ARGS[@]}"
