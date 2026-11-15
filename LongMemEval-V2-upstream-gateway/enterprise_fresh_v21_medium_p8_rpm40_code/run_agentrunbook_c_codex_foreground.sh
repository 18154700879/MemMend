#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT=${DATA_ROOT:-$ROOT/data/longmemeval-v2}
DOMAIN=${DOMAIN:-enterprise}
RESUME=${RESUME:-0}
RUN_DIR=${RUN_DIR:-}
QUESTION_IDS=${QUESTION_IDS:-}
PROMPT_WORKERS=${PROMPT_WORKERS:-1}
KEYS_FILE=${KEYS_FILE:-$ROOT/keys_pool/set_keys.sh}
CODEX_BINARY=${CODEX_BINARY:-codex}
CODEX_GATEWAY_PROVIDER=${CODEX_GATEWAY_PROVIDER:-lme_gateway}
CODEX_GATEWAY_WIRE_API=${CODEX_GATEWAY_WIRE_API:-responses}

[[ $# -eq 0 ]] || { echo "Usage: DOMAIN=enterprise|web [QUESTION_IDS='id1,id2'] [RESUME=1 RUN_DIR=/path/to/run] $0" >&2; exit 2; }
[[ "$DOMAIN" == enterprise || "$DOMAIN" == web ]] || { echo "ERROR: DOMAIN must be enterprise or web" >&2; exit 2; }
[[ "$RESUME" == 0 || "$RESUME" == 1 ]] || { echo "ERROR: RESUME must be 0 or 1" >&2; exit 2; }
[[ "$PROMPT_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: PROMPT_WORKERS must be positive" >&2; exit 2; }
[[ "$CODEX_GATEWAY_WIRE_API" == responses ]] || { echo "ERROR: official Codex lane requires CODEX_GATEWAY_WIRE_API=responses" >&2; exit 2; }
if [[ "$RESUME" == 1 ]]; then
  [[ -n "$RUN_DIR" ]] || { echo "ERROR: RESUME=1 requires RUN_DIR" >&2; exit 2; }
  [[ -f "$RUN_DIR/prompt_build_manifest.json" ]] || { echo "ERROR: RUN_DIR is not a resumable run" >&2; exit 2; }
  OUT_DIR="$RUN_DIR"
else
  [[ -z "$RUN_DIR" ]] || { echo "ERROR: RUN_DIR requires RESUME=1" >&2; exit 2; }
  RUN_SUFFIX=agentrunbook_c_codex-v0117
  [[ -n "$QUESTION_IDS" ]] && RUN_SUFFIX="${RUN_SUFFIX}_selected"
  OUT_DIR="$ROOT/runs/upstream_gateway_${DOMAIN}_${RUN_SUFFIX}_$(date -u +%Y%m%d_%H%M%S)_$$"
fi
[[ -f "$KEYS_FILE" ]] || { echo "ERROR: missing key bootstrap file: $KEYS_FILE" >&2; exit 1; }
[[ -f "$DATA_ROOT/questions.jsonl" ]] || { echo "ERROR: invalid data root: $DATA_ROOT" >&2; exit 1; }
command -v "$CODEX_BINARY" >/dev/null 2>&1 || { echo "ERROR: Codex binary not found: $CODEX_BINARY" >&2; exit 1; }
command -v rg >/dev/null 2>&1 || { echo "ERROR: rg is required by Codex" >&2; exit 1; }
command -v find >/dev/null 2>&1 || { echo "ERROR: find is required by Codex" >&2; exit 1; }
CODEX_VERSION_OUTPUT=$("$CODEX_BINARY" --version 2>&1) || { echo "ERROR: failed to inspect Codex binary" >&2; exit 1; }
case " $CODEX_VERSION_OUTPUT " in
  *" 0.117.0 "*) ;;
  *) echo "ERROR: Codex CLI 0.117.0 is required; got: $CODEX_VERSION_OUTPUT" >&2; exit 1 ;;
esac

set +x
# shellcheck disable=SC1090
if ! source "$KEYS_FILE" >/dev/null 2>&1; then
  echo "ERROR: failed to load key bootstrap file" >&2
  exit 1
fi
set +x

export RETRIEVAL_AGENT_API_KEYS=${RETRIEVAL_AGENT_API_KEYS:-${OPENAI_API_KEYS:-}}
export RETRIEVAL_AGENT_API_KEY=${RETRIEVAL_AGENT_API_KEY:-${OPENAI_API_KEY:-}}
export CODEX_GATEWAY_API_KEY=${CODEX_GATEWAY_API_KEY:-${RETRIEVAL_AGENT_API_KEY:-}}
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}

has_credentials() {
  local plural_name=$1
  local singular_name=$2
  [[ -n ${!plural_name:-} || -n ${!singular_name:-} ]]
}
count_credentials() {
  local plural_name=$1
  local singular_name=$2
  local raw=${!plural_name:-${!singular_name:-}}
  printf '%s' "$raw" | tr ',\n' '\n\n' | grep -cve '^[[:space:]]*$' || true
}

has_credentials RETRIEVAL_AGENT_API_KEYS RETRIEVAL_AGENT_API_KEY || { echo "ERROR: missing Codex credentials" >&2; exit 1; }
has_credentials READER_API_KEYS READER_API_KEY || { echo "ERROR: missing Reader credentials" >&2; exit 1; }
has_credentials EVALUATOR_API_KEYS EVALUATOR_API_KEY || { echo "ERROR: missing Judge credentials" >&2; exit 1; }

GATEWAY_BASE_URL=${GATEWAY_BASE_URL:-${OPENAI_BASE_URL:-https://aigc.sankuai.com/v1/openai/native}}
export CODEX_BINARY
export CODEX_MODEL=gpt-5.4-mini
export CODEX_REASONING_EFFORT=xhigh
export CODEX_TIMEOUT_SECONDS=1800
export CODEX_MAX_RETRIES=3
export CODEX_GATEWAY_PROVIDER
export CODEX_GATEWAY_BASE_URL=${CODEX_GATEWAY_BASE_URL:-$GATEWAY_BASE_URL}
export CODEX_GATEWAY_API_KEYS_ENV=RETRIEVAL_AGENT_API_KEYS
export CODEX_GATEWAY_API_KEY_ENV=CODEX_GATEWAY_API_KEY
export CODEX_GATEWAY_WIRE_API
export READER_MODEL=userprofile_reader_2
export READER_BASE_URL="$GATEWAY_BASE_URL"
export READER_API_KEYS_ENV=READER_API_KEYS
export READER_API_KEY_ENV=READER_API_KEY
export EVALUATOR_MODEL=gpt-5.2
export EVALUATOR_BASE_URL="$GATEWAY_BASE_URL"
export EVALUATOR_API_KEYS_ENV=EVALUATOR_API_KEYS
export EVALUATOR_API_KEY_ENV=EVALUATOR_API_KEY
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy

printf 'Starting official AgentRunbook-C Codex-v0.117 lane in foreground\n'
printf '  Domain: %s Small | Runtime: %s\n' "$DOMAIN" "$CODEX_VERSION_OUTPUT"
printf '  Retrieval: %s/%s | wire_api=%s | credentials=%s\n' "$CODEX_MODEL" "$CODEX_REASONING_EFFORT" "$CODEX_GATEWAY_WIRE_API" "$(count_credentials RETRIEVAL_AGENT_API_KEYS RETRIEVAL_AGENT_API_KEY)"
printf '  Reader: %s (Qwen3.5-9B) | Judge: %s\n' "$READER_MODEL" "$EVALUATOR_MODEL"
printf '  Prompt workers: %s | attempts: %s | timeout: %ss\n' "$PROMPT_WORKERS" "$CODEX_MAX_RETRIES" "$CODEX_TIMEOUT_SECONDS"
printf '  Output: %s\n\n' "$OUT_DIR"

cd "$ROOT"
RUN_ARGS=(
  --data-root "$DATA_ROOT"
  --domain "$DOMAIN"
  --tier small
  --method agentrunbook_c
  --output-dir "$OUT_DIR"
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
)
[[ -n "$QUESTION_IDS" ]] && RUN_ARGS+=(--question-ids "$QUESTION_IDS")
[[ "$RESUME" == 1 ]] && RUN_ARGS+=(--resume-prompt-build)

exec python3 -u evaluation/run_eval.py "${RUN_ARGS[@]}"
