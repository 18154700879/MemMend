#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
KEYS_FILE=${KEYS_FILE:-/Users/ss/projects_0915/LongMemEval-V2/keys_pool/set_keys.sh}
PYTHON_COMMAND=(uv run python)
if [[ -n ${PROPMEM_PYTHON:-} ]]; then
  [[ -x "$PROPMEM_PYTHON" ]] || { echo "ERROR: PROPMEM_PYTHON must be an executable Python path" >&2; exit 2; }
  PYTHON_COMMAND=("$PROPMEM_PYTHON")
  export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
fi

# Preserve caller-supplied non-secret configuration if the key bootstrap also
# exports model or endpoint defaults.
CALLER_GATEWAY_BASE_URL=${GATEWAY_BASE_URL-}
CALLER_RETRIEVAL_AGENT_BASE_URL=${RETRIEVAL_AGENT_BASE_URL-}
CALLER_READER_BASE_URL=${READER_BASE_URL-}
CALLER_EMBEDDING_BASE_URL=${EMBEDDING_BASE_URL-}
CALLER_EVALUATOR_BASE_URL=${EVALUATOR_BASE_URL-}
CALLER_PROPMEM_PROFILE=${PROPMEM_PROFILE-}
CALLER_PROPMEM_RETRIEVAL=${PROPMEM_RETRIEVAL-}
CALLER_RETRIEVAL_AGENT_MODEL=${RETRIEVAL_AGENT_MODEL-}
CALLER_READER_MODEL=${READER_MODEL-}
CALLER_READER_CONCURRENCY=${READER_CONCURRENCY-}
CALLER_EVALUATOR_MODEL=${EVALUATOR_MODEL-}
CALLER_EMBEDDING_MODEL=${EMBEDDING_MODEL-}
CALLER_EMBEDDING_BATCH_SIZE=${EMBEDDING_BATCH_SIZE-}
CALLER_EMBEDDING_PARSE_RETRIES=${EMBEDDING_PARSE_RETRIES-}
CALLER_READER_MAX_TOKENS=${READER_MAX_TOKENS-}
CALLER_OPENAI_MAX_RETRIES=${OPENAI_MAX_RETRIES-}
CALLER_OPENAI_TIMEOUT_SECONDS=${OPENAI_TIMEOUT_SECONDS-}

[[ -f "$KEYS_FILE" ]] || { echo "ERROR: missing key bootstrap file: $KEYS_FILE" >&2; exit 1; }

set +x
# shellcheck disable=SC1090
if ! source "$KEYS_FILE" >/dev/null 2>&1; then
  echo "ERROR: failed to load key bootstrap file" >&2
  exit 1
fi
set +x

GATEWAY_BASE_URL=${CALLER_GATEWAY_BASE_URL:-${GATEWAY_BASE_URL:-https://aigc.sankuai.com/v1/openai/native}}
PROPMEM_PROFILE=${CALLER_PROPMEM_PROFILE:-published}
case "$PROPMEM_PROFILE" in
  published)
    RETRIEVAL_AGENT_MODEL=gpt-4.1-mini
    READER_MODEL=gpt-4.1-mini
    READER_CONCURRENCY=1
    JUDGE_CONCURRENCY=1
    READER_MAX_TOKENS=500
    EVALUATOR_MODEL=gpt-5.2
    EMBEDDING_MODEL=text-embedding-3-small
    ;;
  published_concurrent)
    RETRIEVAL_AGENT_MODEL=gpt-4.1-mini
    READER_MODEL=gpt-4.1-mini
    READER_CONCURRENCY=10
    JUDGE_CONCURRENCY=10
    READER_MAX_TOKENS=500
    EVALUATOR_MODEL=gpt-5.2
    EMBEDDING_MODEL=text-embedding-3-small
    ;;
  internal_gateway)
    RETRIEVAL_AGENT_MODEL=gpt-5.4-mini
    READER_MODEL=userprofile_reader_3
    READER_CONCURRENCY=${CALLER_READER_CONCURRENCY:-10}
    JUDGE_CONCURRENCY=1
    READER_MAX_TOKENS=${CALLER_READER_MAX_TOKENS:-16384}
    EVALUATOR_MODEL=gpt-5.2
    EMBEDDING_MODEL=userprofile_gotchas
    ;;
  *)
    echo "ERROR: PROPMEM_PROFILE must be published, published_concurrent, or internal_gateway" >&2
    exit 1
    ;;
esac
PROPMEM_RETRIEVAL=${CALLER_PROPMEM_RETRIEVAL:-weighted}
case "$PROPMEM_RETRIEVAL" in
  weighted|a1_rrf|a2_raw_sessions|a3_raw_sessions_adjacent|a4_raw_sessions_budgeted|a5_metadata_only|a5_policy_only|a5_exact_source_query_guided|a6_a3_draft_verify) ;;
  *)
    echo "ERROR: unsupported PROPMEM_RETRIEVAL: $PROPMEM_RETRIEVAL" >&2
    exit 1
    ;;
esac
EMBEDDING_BATCH_SIZE=${CALLER_EMBEDDING_BATCH_SIZE:-${EMBEDDING_BATCH_SIZE:-32}}
EMBEDDING_PARSE_RETRIES=${CALLER_EMBEDDING_PARSE_RETRIES:-${EMBEDDING_PARSE_RETRIES:-2}}
OPENAI_MAX_RETRIES=${CALLER_OPENAI_MAX_RETRIES:-${OPENAI_MAX_RETRIES:-2}}
OPENAI_TIMEOUT_SECONDS=${CALLER_OPENAI_TIMEOUT_SECONDS:-${OPENAI_TIMEOUT_SECONDS:-600}}

[[ "$READER_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || {
  echo "ERROR: READER_CONCURRENCY must be a positive integer" >&2
  exit 1
}
[[ "$JUDGE_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || {
  echo "ERROR: JUDGE_CONCURRENCY must be a positive integer" >&2
  exit 1
}

export RETRIEVAL_AGENT_API_KEYS=${RETRIEVAL_AGENT_API_KEYS:-${OPENAI_API_KEYS:-}}
export RETRIEVAL_AGENT_API_KEY=${RETRIEVAL_AGENT_API_KEY:-${OPENAI_API_KEY:-}}
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}
export EMBEDDING_API_KEYS=${EMBEDDING_API_KEYS:-${OPENAI_API_KEYS:-}}
export EMBEDDING_API_KEY=${EMBEDDING_API_KEY:-${OPENAI_API_KEY:-}}

has_credentials() {
  local plural_name=$1
  local singular_name=$2
  [[ -n ${!plural_name:-} || -n ${!singular_name:-} ]]
}

has_credentials RETRIEVAL_AGENT_API_KEYS RETRIEVAL_AGENT_API_KEY || { echo "ERROR: missing extraction credentials" >&2; exit 1; }
has_credentials READER_API_KEYS READER_API_KEY || { echo "ERROR: missing Reader credentials" >&2; exit 1; }
has_credentials EMBEDDING_API_KEYS EMBEDDING_API_KEY || { echo "ERROR: missing embedding credentials" >&2; exit 1; }

export GATEWAY_BASE_URL
export PROPMEM_PROFILE
export PROPMEM_RETRIEVAL
export RETRIEVAL_AGENT_BASE_URL=${CALLER_RETRIEVAL_AGENT_BASE_URL:-$GATEWAY_BASE_URL}
export RETRIEVAL_AGENT_MODEL
export READER_BASE_URL=${CALLER_READER_BASE_URL:-$GATEWAY_BASE_URL}
export READER_MODEL
export READER_CONCURRENCY
export JUDGE_CONCURRENCY
export EVALUATOR_BASE_URL=${CALLER_EVALUATOR_BASE_URL:-$GATEWAY_BASE_URL}
export EVALUATOR_MODEL
export EMBEDDING_BASE_URL=${CALLER_EMBEDDING_BASE_URL:-$GATEWAY_BASE_URL}
export EMBEDDING_MODEL
export EMBEDDING_BATCH_SIZE
export EMBEDDING_PARSE_RETRIES
export READER_MAX_TOKENS
export OPENAI_MAX_RETRIES
export OPENAI_TIMEOUT_SECONDS
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

PROBE_ONLY=0
SKIP_JUDGE=0
READER_ONLY_PROBE=0
RUN_ARGS=(
  --benchmark locomo
  --systems propmem
  --propmem-retrieval "$PROPMEM_RETRIEVAL"
  --run-label gateway
)
for arg in "$@"; do
  case "$arg" in
    --probe-only) PROBE_ONLY=1 ;;
    --replay-navigation)
      READER_ONLY_PROBE=1
      RUN_ARGS+=("$arg")
      ;;
    --skip-judge)
      SKIP_JUDGE=1
      RUN_ARGS+=("$arg")
      ;;
    *) RUN_ARGS+=("$arg") ;;
  esac
done
if [[ "$SKIP_JUDGE" != "1" ]]; then
  has_credentials EVALUATOR_API_KEYS EVALUATOR_API_KEY || { echo "ERROR: missing evaluator credentials" >&2; exit 1; }
fi

count_credentials() {
  local plural_name=$1
  local singular_name=$2
  local raw=${!plural_name:-${!singular_name:-}}
  printf '%s' "$raw" | tr ',\n' '\n\n' | grep -cve '^[[:space:]]*$' || true
}

printf 'Starting PropMem LoCoMo gateway evaluation in foreground\n'
printf '  Profile: %s\n' "$PROPMEM_PROFILE"
printf '  Retrieval: %s\n' "$PROPMEM_RETRIEVAL"
printf '  Extraction: %s (%s credentials)\n' "$RETRIEVAL_AGENT_MODEL" "$(count_credentials RETRIEVAL_AGENT_API_KEYS RETRIEVAL_AGENT_API_KEY)"
printf '  Reader: %s (%s credentials; concurrency=%s; max_tokens=%s)\n' "$READER_MODEL" "$(count_credentials READER_API_KEYS READER_API_KEY)" "$READER_CONCURRENCY" "$READER_MAX_TOKENS"
printf '  Embedding: %s (%s credentials; batch=%s)\n' "$EMBEDDING_MODEL" "$(count_credentials EMBEDDING_API_KEYS EMBEDDING_API_KEY)" "$EMBEDDING_BATCH_SIZE"
if [[ "$SKIP_JUDGE" == "1" ]]; then
  printf '  Judge: disabled\n'
else
  printf '  Judge: %s (%s credentials; concurrency=%s)\n' "$EVALUATOR_MODEL" "$(count_credentials EVALUATOR_API_KEYS EVALUATOR_API_KEY)" "$JUDGE_CONCURRENCY"
fi
printf '  Gateway: %s | retries=%s | timeout=%ss\n\n' "$GATEWAY_BASE_URL" "$OPENAI_MAX_RETRIES" "$OPENAI_TIMEOUT_SECONDS"

cd "$ROOT"
PROBE_ARGS=(--profile "$PROPMEM_PROFILE")
if [[ "$SKIP_JUDGE" == "1" ]]; then
  PROBE_ARGS+=(--skip-judge)
fi
if [[ "$READER_ONLY_PROBE" == "1" ]]; then
  PROBE_ARGS+=(--reader-only)
fi
"${PYTHON_COMMAND[@]}" -u scripts/probe_propmem_gateway.py "${PROBE_ARGS[@]}"
if [[ "$PROBE_ONLY" == "1" ]]; then
  exit 0
fi

RUNNER_SCRIPT=scripts/run_full_benchmark.py
if [[ ${PROPMEM_PAIRED:-0} == 1 ]]; then
  RUNNER_SCRIPT=scripts/run_propmem_paired_benchmark.py
fi
exec "${PYTHON_COMMAND[@]}" -u "$RUNNER_SCRIPT" "${RUN_ARGS[@]}"
