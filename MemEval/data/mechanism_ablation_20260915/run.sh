#!/usr/bin/env bash
set -euo pipefail
PROPMEM_TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PROPMEM_TASK_ROOT/../LongMemEval-V2_old/keys_pool/set_keys.sh" >/dev/null 2>&1
export READER_MODEL="gpt-4.1-mini"
export RETRIEVAL_AGENT_MODEL="gpt-4.1-mini"
export EVALUATOR_MODEL="gpt-5.2"
export READER_BASE_URL="https://aigc.sankuai.com/v1/openai/native"
export RETRIEVAL_AGENT_BASE_URL="https://aigc.sankuai.com/v1/openai/native"
export EVALUATOR_BASE_URL="https://aigc.sankuai.com/v1/openai/native"
export OPENAI_TIMEOUT_SECONDS="600"
export OPENAI_MAX_RETRIES="2"
export PYTHONPATH="$PROPMEM_TASK_ROOT/src"
cd "$PROPMEM_TASK_ROOT"
exec /usr/bin/caffeinate -i "$PROPMEM_TASK_ROOT/.venv/bin/python" -u "$@"
