#!/usr/bin/env bash
set -euo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate MABench
cd /Users/ss/projects_0915/MemEval
set +x
source /Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh >/dev/null 2>&1
set +x
export PYTHONPATH=src PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PROPMEM_PROFILE=published_concurrent
export GATEWAY_BASE_URL=https://aigc.sankuai.com/v1/openai/native
export READER_BASE_URL="$GATEWAY_BASE_URL" EVALUATOR_BASE_URL="$GATEWAY_BASE_URL"
export RETRIEVAL_AGENT_BASE_URL="$GATEWAY_BASE_URL" EMBEDDING_BASE_URL="$GATEWAY_BASE_URL"
export READER_MODEL=gpt-4.1-mini RETRIEVAL_AGENT_MODEL=gpt-4.1-mini
export EVALUATOR_MODEL=gpt-5.2 EMBEDDING_MODEL=text-embedding-3-small
export READER_CONCURRENCY=10 JUDGE_CONCURRENCY=10 READER_MAX_TOKENS=500
export OPENAI_TIMEOUT_SECONDS=90 OPENAI_MAX_RETRIES=1
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}
export RETRIEVAL_AGENT_API_KEYS=${RETRIEVAL_AGENT_API_KEYS:-${OPENAI_API_KEYS:-}}
export RETRIEVAL_AGENT_API_KEY=${RETRIEVAL_AGENT_API_KEY:-${OPENAI_API_KEY:-}}
export EMBEDDING_API_KEYS=${EMBEDDING_API_KEYS:-${OPENAI_API_KEYS:-}}
export EMBEDDING_API_KEY=${EMBEDDING_API_KEY:-${OPENAI_API_KEY:-}}
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

A18_REUSE_ARGS=(
  --source-dir data/a16_full_20260912/full1986_paced90
  --output-dir data/a18_reuse_a16_20260913/full1986
  --request-rpm 90
  --max-phase-attempts 3
)
A18_REUSE_LOG="data/a18_reuse_a16_20260913/run_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log: $A18_REUSE_LOG"
/usr/bin/caffeinate -i /opt/anaconda3/envs/MABench/bin/python scripts/run_propmem_a18_reuse.py "${A18_REUSE_ARGS[@]}" "$@" 2>&1 | tee "$A18_REUSE_LOG"
