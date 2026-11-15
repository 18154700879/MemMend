#!/usr/bin/env bash
set -euo pipefail

A18_MODE=${1:-run}
if [[ $# -gt 1 || ( "$A18_MODE" != run && "$A18_MODE" != --dry-run ) ]]; then
  echo "Usage: bash run_full.sh [--dry-run]" >&2
  exit 2
fi

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate MABench
cd /Users/ss/projects_0915/MemEval
export PROPMEM_PYTHON=/opt/anaconda3/envs/MABench/bin/python
export PYTHONNOUSERSITE=1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export PROPMEM_PROFILE=published_concurrent
export OPENAI_TIMEOUT_SECONDS=90
export OPENAI_MAX_RETRIES=1

A18_DIRECTORY=data/a18_rerun_20260913
A18_RESULTS="$A18_DIRECTORY/full1986_paced90"
A18_ARGS=(
  --data-file data/locomo10.json
  --replay-navigation data/a3_improvement_20260910/verified_navigation_replay.json
  --compare-with a18_a16_scope_review
  --output-dir "$A18_RESULTS"
  --memory-cache "$A18_DIRECTORY/memory_cache"
  --request-rpm 90
)

"$PROPMEM_PYTHON" "$A18_DIRECTORY/check_run.py" --preflight
if [[ "$A18_MODE" == --dry-run ]]; then
  exec "$PROPMEM_PYTHON" scripts/run_propmem_paired_benchmark.py "${A18_ARGS[@]}" --dry-run
fi
if [[ -e "$A18_RESULTS/manifest.json" ]]; then
  echo "ERROR: This rerun already has a manifest. Preserve it; use a new directory for another complete rerun." >&2
  exit 2
fi

A18_LOG="$A18_DIRECTORY/run_$(date +%Y%m%d_%H%M%S)_$$.log"
A18_RUNNER=(bash scripts/run_propmem_a3_comparison_foreground.sh)
if [[ -x /usr/bin/caffeinate ]]; then
  A18_RUNNER=(/usr/bin/caffeinate -i "${A18_RUNNER[@]}")
fi
echo "Log: /Users/ss/projects_0915/MemEval/$A18_LOG"
if "${A18_RUNNER[@]}" "${A18_ARGS[@]}" 2>&1 | tee "$A18_LOG"; then
  :
else
  A18_EXIT=$?
  echo "Launch or benchmark failed (exit $A18_EXIT). See $A18_LOG." >&2
  exit "$A18_EXIT"
fi

"$PROPMEM_PYTHON" scripts/analyze_propmem_targeted.py "$A18_RESULTS" --protocol "$A18_DIRECTORY/protocol.json" 2>&1 | tee -a "$A18_LOG"
"$PROPMEM_PYTHON" scripts/analyze_propmem_paired.py "$A18_RESULTS" --candidate a18_a16_scope_review --baseline a16_source_list_review 2>&1 | tee -a "$A18_LOG"
"$PROPMEM_PYTHON" "$A18_DIRECTORY/check_run.py" 2>&1 | tee -a "$A18_LOG"
