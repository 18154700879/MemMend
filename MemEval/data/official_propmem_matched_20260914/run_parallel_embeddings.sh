#!/usr/bin/env bash
set -euo pipefail
cd /Users/ss/projects_0915/MemEval
export OFFICIAL_MAX_RETRIES=3
exec bash data/official_propmem_matched_20260914/run.sh \
  --output-dir data/official_propmem_matched_20260914/full1986_parallel_embeddings \
  --import-run data/official_propmem_matched_20260914/full1986_recovered "$@"
