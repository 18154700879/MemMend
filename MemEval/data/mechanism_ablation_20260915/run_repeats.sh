#!/usr/bin/env bash
set -euo pipefail
PROPMEM_TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROPMEM_TASK_ROOT"
for PROPMEM_REPETITION in 2 3; do
  PROPMEM_REPETITION_DIR="data/mechanism_ablation_20260915/scope_repeat${PROPMEM_REPETITION}"
  set -- --output-dir "$PROPMEM_REPETITION_DIR" --variants p1_full_focus --fresh-control \
    --sample-seed "202609150${PROPMEM_REPETITION}" --concurrency 8 --request-rpm 30
  if [ -f "$PROPMEM_REPETITION_DIR/manifest.json" ]; then
    set -- "$@" --resume
  fi
  bash data/mechanism_ablation_20260915/run.sh scripts/run_propmem_scope_ablation.py \
    "$@" > "data/mechanism_ablation_20260915/repeat${PROPMEM_REPETITION}_run.log" 2>&1
  .venv/bin/python -c 'import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[1],m["status"]); sys.exit(0 if m["status"]=="complete" else 1)' "$PROPMEM_REPETITION_DIR/manifest.json"
done
