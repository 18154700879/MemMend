#!/usr/bin/env bash
set -euo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate MABench
cd /Users/ss/projects_0915/MemEval
export PROPMEM_PYTHON=/opt/anaconda3/envs/MABench/bin/python
export PYTHONNOUSERSITE=1
export PYTHONPATH=src
bash scripts/run_propmem_a3_comparison_foreground.sh --data-file data/locomo10.json --replay-navigation data/a3_improvement_20260910/verified_navigation_replay.json --compare-with a18_a16_scope_review --output-dir data/a18_score_first_20260912/full1986_paced90 --memory-cache data/a18_score_first_20260912/memory_cache --request-rpm 90
/opt/anaconda3/envs/MABench/bin/python scripts/analyze_propmem_targeted.py data/a18_score_first_20260912/full1986_paced90 --protocol data/a18_score_first_20260912/protocol.json
/opt/anaconda3/envs/MABench/bin/python scripts/analyze_propmem_paired.py data/a18_score_first_20260912/full1986_paced90 --candidate a18_a16_scope_review --baseline a16_source_list_review
