#!/usr/bin/env bash
set -euo pipefail
cd /Users/ss/projects_0915/MemEval
exec bash scripts/run_propmem_a3_comparison_foreground.sh --data-file data/locomo10.json --replay-navigation data/a3_improvement_20260910/verified_navigation_replay.json --compare-with a16_source_list_review --output-dir data/a16_full_20260912/full1986_paced90 --memory-cache data/a16_full_20260912/memory_cache --request-rpm 90
