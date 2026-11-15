#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# All Reader/Judge, sampling, concurrency, and harness budgets are inherited
# from the matched A launcher. Only the evidence construction changes.
exec env NAVIGATION_MODE=semantic_top10 READER_EVIDENCE_MODE=complete_units \
  bash "$ROOT/run_navigation_mode_foreground.sh" "$@"
