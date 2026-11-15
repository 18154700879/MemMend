#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Inherit the matched baseline's models, sampling, timeouts, and retries.
# Run one domain at a time; no selective Reader re-sampling.
exec env NAVIGATION_MODE=semantic_top10 READER_EVIDENCE_MODE=evidence_first \
  bash "$ROOT/run_navigation_mode_foreground.sh" "$@"
