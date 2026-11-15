#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QUESTION_IDS="059974dd,109b334c,247bf724,329742b1,45d1e7f1,99bc5d0d,d1f82e80"

[[ $# -eq 0 ]] || { echo "Usage: $0" >&2; exit 2; }

exec env \
  DOMAIN=enterprise \
  QUESTION_IDS="$QUESTION_IDS" \
  EVIDENCE_SLICING=1 \
  READER_EVIDENCE_PACKET=1 \
  RETRIEVAL_TIMEOUT_SECONDS="${RETRIEVAL_TIMEOUT_SECONDS:-1200}" \
  RETRIEVAL_MAX_ATTEMPTS="${RETRIEVAL_MAX_ATTEMPTS:-2}" \
  RETRIEVAL_API_MAX_RETRIES="${RETRIEVAL_API_MAX_RETRIES:-1}" \
  PROMPT_WORKERS="${PROMPT_WORKERS:-5}" \
  bash "$ROOT/run_label_aware_top10_foreground.sh"
