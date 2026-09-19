#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="$ROOT/data/longmemeval-v2"
QUESTIONS_PATH="$DATA_ROOT/questions.jsonl"

[[ $# -eq 0 ]] || { echo "Usage: $0" >&2; exit 2; }
[[ -f "$QUESTIONS_PATH" ]] || { echo "ERROR: missing questions file: $QUESTIONS_PATH" >&2; exit 1; }

QUESTION_IDS="$(
  QUESTIONS_PATH="$QUESTIONS_PATH" python3 - <<'PY'
import json
import os
import sys
from collections import Counter
from pathlib import Path

wanted_counts = {
    "static-environment-abs": 24,
    "dynamic-environment-abs": 20,
    "procedure-abs": 12,
}
selected = []
for line in Path(os.environ["QUESTIONS_PATH"]).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if (
        row.get("domain") == "enterprise"
        and row.get("question_type") in wanted_counts
    ):
        selected.append(row)

counts = Counter(row["question_type"] for row in selected)
actual_counts = {name: counts[name] for name in wanted_counts}
if actual_counts != wanted_counts:
    raise SystemExit(
        f"Refusing to run: expected {wanted_counts}, found {actual_counts}"
    )

question_ids = [row.get("id") for row in selected]
if any(not isinstance(question_id, str) or not question_id for question_id in question_ids):
    raise SystemExit("Refusing to run: selected question has an invalid ID")
if len(question_ids) != 56 or len(set(question_ids)) != 56:
    raise SystemExit(
        "Refusing to run: expected 56 unique IDs, found "
        f"{len(question_ids)} rows / {len(set(question_ids))} unique IDs"
    )

print(
    "Verified Enterprise abs subset: "
    "static-abs=24, dynamic-abs=20, procedure-abs=12, total=56",
    file=sys.stderr,
)
print(",".join(question_ids))
PY
)"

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
