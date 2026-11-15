#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR=${1:-}

if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$(
    find "$ROOT/runs" -maxdepth 1 -type d \
      -name 'upstream_gateway_enterprise_label_aware_top10_reader_evidence_packet_selected_*' \
      -print | sort | tail -1
  )"
fi

[[ -n "$RUN_DIR" ]] || { echo "ERROR: no matching Reader evidence packet run found" >&2; exit 1; }
[[ "$RUN_DIR" = /* ]] || RUN_DIR="$ROOT/$RUN_DIR"
INPUT="$RUN_DIR/per_question.jsonl"
OUTPUT="$RUN_DIR/reader_packet_diagnostics.json"

[[ -f "$INPUT" ]] || { echo "ERROR: missing result file: $INPUT" >&2; exit 1; }

python3 - "$INPUT" "$OUTPUT" <<'PY'
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
rows = [
    json.loads(line)
    for line in input_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if not rows:
    raise SystemExit(f"ERROR: no result rows in {input_path}")

category_stats = defaultdict(Counter)
routes = Counter()
packet_statuses = Counter()
records = []

total = len(rows)
bar_width = 30
for index, row in enumerate(rows, start=1):
    filled = bar_width * index // total
    bar = "=" * filled + ">" + " " * max(bar_width - filled - 1, 0)
    print(
        f"\rExporting [{bar}] {index}/{total} "
        f"{row.get('question_id', '<unknown>')}",
        end="",
        file=sys.stderr,
        flush=True,
    )

    category = str(row.get("category", "unknown"))
    category_stats[category]["total"] += 1
    category_stats[category]["correct"] += bool(row.get("score_bool"))
    category_stats[category]["unknown"] += bool(row.get("is_unknown"))
    category_stats[category]["empty"] += not str(row.get("response_raw") or "").strip()

    metadata = row.get("memory_post_query_metadata")
    if isinstance(metadata, dict):
        routes[str(metadata.get("retrieval_route", "missing"))] += 1
        packet = metadata.get("reader_evidence_packet")
        if isinstance(packet, dict):
            packet_statuses[str(packet.get("status", "missing"))] += 1

    records.append(
        {
            "question_id": row.get("question_id"),
            "question_type": row.get("question_type"),
            "category": row.get("category"),
            "question_text": row.get("question_text"),
            "answer_gold": row.get("answer_gold"),
            "response_raw": row.get("response_raw"),
            "response_parsed_boxed": row.get("response_parsed_boxed"),
            "score_bool": row.get("score_bool"),
            "is_unknown": row.get("is_unknown"),
            "memory_context": row.get("memory_context"),
            "memory_context_token_count": row.get("memory_context_token_count"),
            "memory_context_was_truncated": row.get("memory_context_was_truncated"),
            "memory_post_query_metadata": metadata,
        }
    )

print(file=sys.stderr)
correct = sum(bool(row.get("score_bool")) for row in rows)
payload = {
    "source": str(input_path),
    "summary": {
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "unknown": sum(bool(row.get("is_unknown")) for row in rows),
        "empty_responses": sum(
            not str(row.get("response_raw") or "").strip() for row in rows
        ),
        "categories": {
            category: dict(category_stats[category])
            for category in ("static-abs", "dynamic-abs", "procedure-abs")
        },
        "routes": dict(routes),
        "packet_statuses": dict(packet_statuses),
    },
    "records": records,
}
output_path.write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(f"Wrote {output_path}")
print(f"Rows: {total}; correct: {correct}; unknown: {payload['summary']['unknown']}")
PY
