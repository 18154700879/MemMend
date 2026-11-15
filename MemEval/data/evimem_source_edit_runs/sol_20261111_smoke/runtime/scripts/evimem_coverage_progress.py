#!/usr/bin/env python3
"""Print a compact, read-only campaign progress summary without prompt content."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    state = json.loads((directory / "status.json").read_text())
    evaluation = directory / "evaluation"
    plan = json.loads((directory / "plan.json").read_text())
    active = state.get("jobs", {}).get("evaluation", {})
    physical = []
    for path in (evaluation / "physical_traces").rglob("*.json"):
        physical.append(json.loads(path.read_text()))
    errors = Counter(
        (str(row.get("error", {}).get("type")), str(row.get("error", {}).get("status_code")))
        for row in physical if row.get("status") == "error"
    )
    checkpoint_statuses = Counter(
        json.loads(path.read_text())["record"]["status"]
        for path in (evaluation / "result_checkpoints").glob("*.json")
    )
    output = {
        "at": datetime.now(timezone.utc).isoformat(),
        "campaign": directory.name,
        "status": state["status"],
        "stage": active.get("stage"),
        "attempt": active.get("attempt"),
        "questions": plan["questions"],
        "expected_cells": plan["questions"] * len(plan["arms"]),
        "generated_checkpoint_cells": sum(checkpoint_statuses.values()),
        "completed_checkpoint_cells": sum(
            count for status, count in checkpoint_statuses.items()
            if status in {"ok", "complete", "budget_exhausted"}
        ),
        "checkpoint_status_counts": dict(sorted(checkpoint_statuses.items())),
        "physical_requests": len(physical),
        "physical_successes": sum(row["status"] == "complete" for row in physical),
        "physical_errors": {"/".join(k): v for k, v in sorted(errors.items())},
        "progress": active.get("progress"),
    }
    if (evaluation / "scores.jsonl").exists():
        with (evaluation / "scores.jsonl").open() as stream:
            output["scored_cells"] = sum(bool(line.strip()) for line in stream)
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
