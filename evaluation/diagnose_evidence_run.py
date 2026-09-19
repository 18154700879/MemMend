"""Read-only retrieval diagnostics. Never print prompts, answers, or tool output.

The completed prompt checkpoint determines what the Reader receives. An Agent
timeout in a trace alone does not imply an empty final memory context.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any


STATUSES = {"finished", "attempt_timeout", "missing_output_file", "invalid_json", "invalid_schema",
            "internal_postprocess_error", "openai_sdk_error", "gateway_transport_error",
            "gateway_rate_limit", "gateway_server_error", "context_budget_exceeded", "max_turns_exceeded"}
ROUTES = {"agent", "evidence_first_agent", "evidence_first_fallback", "evidence_first_empty",
          "complete_evidence", "reader_evidence_packet", "agent_fallback"}
CANDIDATE_STATUSES = {"used", "no_fitting_evidence", "prefilter_unavailable", "candidate_preparation_failed",
                      "not_prepared"}


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _label(value: Any, allowed: set[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "unknown"


def _integer(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def diagnose(run_dir: Path, *, inspect_events: bool = False) -> dict[str, Any]:
    unreadable = 0

    def read(path: Path) -> dict[str, Any] | None:
        nonlocal unreadable
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Expected an object")
            return payload
        except (OSError, ValueError, UnicodeError):
            unreadable += 1
            return None

    rows: dict[str, dict[str, Any]] = {}
    invalid_checkpoints = 0
    for path in sorted((run_dir / "prompt_row_checkpoints").glob("*.json")):
        payload = read(path)
        if payload is None:
            continue
        row = _object(payload.get("row"))
        qid = row.get("question_id")
        if (not isinstance(qid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", qid)
                or not isinstance(row.get("memory_context"), list) or qid in rows):
            invalid_checkpoints += 1
            continue
        rows[qid] = row

    traces: dict[str, dict[str, Any]] = {}
    attempts = Counter()
    question_timeouts: set[str] = set()
    missing_outputs: set[str] = set()
    event_counts = Counter()
    for question_dir in sorted((run_dir / "query_traces").glob("*")):
        if not question_dir.is_dir() or not re.fullmatch(r"[A-Za-z0-9_-]+", question_dir.name):
            continue
        dirs = [path for path in question_dir.glob("attempt_*")
                if path.is_dir() and re.fullmatch(r"attempt_\d+", path.name)]
        dirs.sort(key=lambda path: int(path.name.split("_")[-1]))
        latest: dict[str, Any] = {}
        for attempt_dir in dirs:
            # Only the newest attempt is "latest", even if it has no summary yet.
            latest = {}
            summary_path = attempt_dir / "summary.json"
            if summary_path.exists():
                latest = read(summary_path) or {}
                status = _label(latest.get("status_after"), STATUSES)
                attempts[status] += 1
                if status == "attempt_timeout" or latest.get("timed_out") is True:
                    question_timeouts.add(question_dir.name)
                if status == "missing_output_file":
                    missing_outputs.add(question_dir.name)
            if inspect_events and (attempt_dir / "events.json").exists():
                events = read(attempt_dir / "events.json") or {}
                calls = events.get("tool_calls")
                for call in calls if isinstance(calls, list) else []:
                    call = _object(call)
                    if call.get("tool") == "save_memory":
                        event_counts["save_memory_ok" if call.get("saved") is True else "save_memory_failed"] += 1
                    # Inspect locally but emit counts only, never raw commands/results.
                    serialized = json.dumps(call).lower()
                    if "apply_patch" in serialized and any(marker in serialized for marker in
                            ("command not found", "not found", "not recognized")):
                        event_counts["apply_patch_missing"] += 1
        if dirs:
            traces[question_dir.name] = latest

    delivery_counts = Counter()
    route_counts = Counter()
    problems = []
    empty_ids = []
    timeout_with_memory = []
    for qid in sorted(set(rows) | set(traces)):
        row = rows.get(qid)
        summary = traces.get(qid, {})
        if row is None:
            delivery = "uncheckpointed"
            item_count = None
            route = "unknown"
        else:
            item_count = len(row["memory_context"])
            delivery = "checkpoint_nonempty" if item_count else "checkpoint_empty"
            route = _label(_object(row.get("memory_post_query_metadata")).get("retrieval_route"), ROUTES)
            route_counts[route] += 1
            if not item_count:
                empty_ids.append(qid)
            elif qid in question_timeouts:
                timeout_with_memory.append(qid)
        delivery_counts[delivery] += 1
        if qid in question_timeouts or qid in missing_outputs or delivery != "checkpoint_nonempty":
            problems.append({
                "question_id": qid, "delivery": delivery, "retrieval_route": route,
                "memory_context_item_count": item_count,
                "latest_agent_status": _label(summary.get("status_after"), STATUSES),
                "tool_call_count": _integer(summary.get("tool_call_count")),
                "candidate_status": _label(_object(summary.get("evidence_first_candidates")).get("status"),
                                            CANDIDATE_STATUSES),
                "had_timeout": qid in question_timeouts, "had_missing_output": qid in missing_outputs,
            })

    return {
        "completed_checkpoints": len(rows),
        "delivery_counts": dict(delivery_counts),
        "completed_route_counts": dict(route_counts),
        "attempt_status_counts": dict(attempts),
        "timeout_question_count": len(question_timeouts),
        "timeout_with_completed_memory": timeout_with_memory,
        "completed_empty_question_ids": empty_ids,
        "unreadable_files_may_be_in_progress": unreadable,
        "invalid_or_duplicate_checkpoints": invalid_checkpoints,
        "event_counts": dict(event_counts),
        "problem_questions": problems,
        "note": "Only prompt checkpoints establish final memory. Uncheckpointed traces may be running or interrupted. "
                "Normal resume retains completed empty checkpoints. Nonempty memory does not establish answer correctness.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json", action="store_true", help="Print machine-readable diagnostics")
    parser.add_argument("--inspect-events", action="store_true", help="Count tool failures without displaying tool content")
    args = parser.parse_args()
    if not args.run_dir.is_dir() or not any((args.run_dir / name).exists() for name in
            ("prompt_build_manifest.json", "prompt_row_checkpoints", "query_traces")):
        parser.error("run_dir must contain prompt checkpoints, a manifest, or query_traces")
    report = diagnose(args.run_dir, inspect_events=args.inspect_events)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
        return
    print(f"Completed prompt checkpoints: {report['completed_checkpoints']}")
    for key in ("delivery_counts", "completed_route_counts", "attempt_status_counts", "event_counts"):
        print(f"{key}: {json.dumps(report[key], sort_keys=True)}")
    print(f"Timeout questions with completed nonempty memory: {len(report['timeout_with_completed_memory'])}")
    print("Completed empty question IDs: " + (", ".join(report["completed_empty_question_ids"]) or "none"))
    print(f"Unreadable/in-progress files: {report['unreadable_files_may_be_in_progress']}; "
          f"invalid/duplicate checkpoints: {report['invalid_or_duplicate_checkpoints']}")
    for problem in report["problem_questions"]:
        print("{question_id}: {delivery} route={retrieval_route} latest_agent={latest_agent_status} "
              "items={memory_context_item_count} tools={tool_call_count} candidates={candidate_status}".format(**problem))
    print(report["note"])


if __name__ == "__main__":
    main()
