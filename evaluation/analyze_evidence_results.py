"""Offline outcome/trace join for completed evaluations; no model calls.

By default the report contains counts, question IDs, and structured diagnostics.
--include-cases adds full evidence for two wrong and one correct question per
category; --all-wrong-cases includes every wrong case. --inspect-events counts
recorded tool calls without exporting commands or tool responses.
With --baseline-run, response transitions separate empty-output regressions
from nonempty wrong answers; review cases also include matched baseline evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
from typing import Any


CATEGORY_MAP = {"static-environment": "static", "dynamic-environment": "dynamic",
                "static-environment-abs": "static-abs", "dynamic-environment-abs": "dynamic-abs",
                "procedure": "procedure", "procedure-abs": "procedure-abs", "errors-gotchas": "gotchas"}
ROUTES = {"agent", "evidence_first_agent", "evidence_first_fallback", "evidence_first_empty",
          "reader_evidence_packet", "agent_fallback", "complete_evidence"}
ATTEMPT_STATUSES = {"finished", "attempt_timeout", "missing_output_file", "invalid_json", "invalid_schema",
                    "internal_postprocess_error", "openai_sdk_error", "gateway_transport_error", "gateway_rate_limit",
                    "gateway_server_error", "context_budget_exceeded", "max_turns_exceeded", "interrupted",
                    "complete_evidence_error"}


def result_directory(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError(
            "run directory is empty: RUN_DIR may be unset. Pass the actual runs/<experiment> directory "
            "containing per_question.jsonl."
        )
    path = Path(value).expanduser()
    if path.name == "per_question.jsonl" and path.is_file():
        path = path.parent
    if not (path / "per_question.jsonl").is_file():
        raise argparse.ArgumentTypeError(
            f"No per_question.jsonl in {path.resolve()}. Pass the completed experiment directory; "
            "locate it with: find runs -maxdepth 2 -name per_question.jsonl"
        )
    return path


def object_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"Invalid result JSON at line {number}") from None
            qid = object_value(row).get("question_id")
            if (not isinstance(qid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", qid)
                    or qid in rows or type(row.get("score_bool")) is not bool
                    or type(row.get("is_unknown")) is not bool
                    or not isinstance(row.get("memory_context"), list)):
                raise ValueError(f"Invalid or duplicate result row at line {number}")
            rows[qid] = row
    if not rows:
        raise ValueError("No completed evaluation rows")
    return rows


def correct(row: dict[str, Any]) -> bool:
    # Match harness score_prediction: generic UNKNOWN is always scored zero.
    return row["score_bool"] and not row["is_unknown"]


def empty_response(row: dict[str, Any]) -> bool:
    return not str(row.get("response_raw") or "").strip()


def reader_diagnostics(row: dict[str, Any]) -> dict[str, Any] | None:
    value = row.get("reader_diagnostics")
    if not isinstance(value, dict):
        return None
    # Error details can contain echoed request data. Export only structured
    # failure labels and token counts, even when --include-cases is used.
    failures = value.get("failures", [])
    if not isinstance(failures, list):
        failures = []
    result = {key: value.get(key) for key in ("status", "attempts")}
    result["failures"] = [{key: failure.get(key) for key in
        ("attempt", "kind", "error_type", "http_status", "finish_reason", "usage")}
        for failure in failures if isinstance(failure, dict)]
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    wins = sum(correct(row) for row in rows)
    unknown = sum(row["is_unknown"] for row in rows)
    return {"count": n, "correct": wins, "accuracy": wins / n if n else None,
            "unknown": unknown, "answered_wrong": n - wins - unknown,
            "nonempty_wrong": sum(not correct(row) and not row["is_unknown"] and not empty_response(row) for row in rows),
            "empty_memory": sum(not row["memory_context"] for row in rows),
            "empty_response": sum(empty_response(row) for row in rows)}


def summarize_pairs(ids: list[str], baseline: dict[str, dict[str, Any]],
                    current: dict[str, dict[str, Any]]) -> dict[str, Any]:
    before = [baseline[qid] for qid in ids]
    after = [current[qid] for qid in ids]
    old_correct, new_correct = sum(correct(row) for row in before), sum(correct(row) for row in after)
    return {"count": len(ids), "baseline_correct": old_correct, "current_correct": new_correct,
            "net_correct_change": new_correct - old_correct,
            "baseline_empty_response": sum(empty_response(row) for row in before),
            "current_empty_response": sum(empty_response(row) for row in after)}


def nonnegative_number(value: Any) -> int | float | None:
    if type(value) is int:
        return value if value >= 0 else None
    return value if type(value) is float and math.isfinite(value) and value >= 0 else None


def nonnegative_integer(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def event_statistics(path: Path) -> dict[str, Any]:
    """Inspect locally; export only counters, never commands or tool responses."""
    if not path.is_file():
        return {"status": "missing"}
    try:
        events = object_value(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, UnicodeError):
        return {"status": "unreadable"}
    calls = events.get("tool_calls")
    if not isinstance(calls, list):
        return {"status": "invalid_tool_calls"}
    counts, modes = Counter(), Counter()
    tool_seconds, first_source_save = 0.0, None
    for index, raw in enumerate(calls, 1):
        if not isinstance(raw, dict):
            counts["invalid_tool_call_entries"] += 1
            continue
        call = object_value(raw)
        duration = nonnegative_number(call.get("duration_seconds"))
        if duration is not None:
            tool_seconds += duration
            counts["calls_with_recorded_duration"] += 1
        if call.get("tool") == "save_memory":
            counts["save_calls"] += 1
            if call.get("saved") is True:
                counts["save_ok"] += 1
                source_count = nonnegative_integer(call.get("source_state_count"))
                if source_count is None:
                    counts["save_source_state_count_unrecorded"] += 1
                elif source_count > 0:
                    counts["save_with_source_states"] += 1
                    if first_source_save is None:
                        first_source_save = index
                else:
                    counts["save_without_source_states"] += 1
            elif call.get("saved") is False:
                counts["save_failed"] += 1
            else:
                counts["save_status_unrecorded"] += 1
        if call.get("tool") != "shell":
            continue
        counts["shell_calls"] += 1
        try:
            parts = shlex.split(str(call.get("command") or ""))
        except ValueError:
            parts = []
        if any(Path(part).name == "search_evidence.py" for part in parts):
            counts["focused_helper_command_mentions"] += 1
            if type(call.get("returncode")) is int and call["returncode"] != 0:
                counts["focused_helper_nonzero_exit"] += 1
            options = {part.split("=", 1)[0] for part in parts}
            for flag in ("--label", "--state", "--timeline", "--task", "--all-trajectories"):
                if flag in options:
                    modes[flag[2:]] += 1
    return {"status": "available", "recorded_tool_calls": len(calls), "counts": dict(counts),
            "focused_helper_modes": dict(modes), "recorded_tool_seconds": tool_seconds,
            "first_source_save_call_index": first_source_save}


def attempt_diagnostic(path: Path, summary: dict[str, Any], *, inspect_events: bool) -> dict[str, Any]:
    status = summary.get("status_after")
    status = status if isinstance(status, str) and status in ATTEMPT_STATUSES else "unknown"
    spans = summary.get("trajectory_spans_valid")
    state_count = None
    if isinstance(spans, list) and all(isinstance(span, dict)
            and type(span.get("start_state_index")) is int and type(span.get("end_state_index")) is int
            and 0 <= span["start_state_index"] <= span["end_state_index"] for span in spans):
        state_count = sum(span["end_state_index"] - span["start_state_index"] + 1 for span in spans)
    attached = object_value(summary.get("sdk_input")).get("question_image_attached")
    timed_out = summary.get("timed_out")
    recovery_source = object_value(summary.get("memory_output_recovery")).get("source")
    result = {"attempt_index": int(path.parent.name.split("_")[-1]),
              "status": status,
              "timed_out": True if status == "attempt_timeout" else timed_out if type(timed_out) is bool else None,
              "duration_seconds": nonnegative_number(summary.get("duration_seconds")),
              "tool_call_count": nonnegative_integer(summary.get("tool_call_count")),
              "focused_search_version": nonnegative_integer(summary.get("focused_search_version")),
              "save_tool_enabled": summary.get("memory_output_tool_enabled") if type(summary.get("memory_output_tool_enabled")) is bool else None,
              "question_image_attached": attached if type(attached) is bool else None,
              "selected_source_state_count": state_count,
              "recovered_final_json": recovery_source == "final_response" if isinstance(recovery_source, str) else None}
    if inspect_events:
        result["events"] = event_statistics(path.parent / "events.json")
        if result["events"]["status"] == "available" and result["duration_seconds"] is not None:
            result["elapsed_minus_recorded_tool_seconds"] = max(
                0, result["duration_seconds"] - result["events"]["recorded_tool_seconds"])
    return result


def analyze(run_dir: Path, *, baseline_run: Path | None = None, include_cases: bool = False,
            all_wrong_cases: bool = False, inspect_events: bool = False) -> dict[str, Any]:
    result_path = run_dir / "per_question.jsonl"
    rows = load_rows(result_path)
    groups = defaultdict(list)
    issues = []
    runtime_revisions = Counter()
    trace_coverage = Counter()
    unreadable_traces = 0
    saved_with_timeout = []
    diagnostics_available = 0
    reader_failure_counts = Counter()
    attempt_details = {}
    tool_totals, event_file_statuses, helper_modes = Counter(), Counter(), Counter()
    for qid, row in rows.items():
        category = CATEGORY_MAP.get(row.get("question_type"), "unknown")
        metadata = object_value(row.get("memory_post_query_metadata"))
        route = metadata.get("retrieval_route")
        route = route if isinstance(route, str) and route in ROUTES else "unknown"
        timeout = False
        valid_summary = False
        summaries = []
        for path in (run_dir / "query_traces" / qid).glob("attempt_*/summary.json"):
            if not re.fullmatch(r"attempt_\d+", path.parent.name):
                continue
            summaries.append(path)
        summaries.sort(key=lambda path: int(path.parent.name.split("_")[-1]))
        latest = {}
        details = []
        for path in summaries:
            try:
                latest = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(latest, dict):
                    raise ValueError("summary is not an object")
            except (OSError, ValueError, UnicodeError):
                unreadable_traces += 1
                latest = {}
                summary_status = "unreadable"
            else:
                summary_status = "available"
                valid_summary = True
                timeout |= latest.get("timed_out") is True or latest.get("status_after") == "attempt_timeout"
            detail = attempt_diagnostic(path, latest, inspect_events=inspect_events)
            detail["summary_file_status"] = summary_status
            details.append(detail)
            if inspect_events:
                event_file_statuses[detail["events"]["status"]] += 1
                tool_totals.update(detail["events"].get("counts", {}))
                helper_modes.update(detail["events"].get("focused_helper_modes", {}))
        attempt_details[qid] = details
        revision = latest.get("evidence_first_runtime_revision")
        runtime_revisions[str(revision) if type(revision) is int and revision > 0 else "unrecorded"] += 1
        trace_coverage["available" if valid_summary else "missing_or_unreadable"] += 1
        timeout_group = "had_timeout" if timeout else "no_recorded_timeout" if valid_summary else "trace_unavailable"
        groups[("category", category)].append(row)
        groups[("route", route)].append(row)
        groups[("category_and_route", category + "/" + route)].append(row)
        groups[("timeout_history", timeout_group)].append(row)
        groups[("memory_delivery", "nonempty" if row["memory_context"] else "empty")].append(row)
        if timeout and row["memory_context"]:
            saved_with_timeout.append(qid)
        diagnostics = reader_diagnostics(row)
        if diagnostics is not None:
            diagnostics_available += 1
        failure_kinds = sorted({failure["kind"] for failure in (diagnostics or {}).get("failures", [])
                                if isinstance(failure.get("kind"), str)})
        reader_failure_counts.update(failure_kinds)
        if not correct(row):
            issues.append({"question_id": qid, "category": category, "route": route,
                           "timeout_history": timeout_group, "unknown": row["is_unknown"],
                           "empty_memory": not row["memory_context"], "empty_response": empty_response(row),
                           "reader_failure_kinds": failure_kinds})

    report = {"schema_version": 3, "result_sha256": file_digest(result_path),
              "overall": summarize(list(rows.values())), "breakdowns": {}, "wrong_questions": issues,
              "trace_coverage": dict(trace_coverage), "unreadable_trace_files": unreadable_traces,
              "runtime_revision_by_latest_summary": dict(runtime_revisions),
              "timeout_with_nonempty_memory_ids": sorted(saved_with_timeout),
              "reader_diagnostics": {"available": diagnostics_available, "unrecorded": len(rows) - diagnostics_available,
                  "failure_kind_question_counts": dict(reader_failure_counts),
                  "empty_response_ids": sorted(qid for qid, row in rows.items() if empty_response(row))},
              "attempt_diagnostics": attempt_details,
              "retrieval_tool_inspection": {"enabled": inspect_events, "event_file_statuses": dict(event_file_statuses),
                  "counts": dict(tool_totals), "focused_helper_modes": dict(helper_modes)},
              "notes": ["Route and timeout groups are observational, not causal comparisons.",
                        "Unrecorded runtime revision does not identify a specific code version.",
                        "Nonempty memory does not establish relevant or sufficient evidence.",
                        "answered_wrong follows the harness and includes empty responses; nonempty_wrong excludes them.",
                        "Missing Reader diagnostics cannot establish the cause of an empty response.",
                        "Helper command mentions and zero exit codes do not prove that evidence was relevant or complete.",
                        "Missing trace/event fields are unrecorded, not proof that a feature or tool was unused.",
                        "Attempt diagnostics cover retained summary files only, not a complete invocation history.",
                        "The first source-save index is a 1-based position in recorded tool calls, not elapsed time.",
                        "Elapsed time minus recorded tool time also includes network wait, scheduling, and unrecorded work; it is not model inference time.",
                        "No evaluator rules, prompts, checkpoints, or results are modified."]}
    for (dimension, name), members in sorted(groups.items()):
        report["breakdowns"].setdefault(dimension, {})[name] = summarize(members)
    times = [row.get("memory_query_duration_seconds") for row in rows.values()]
    times = sorted(value for value in times if type(value) in (int, float) and math.isfinite(value) and value >= 0)
    report["retrieval_timing"] = {"observed_count": len(times),
        "mean_seconds": sum(times) / len(times) if times else None,
        "at_least_1800_seconds": sum(value >= 1800 for value in times),
        "at_least_2400_seconds": sum(value >= 2400 for value in times),
        "note": "Elapsed time alone is not an attempt-timeout label; preparation and retries also take time."}

    args_path = run_dir / "run_args.json"
    if args_path.is_file():
        saved = object_value(json.loads(args_path.read_text(encoding="utf-8")))
        fields = {"reader_model": ("model", "reader_model"),
            "reader_max_completion_tokens": ("max_completion_tokens", "reader_max_completion_tokens"),
            "reader_temperature": ("temperature", "reader_temperature"),
            "reader_top_p": ("top_p", "reader_top_p"), "reader_top_k": ("top_k", "reader_top_k"),
            "reader_reasoning_effort": ("reasoning_effort", "reader_reasoning_effort"),
            "reader_enable_thinking": ("reader_enable_thinking",),
            "reader_concurrency": ("reader_max_concurrent_requests",),
            "reader_timeout_seconds": ("timeout_seconds", "reader_timeout_seconds"),
            "evaluator_model": ("evaluator_model",),
            "evaluator_max_completion_tokens": ("evaluator_max_completion_tokens",),
            "evaluator_reasoning_effort": ("evaluator_reasoning_effort",),
            "evaluator_timeout_seconds": ("evaluator_timeout_seconds",)}
        report["saved_run_settings"] = {name: next((saved[key] for key in aliases if key in saved), None)
                                        for name, aliases in fields.items()}
        report["notes"].append("saved_run_settings is the last saved configuration; it cannot prove that every row used it after a resumed run.")

    replay_path = run_dir / "reader_replay_manifest.json"
    if replay_path.is_file():
        manifest = object_value(json.loads(replay_path.read_text(encoding="utf-8")))
        identity = object_value(manifest.get("identity"))
        settings = object_value(identity.get("settings"))
        report["reader_replay"] = {"run_fingerprint": manifest.get("fingerprint"),
            "source_result_sha256": object_value(identity.get("source_files")).get("per_question.jsonl"),
            "selection": identity.get("selection"), "evidence_policy": identity.get("evidence_policy"),
            "reader_model": settings.get("model"), "reader_max_completion_tokens": settings.get("max_completion_tokens"),
            "reader_concurrency": settings.get("reader_max_concurrent_requests"), "evaluator_model": settings.get("evaluator_model")}
        report["notes"].append("This is a Reader-only replay. Nonselected rows and retrieval metadata come from the source run; source query traces are not copied into the replay directory.")

    provenance_path = run_dir / "runtime_inputs" / "run_provenance.json"
    if not provenance_path.is_file():
        provenance_path = run_dir / "run_provenance.json"
    if provenance_path.exists():
        report["provenance_file"] = str(provenance_path.relative_to(run_dir))
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        # Whitelist fields: never copy argv, environment, endpoints, or error text.
        invocations = object_value(provenance).get("invocations", [])
        if not isinstance(invocations, list):
            raise ValueError("Invalid provenance invocations")
        report["invocations"] = [{key: item.get(key) for key in
            ("timestamp", "reader_deployment", "reader_canonical_model", "navigation_mode", "method",
             "focused_search", "memory_output_tool", "query_image_input")}
            for item in invocations if isinstance(item, dict)]
        for output, original in zip(report["invocations"], (item for item in invocations if isinstance(item, dict))):
            output["source_snapshot_sha256"] = object_value(original.get("source")).get("source_snapshot_sha256")
            policy = object_value(original.get("runtime_policy"))
            output["runtime_policy"] = {key: policy.get(key) for key in
                ("retrieval_timeout_seconds", "retrieval_max_attempts", "retrieval_api_max_retries",
                 "reader_timeout_seconds", "reader_concurrency", "prompt_workers")}

    baseline: dict[str, dict[str, Any]] = {}
    matched_ids: list[str] = []
    if baseline_run is not None:
        baseline = load_rows(baseline_run / "per_question.jsonl")
        paired = Counter()
        regressed, improved, mismatched = [], [], []
        response_cohorts: dict[str, list[str]] = {name: [] for name in
            ("nonempty_to_nonempty", "nonempty_to_empty", "empty_to_nonempty", "empty_to_empty")}
        category_pairs = defaultdict(list)
        identity_fields = ("question_text", "question_type", "eval_function", "answer_gold", "haystack_ids")
        for qid in sorted(rows.keys() & baseline.keys()):
            before, after = baseline[qid], rows[qid]
            if any(key not in before or key not in after or before[key] != after[key] for key in identity_fields):
                mismatched.append(qid)
                continue
            matched_ids.append(qid)
            response_transition = ("empty" if empty_response(before) else "nonempty") + "_to_" + (
                "empty" if empty_response(after) else "nonempty")
            response_cohorts[response_transition].append(qid)
            category_pairs[CATEGORY_MAP.get(after.get("question_type"), "unknown")].append(qid)
            outcome = ("correct" if correct(before) else "wrong") + "_to_" + ("correct" if correct(after) else "wrong")
            paired[outcome] += 1
            if outcome == "correct_to_wrong":
                regressed.append(qid)
            if outcome == "wrong_to_correct":
                improved.append(qid)
        report["baseline_comparison"] = {"paired_counts": dict(paired), "regressed_ids": regressed,
            "improved_ids": improved, "identity_mismatch_ids": mismatched,
            "overall": summarize_pairs(matched_ids, baseline, rows),
            "regressed_to_empty_response_ids": [qid for qid in regressed if empty_response(rows[qid])],
            "regressed_to_unknown_ids": [qid for qid in regressed if not empty_response(rows[qid]) and rows[qid]["is_unknown"]],
            "regressed_to_nonempty_wrong_ids": [qid for qid in regressed if not empty_response(rows[qid]) and not rows[qid]["is_unknown"]],
            "response_cohorts": {name: summarize_pairs(ids, baseline, rows) for name, ids in response_cohorts.items()},
            "by_category": {name: summarize_pairs(ids, baseline, rows) for name, ids in sorted(category_pairs.items())},
            "only_current_ids": sorted(rows.keys() - baseline.keys()),
            "only_baseline_ids": sorted(baseline.keys() - rows.keys()),
            "note": "Descriptive pairing only; Reader, sampling, source version, and images still require configuration review. "
                    "Empty-response counts are not net lost answers: some empty responses may already have been wrong in the baseline. "
                    "Nonempty-to-nonempty compares the same questions, but does not isolate a prompt change from sampling or runtime changes."}

    if include_cases or all_wrong_cases:
        cases = []
        matched_set = set(matched_ids)
        for (dimension, category), members in sorted(groups.items()):
            if dimension != "category":
                continue
            ordered = sorted(members, key=lambda row: hashlib.sha256(row["question_id"].encode()).hexdigest())
            wrong = [row for row in ordered if not correct(row)]
            selected = (wrong if all_wrong_cases else wrong[:2]) + [row for row in ordered if correct(row)][:1]
            for row in selected:
                case = {key: row.get(key) for key in ("question_id", "question_type", "question_text",
                    "question_image", "answer_gold", "response_raw", "response_parsed_boxed", "score_bool", "is_unknown",
                    "memory_context", "memory_context_token_count", "memory_context_was_truncated",
                    "memory_post_query_metadata", "usage")}
                case["reader_diagnostics"] = reader_diagnostics(row)
                case["attempt_diagnostics"] = attempt_details[row["question_id"]]
                if row["question_id"] in matched_set:
                    before = baseline[row["question_id"]]
                    case["baseline"] = {key: before.get(key) for key in
                        ("response_raw", "response_parsed_boxed", "score_bool", "is_unknown", "memory_context",
                         "memory_context_token_count", "memory_context_was_truncated", "usage")}
                    case["baseline"]["reader_diagnostics"] = reader_diagnostics(before)
                cases.append(case)
        report["review_cases"] = cases
        report["review_case_policy"] = "all_wrong_plus_one_correct_per_category" if all_wrong_cases else "two_wrong_plus_one_correct_per_category"
        report["notes"].append("Review cases include full saved memory, benchmark answers, and image paths (not image bytes); diagnosis only.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=result_directory,
                        help="Experiment directory containing per_question.jsonl, or the result file itself")
    parser.add_argument("--baseline-run", type=result_directory)
    parser.add_argument("--include-cases", action="store_true")
    parser.add_argument("--all-wrong-cases", action="store_true",
                        help="Export every wrong case plus one correct case per category, with full saved evidence")
    parser.add_argument("--inspect-events", action="store_true",
                        help="Count helper calls and saves from local event files; never export commands or tool output")
    parser.add_argument("--output", type=Path, required=True, help="New analysis JSON; existing files are never overwritten")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new analysis filename")
    report = analyze(args.run_dir, baseline_run=args.baseline_run, include_cases=args.include_cases,
                     all_wrong_cases=args.all_wrong_cases, inspect_events=args.inspect_events)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    summary = {"overall": report["overall"], "by_route": report["breakdowns"].get("route", {}),
               "runtime_revisions": report["runtime_revision_by_latest_summary"]}
    if "baseline_comparison" in report:
        comparison = report["baseline_comparison"]
        summary["paired_diagnosis"] = {"overall": comparison["overall"],
            "regressed_to_empty_response": len(comparison["regressed_to_empty_response_ids"]),
            "regressed_to_unknown": len(comparison["regressed_to_unknown_ids"]),
            "regressed_to_nonempty_wrong": len(comparison["regressed_to_nonempty_wrong_ids"]),
            "improved": len(comparison["improved_ids"]),
            "both_nonempty": comparison["response_cohorts"]["nonempty_to_nonempty"]}
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
