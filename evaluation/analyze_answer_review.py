"""Audit a completed answer-review run without importing a model client.

Reports saved validation errors, HTTP failures, and outcomes within the selected
sample. --include-cases exports every selected case, including correct controls.
This command does not validate again, score rejected proposals, or alter a run.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any


DECISIONS = {"KEEP", "REVISE", "NEED_EVIDENCE"}
PROTOCOL_FIELDS = {"decision", "reason", "answer", "answer_kind", "scope", "checks", "completeness", "lookups"}
CONTENT_TYPES = {"application/json", "application/problem+json", "text/plain", "text/html", "text/event-stream", "other"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_rows(path: Path, *, allow_empty: bool = False) -> dict[str, dict[str, Any]]:
    require(path.is_file(), f"Missing {path}; use the completed review directory")
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            qid = value.get("question_id") if isinstance(value, dict) else None
            require(isinstance(qid, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]+", qid)) and qid not in rows,
                    f"Invalid or duplicate question_id in {path.name}:{number}")
            rows[qid] = value
    require(bool(rows) or allow_empty, f"Empty {path.name}")
    return rows


def correct(row: dict[str, Any]) -> bool:
    require(type(row.get("score_bool")) is bool and type(row.get("is_unknown")) is bool,
            "Source and final results must have completed grades")
    return row["score_bool"] and not row["is_unknown"]


def pairs(ids: list[str], before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    original, final = [correct(before[qid]) for qid in ids], [correct(after[qid]) for qid in ids]
    return {"count": len(ids), "correct_before": sum(original), "correct_after": sum(final),
        "incorrect_before": len(ids) - sum(original), "incorrect_after": len(ids) - sum(final),
        "accuracy_before": sum(original) / len(ids) if ids else None,
        "accuracy_after": sum(final) / len(ids) if ids else None,
        "improved": sum(not old and new for old, new in zip(original, final)),
        "regressed": sum(old and not new for old, new in zip(original, final)),
        "net_correct_change": sum(final) - sum(original)}


def syntax_diagnostic(raw: Any) -> dict[str, Any]:
    """Inspect envelope shape only; never turn this into an accepted proposal."""
    text = raw.strip() if isinstance(raw, str) else ""
    fence = re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n```", text, re.I)
    duplicates = []
    def unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                duplicates.append(key)
            result[key] = value
        return result
    result: dict[str, Any] = {"chars": len(text), "envelope": "json_fence" if fence else "plain",
                             "json_parseable": False, "decision_hint": None}
    try:
        value = json.loads(fence.group(1) if fence else text, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        result["envelope"] = ("empty" if not text else "think_prefix" if text.startswith("<think>")
                              else "mixed_text_with_json_fence" if "```" in text else "non_json_or_incomplete")
        if isinstance(exc, json.JSONDecodeError):
            result.update(json_error_line=exc.lineno, json_error_column=exc.colno)
        return result
    result["json_parseable"] = True
    result["duplicate_fields"] = sorted(set(duplicates))
    if isinstance(value, dict):
        result["top_level_fields"] = sorted(value)
        result["extra_top_level_fields"] = sorted(set(value) - PROTOCOL_FIELDS)
        decision = value.get("decision")
        result["decision_hint"] = decision if isinstance(decision, str) and decision in DECISIONS else None
    return result


def safe_attempt(attempt: dict[str, Any]) -> dict[str, Any]:
    http = attempt.get("http") or {}
    content_type, request_id = http.get("content_type"), http.get("request_id_sha256")
    return {"round": attempt.get("round"), "attempt": attempt.get("attempt"), "status": attempt.get("status"),
        "error_type": attempt.get("error_type"), "finish_reason": attempt.get("finish_reason"),
        "duration_seconds": attempt.get("duration_seconds"), "usage": attempt.get("usage"),
        "http": {"status": http.get("status"), "content_type": content_type if content_type in CONTENT_TYPES else None,
                 "response_bytes": http.get("response_bytes"), "body_shape": http.get("body_shape"),
                 "request_id_sha256": request_id if isinstance(request_id, str) and re.fullmatch(r"[0-9a-f]{64}", request_id) else None}}


def analyze(review_dir: Path, *, source_run: Path | None = None, include_cases: bool = False) -> dict[str, Any]:
    review_dir = review_dir.expanduser().resolve()
    manifest_path = review_dir / "answer_review_manifest.json"
    require(manifest_path.is_file(), f"Missing {manifest_path}; pass the review output directory, not the baseline directory")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_run = (source_run or Path(manifest["source_run_dir"])).expanduser().resolve()
    baseline_path = source_run / "per_question.jsonl"
    reviews = read_rows(review_dir / "review_outputs.jsonl", allow_empty=True)
    before, after = read_rows(baseline_path), read_rows(review_dir / "per_question.jsonl")
    require(set(before) == set(after), "Baseline and final results cover different questions")
    require(set(reviews) == set(manifest["identity"]["selected_inputs"]), "Review export does not match the manifest selection")
    require(set(reviews) <= set(before), "Review contains a question missing from the baseline")
    require(digest(baseline_path) == manifest["identity"]["source_files"]["per_question.jsonl"],
            "Baseline per_question.jsonl changed or --source-run points to a different run")
    status_ids: dict[str, list[str]] = defaultdict(list)
    category_ids: dict[str, list[str]] = defaultdict(list)
    error_ids: dict[str, set[str]] = defaultdict(set)
    blocked_error_ids: dict[str, set[str]] = defaultdict(set)
    round_errors, envelopes, invalid_decisions, request_statuses, http_failures = (Counter() for _ in range(5))
    rejected_proposals, keep_wrong_ids, cases = [], [], []
    empty_http_questions: set[str] = set()
    attempts_without_usage = request_count = empty_http_count = recovered_empty_questions = 0
    for qid, row in reviews.items():
        require(row.get("original_response_raw") == before[qid].get("response_raw"), f"Baseline answer mismatch: {qid}")
        result = row["review"]
        status = result["status"]
        status_ids[status].append(qid)
        category_ids[before[qid]["category"]].append(qid)
        if status == "kept" and not correct(before[qid]):
            keep_wrong_ids.append(qid)
        rounds = result.get("rounds", [])
        round_views = []
        proposed_revisions = []
        for round_ in rounds:
            validation = round_.get("validation") or {}
            errors = validation.get("errors", [])
            round_errors.update(errors)
            for error in set(errors):
                error_ids[error].add(qid)
            syntax = syntax_diagnostic(round_.get("response_raw"))
            proposal = round_.get("proposal")
            decision = proposal.get("decision") if isinstance(proposal, dict) else syntax["decision_hint"]
            if status == "invalid_review":
                envelopes[syntax["envelope"]] += 1
                invalid_decisions[decision if isinstance(decision, str) and decision in DECISIONS else "unparsed_or_invalid"] += 1
            if isinstance(proposal, dict) and proposal.get("decision") == "REVISE":
                proposed_revisions.append({"round": round_.get("round"), "answer": proposal.get("answer"),
                    "validation_valid": validation.get("valid"), "validation_errors": errors,
                    "applied": status == "revised" and validation.get("valid") is True,
                    "rejected_candidate_score": None})
                if validation.get("valid") is False:
                    for error in set(errors):
                        blocked_error_ids[error].add(qid)
            round_views.append({**round_, "syntax_diagnostic": syntax})
        if proposed_revisions and status == "invalid_review":
            rejected_proposals.append({"question_id": qid, "original_correct": correct(before[qid]),
                                       "proposals": proposed_revisions})
        attempts = row.get("attempts", [])
        saw_empty = False
        for attempt in attempts:
            require(attempt.get("run_fingerprint") == manifest["fingerprint"] and attempt.get("question_id") == qid,
                    f"Attempt identity mismatch: {qid}")
            require(attempt.get("input_sha256") == manifest["identity"]["selected_inputs"][qid], f"Attempt input mismatch: {qid}")
            request_count += 1
            attempts_without_usage += attempt.get("usage") is None
            request_statuses[attempt["status"]] += 1
            http = attempt.get("http") or {}
            if attempt["status"] != "ok":
                http_failures[f"{http.get('status')} / {http.get('body_shape')}"] += 1
            if http.get("status") == 200 and http.get("response_bytes") == 0:
                saw_empty = True
                empty_http_count += 1
                empty_http_questions.add(qid)
        recovered_empty_questions += saw_empty and status not in {"review_failed", "no_saved_sources"}
        if include_cases:
            case = {key: before[qid].get(key) for key in ("question_id", "question_text", "question_image", "category",
                "question_type", "eval_function", "answer_gold", "memory_context", "memory_context_was_truncated")}
            case.update(original_response_raw=before[qid].get("response_raw"), original_correct=correct(before[qid]),
                final_response_raw=after[qid].get("response_raw"), final_correct=correct(after[qid]), status=status,
                review={**{key: value for key, value in result.items() if key != "rounds"}, "rounds": round_views},
                proposed_revisions=proposed_revisions, attempts=[safe_attempt(attempt) for attempt in attempts])
            cases.append(case)
    selected = list(reviews)
    report = {"schema_version": 1, "run_fingerprint": manifest["fingerprint"],
        "source_files": {"baseline_per_question_sha256": digest(baseline_path),
                         "review_outputs_sha256": digest(review_dir / "review_outputs.jsonl"),
                         "final_per_question_sha256": digest(review_dir / "per_question.jsonl")},
        "overall": pairs(list(before), before, after), "selected_sample": pairs(selected, before, after),
        "unselected": pairs([qid for qid in before if qid not in reviews], before, after),
        "by_status": {status: pairs(ids, before, after) for status, ids in sorted(status_ids.items())},
        "selected_by_category": {category: pairs(ids, before, after) for category, ids in sorted(category_ids.items())},
        "validation": {"error_question_counts": {key: len(ids) for key, ids in sorted(error_ids.items())},
            "error_round_counts": dict(round_errors), "error_question_ids": {key: sorted(ids) for key, ids in sorted(error_ids.items())},
            "rejected_revision_error_question_counts": {key: len(ids) for key, ids in sorted(blocked_error_ids.items())},
            "invalid_review_decision_hints": dict(invalid_decisions), "invalid_review_envelopes": dict(envelopes)},
        "rejected_proposals": rejected_proposals, "kept_original_wrong_ids": keep_wrong_ids,
        "transport": {"requests_started": request_count, "request_statuses": dict(request_statuses),
            "attempts_without_usage": attempts_without_usage, "failure_http_status_and_shape": dict(http_failures),
            "http_200_empty_body_attempts": empty_http_count, "http_200_empty_body_question_ids": sorted(empty_http_questions),
            "questions_with_response_after_empty_http": recovered_empty_questions},
        "notes": ["No model calls, revalidation, or changes to original results/checkpoints.",
            "The selected sample and the full source denominator are reported separately.",
            "Rejected proposals are unscored; rejection alone does not establish a missed improvement.",
            "Syntax hints are diagnostic only and do not bypass saved validation results.",
            "HTTP 200 with zero response bytes establishes an empty received body, not its upstream cause.",
            "Evaluation labels and categories are used only for this offline analysis."]}
    if include_cases:
        report["cases"] = cases
        report["case_policy"] = "All selected questions, including correct controls; image paths only, no embedded image bytes."
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_dir", help="Completed *_review_dev40_* directory")
    parser.add_argument("--source-run", type=Path, help="Override the original run location after moving files")
    parser.add_argument("--include-cases", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.review_dir.strip() or "\n" in args.review_dir:
        parser.error("Review directory is empty or contains a newline")
    if args.include_cases and args.output is None:
        parser.error("--include-cases requires --output to avoid printing full cases to the terminal")
    try:
        report = analyze(Path(args.review_dir), source_run=args.source_run, include_cases=args.include_cases)
        if args.output:
            output = args.output.expanduser().resolve()
            require(output.name not in {"per_question.jsonl", "review_outputs.jsonl", "aggregated_metrics.json",
                "answer_review_manifest.json", "prompt_rows.jsonl", "run_args.json"}
                and not {"review_checkpoints", "score_checkpoints"}.intersection(output.parts),
                "Audit output must not overwrite run artifacts")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: report[key] for key in ("overall", "selected_sample", "by_status", "validation", "transport")}, indent=2))
        if args.output:
            print(f"Audit saved: {args.output}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
