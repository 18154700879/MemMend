"""Export the completed B1-Lite experiment for offline diagnosis, without API calls.

Copy into the project root and run without arguments. Only this new diagnostic
JSON is written; experiment files, checkpoints and grades are never changed.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
RUN_NAME = "upstream_gateway_web_prefilter_top10_20260901_130444_review_web_b1_lite_20260917"
METHOD = "saved_web_evidence_review_b1_lite_v1"
QUESTION_FIELDS = ("question_text", "question_image", "question_type", "category",
                   "is_abstention_problem", "answer_gold", "eval_function")
ANSWER_FIELDS = ("response_raw", "response_parsed_boxed", "score_bool", "score", "is_unknown")
REVIEW_FIELDS = ("status", "terminal", "decision", "revision_answer", "independent_answer",
                 "revision_kind", "rounds", "assessment_validation", "baseline_fallback",
                 "failure_status", "skip_detail", "packet_diagnostics", "requests_started",
                 "request_statuses", "request_seconds", "additional_usage", "attempts_without_usage")
ATTEMPT_FIELDS = ("status", "round", "attempt", "duration_seconds", "timestamp_utc", "usage",
                  "finish_reason", "error_type", "response_raw", "http", "transport",
                  "messages_sha256", "expected_request_json_sha256", "wire_request_verified")
EVIDENCE_FIELDS = ("memory_context", "haystack_ids", "memory_context_was_truncated",
                   "memory_context_token_count", "memory_context_original_token_count")
PRIVATE_FIELDS = {"authorization", "headers", "password", "credentials", "secret", "access_token",
                  "refresh_token", "run_args", "messages", "prompt_messages", "request_parameters",
                  "reasoning", "reasoning_content"}
DATA_URL = re.compile(r"data:[a-z0-9.+-]+/[a-z0-9.+-]+(?:;[^,\s\"'<>]+)*,[^\s\"'<>]*", re.I)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def payload_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def pick(value, fields):
    return {key: value[key] for key in fields if key in value}


def clean(value):
    if isinstance(value, str):
        return DATA_URL.sub(lambda m: "[omitted data URL sha256=" +
                            hashlib.sha256(m.group().encode()).hexdigest() + "]", value)
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()
                if key.lower().replace("-", "_") not in PRIVATE_FIELDS and "api_key" not in key.lower()}
    return value


def rows(path):
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            require(isinstance(row, dict), "Non-object JSONL row")
            qid = row.get("question_id")
            require(isinstance(qid, str) and qid and qid not in seen, "Missing or duplicate question ID")
            seen.add(qid)
            yield qid, row


def correct(row):
    require(type(row.get("score_bool")) is bool and type(row.get("is_unknown")) is bool,
            "Completed boolean grades are required")
    return row["score_bool"] and not row["is_unknown"]


def export_cases(review_dir, output_path=None):
    review_dir = Path(review_dir).expanduser().resolve()
    manifest_path = review_dir / "answer_review_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    identity, fingerprint = manifest["identity"], manifest["fingerprint"]
    require(identity.get("method") == METHOD, "This exporter requires B1-Lite results")
    require(payload_sha256(identity) == fingerprint, "Manifest identity fingerprint mismatch")
    source_dir = Path(manifest["source_run_dir"]).expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(output_path or ROOT / ("web_b1_lite_diagnostic_cases_" + stamp + ".json")).expanduser().resolve()
    require(not output.is_relative_to(review_dir) and not output.is_relative_to(source_dir),
            "Diagnostic output must be outside the source/review directories")
    require(not output.exists(), "Diagnostic output already exists")
    paths = {"manifest": manifest_path, "metrics": review_dir / "aggregated_metrics.json",
             "reviews": review_dir / "review_outputs.jsonl", "final": review_dir / "per_question.jsonl"}
    paths.update({name: source_dir / name for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")})
    hashes = {key: sha256(path) for key, path in paths.items()}
    for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json"):
        require(identity["source_files"].get(name) == hashes[name], "Source file hash mismatch: " + name)
    metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    stats = metrics["answer_review"]
    require(stats.get("method") == METHOD and stats.get("run_fingerprint") == fingerprint,
            "Metrics fingerprint/method mismatch")
    if manifest.get("invocations"):
        require(manifest["invocations"][-1].get("completed_at_utc") is not None,
                "Latest invocation is unfinished; export after completion")
    before = {qid: pick(row, QUESTION_FIELDS + ANSWER_FIELDS) for qid, row in rows(paths["per_question.jsonl"])}
    after = {}
    for qid, row in rows(paths["final"]):
        require(qid in before, "Final question is absent from source")
        metadata = row.get("answer_review", {})
        require(metadata.get("run_fingerprint") == fingerprint, "Final result fingerprint mismatch")
        require(metadata.get("original_response_sha256") == payload_sha256(before[qid].get("response_raw")),
                "Original answer fingerprint mismatch")
        require(pick(row, QUESTION_FIELDS) == pick(before[qid], QUESTION_FIELDS), "Question metadata changed")
        after[qid] = pick(row, ANSWER_FIELDS)
    require(set(before) == set(after), "Source/final coverage mismatch")
    require(set(identity["selected_inputs"]) == set(before), "Selected input coverage mismatch")
    reviews, attempts = {}, {}
    for qid, row in rows(paths["reviews"]):
        require(qid in before, "Review question is absent from source")
        review = row["review"]
        if "run_fingerprint" in review:
            require(review["run_fingerprint"] == fingerprint, "Review fingerprint mismatch")
        reviews[qid] = pick(review, REVIEW_FIELDS)
        attempts[qid] = []
        for event in row.get("attempts", []):
            require(event.get("question_id") == qid and event.get("run_fingerprint") == fingerprint
                    and event.get("input_sha256") == identity["selected_inputs"][qid],
                    "Attempt identity fingerprint mismatch")
            attempts[qid].append(pick(event, ATTEMPT_FIELDS))
    require(set(reviews) == set(before), "Review output coverage mismatch")
    # Large original image messages are read one row at a time and not exported.
    evidence = {qid: pick(row, EVIDENCE_FIELDS) for qid, row in rows(paths["prompt_rows.jsonl"])}
    require(set(evidence) == set(before), "Saved prompt coverage mismatch")
    groups = {key: [] for key in ("regressed", "improved", "revised", "invalid_review", "review_failed", "unchanged_wrong")}
    validation_errors = Counter()
    cases = []
    for qid in sorted(before):
        was_correct, now_correct = correct(before[qid]), correct(after[qid])
        review = reviews[qid]
        status = review["status"]
        if was_correct and not now_correct:
            groups["regressed"].append(qid)
        if now_correct and not was_correct:
            groups["improved"].append(qid)
        if status == "revised_cited":
            groups["revised"].append(qid)
        if status in ("invalid_review", "review_failed"):
            groups[status].append(qid)
        if status == "unchanged_cited" and not now_correct:
            groups["unchanged_wrong"].append(qid)
        validation_errors.update(set((review.get("assessment_validation") or {}).get("errors", [])))
        cases.append({"question_id": qid, "question": pick(before[qid], QUESTION_FIELDS),
                      "before": pick(before[qid], ANSWER_FIELDS), "after": after[qid],
                      "review": review, "attempts": attempts[qid], "saved_evidence": evidence[qid]})
    paired = stats["selected_sample"]
    require(paired["count"] == len(before) and paired["correct_before"] == sum(correct(r) for r in before.values())
            and paired["correct_after"] == sum(correct(r) for r in after.values()), "Aggregate scores differ from rows")
    require(set(stats["regressed_ids"]) == set(groups["regressed"])
            and set(stats["improved_ids"]) == set(groups["improved"]), "Outcome groups differ from aggregate metrics")
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "method": METHOD, "review_dir": str(review_dir), "source_run_dir": str(source_dir),
              "run_fingerprint": fingerprint, "input_files_sha256": hashes,
              "summary": {**paired, "statuses": dict(Counter(r["status"] for r in reviews.values())),
                          "validation_error_question_counts": dict(validation_errors)},
              "groups": groups, "cases": cases,
              "notes": ["Diagnostic grouping uses saved grades; no Reader, Judge or retrieval calls.",
                        "Original answers include their full explanation for grading-context comparison.",
                        "Citations establish provenance only. Rejected proposals have not been graded.",
                        "Images remain paths/hashes; embedded data URLs and request/configuration fields are omitted.",
                        "No experiment files, answers, grades or checkpoints were changed."]}
    require(all(sha256(path) == hashes[key] for key, path in paths.items()), "Files changed during export")
    rendered = json.dumps(clean(report), ensure_ascii=False, indent=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(rendered + "\n")
    print(json.dumps({"output": str(output), "summary": report["summary"],
                      "group_counts": {key: len(value) for key, value in groups.items()}},
                     ensure_ascii=False, indent=2))
    return output


if __name__ == "__main__":
    export_cases(ROOT / "runs" / RUN_NAME)
