#!/usr/bin/env python3
"""Export saved A2 cases and correct controls; no model or scoring calls.

Defaults to abstention cases. --scope all also includes ordinary questions and
marks wrong KEEP decisions and rejected REVISE rounds for offline diagnosis.

The output must be a new JSON file outside every input review/source directory.
Images remain paths; embedded data URLs and credential/configuration fields are
omitted. Raw saved evidence and reviewer text are retained for offline diagnosis.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re


QUESTION = ("question_text", "answer_gold", "category", "question_type", "eval_function",
            "is_abstention_problem", "question_image")
ANSWER = ("response_raw", "response_parsed_boxed", "score", "score_bool", "is_unknown")
PROMPT = ("haystack_ids", "memory_context", "question_image", "memory_context_was_truncated",
          "memory_context_original_token_count", "memory_context_token_count")
REVIEW = ("status", "terminal", "decision", "revision_answer", "revision_kind", "assessment",
          "rounds", "lookup", "followup_kind", "validation_feedback", "failure_status",
          "route_reasons", "requests_started", "request_statuses", "request_seconds",
          "attempts_without_usage", "http_200_empty_body_attempts", "additional_usage")
DATA_URL = re.compile(r"(?<![A-Za-z0-9_])data:[a-z0-9.+-]+/[a-z0-9.+-]+"
                      r"(?:;[^,\s\"'<>]+)*,[^\s\"'<>]*", re.I)
PRIVATE_KEYS = {"authorization", "password", "credentials", "secret", "access_token",
                "refresh_token", "headers", "run_args", "messages", "prompt_messages"}
KEPT_STATUSES = {"kept", "kept_supported"}
REVISED_STATUSES = {"revised", "revised_supported"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pick(row, keys):
    return {key: row[key] for key in keys if key in row}


def clean(value, omissions):
    """Retain evidence text, but never export embedded image bytes or config keys."""
    if isinstance(value, str):
        def omit(match):
            raw = match.group()
            metadata = {"kind": "data_url", "encoded_chars": len(raw),
                        "sha256": hashlib.sha256(raw.encode()).hexdigest()}
            omissions.append(metadata)
            return "[omitted data URL: sha256=" + metadata["sha256"] + "]"
        return DATA_URL.sub(omit, value)
    if isinstance(value, list):
        return [clean(item, omissions) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = key.lower().replace("-", "_")
            if normalized in PRIVATE_KEYS or "api_key" in normalized:
                omissions.append({"kind": "private_or_prompt_field", "field": key})
            else:
                result[key] = clean(item, omissions)
        return result
    return value


def rows(path):
    # A saved prompt may contain large image messages: keep only one row in memory.
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            require(isinstance(row, dict), f"Not an object: {path.name}:{number}")
            qid = row.get("question_id")
            require(isinstance(qid, str) and qid and qid not in seen,
                    f"Missing/duplicate question_id: {path.name}:{number}")
            seen.add(qid)
            yield qid, row


def correct(row):
    require(type(row.get("score_bool")) is bool and type(row.get("is_unknown")) is bool,
            "Source/final scores must be completed booleans")
    return row["score_bool"] and not row["is_unknown"]


def abstention(row):
    return (row.get("is_abstention_problem") is True
            or any(str(row.get(key, "")).endswith("-abs") for key in ("category", "question_type"))
            or "llm_abstention_checker" in str(row.get("eval_function", "")))


def check_fingerprint(row, fingerprint, qid):
    if "run_fingerprint" in row:
        require(row["run_fingerprint"] == fingerprint, f"Result fingerprint mismatch: {qid}")


def summary(ids, before, after, reviews):
    statuses = Counter(reviews.get(qid, {}).get("status", "not_selected") for qid in ids)
    wrong_kept = [qid for qid in ids if reviews.get(qid, {}).get("status") in KEPT_STATUSES
                  and not correct(after[qid])]
    return {"count": len(ids), "correct_before": sum(correct(before[qid]) for qid in ids),
            "correct_after": sum(correct(after[qid]) for qid in ids), "statuses": dict(statuses),
            "wrong_kept_supported_count": len(wrong_kept), "wrong_kept_supported_ids": wrong_kept}


def case_diagnostics(review, final_row):
    """Describe saved outcomes; never grade a rejected answer or revalidate it."""
    status = review.get("status")
    proposals = []
    for round_ in review.get("rounds", []):
        proposal = round_.get("proposal")
        if not isinstance(proposal, dict) or proposal.get("decision") != "REVISE":
            continue
        validation = round_.get("validation") or {}
        proposals.append({"round": round_.get("round"), "answer": proposal.get("answer"),
                          "validation_valid": validation.get("valid"),
                          "validation_errors": validation.get("errors", []),
                          "rejected_by_validation": validation.get("valid") is False,
                          "candidate_score": None})
    rejected = [p for p in proposals if p["rejected_by_validation"]]
    applied = status in REVISED_STATUSES
    return {"wrong_kept_supported": status in KEPT_STATUSES and not correct(final_row),
            "correct_kept_supported_control": status in KEPT_STATUSES and correct(final_row),
            "revision_proposed": bool(proposals), "revision_proposals": proposals,
            "has_rejected_revision_round": bool(rejected),
            "rejected_revision_round_count": len(rejected),
            "final_revision_applied": applied,
            "rejected_revision_final_unapplied": bool(rejected) and not applied,
            "rejected_revision_later_applied": bool(rejected) and applied}


def diagnostic_groups(cases):
    names = ("wrong_kept_supported", "correct_kept_supported_control", "revision_proposed",
             "has_rejected_revision_round", "rejected_revision_final_unapplied",
             "rejected_revision_later_applied")
    groups = {}
    for name in names:
        ids = sorted(c["question_id"] for c in cases if c["diagnostics"][name])
        groups[name] = {"count": len(ids), "question_ids": ids}
    groups["has_rejected_revision_round"]["round_count"] = sum(
        c["diagnostics"]["rejected_revision_round_count"] for c in cases)
    return groups


def discover_runs(root):
    """List actual manifests, including symlinked run folders; never choose a run."""
    root = root.expanduser().resolve()
    require(root.is_dir(), f"Run search directory does not exist: {root}")
    found, visited = [], set()

    def walk_error(error):
        raise error

    for current, directories, filenames in os.walk(root, followlinks=True, onerror=walk_error):
        directory = Path(current)
        stat = directory.stat()
        key = (stat.st_dev, stat.st_ino)
        if key in visited:
            directories[:] = []
            continue
        visited.add(key)
        directories.sort()
        if "answer_review_manifest.json" not in filenames:
            continue
        directories[:] = []  # No need to inspect this run's per-question checkpoints.
        entry = {"review_dir": str(directory.resolve())}
        try:
            manifest = json.loads((directory / "answer_review_manifest.json").read_text(encoding="utf-8"))
            metrics_path = directory / "aggregated_metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
            review = metrics.get("answer_review", {})
            identity = manifest.get("identity", {})
            entry.update(
                method=review.get("method") or identity.get("condition_review_method"),
                fingerprint=manifest.get("fingerprint"),
                source_run_dir=manifest.get("source_run_dir"),
                selection=review.get("selection", identity.get("selection")),
                selected_questions=review.get("selected_questions"),
                overall=metrics.get("overall"),
                completed_at_utc=metrics.get("completed_at_utc"),
                missing_export_files=[name for name in ("per_question.jsonl", "review_outputs.jsonl")
                                      if not (directory / name).is_file()],
            )
        except (OSError, ValueError, TypeError, AttributeError) as error:
            entry["read_error"] = str(error)
        found.append(entry)
    return {"search_root": str(root), "count": len(found), "runs": found,
            "note": "Listed saved manifests only; no run was selected or exported. "
                    "Use the actual review_dir for the desired method and source run."}


def export_run(review_dir, manifest, source_dir, requested, scope="abstention"):
    require(scope in {"abstention", "all"}, "Unknown case scope")
    fingerprint = manifest["fingerprint"]
    identity = manifest.get("identity", {})
    paths = {"source_per_question": source_dir / "per_question.jsonl",
             "source_prompt_rows": source_dir / "prompt_rows.jsonl",
             "final_per_question": review_dir / "per_question.jsonl",
             "review_outputs": review_dir / "review_outputs.jsonl",
             "manifest": review_dir / "answer_review_manifest.json"}
    hashes = {name: sha256(path) for name, path in paths.items()}
    verified = []
    for name in ("per_question.jsonl", "prompt_rows.jsonl"):
        expected = identity.get("source_files", {}).get(name)
        if expected is not None:
            require(hashes["source_" + name.removesuffix(".jsonl")] == expected,
                    f"Source SHA256 mismatch: {source_dir / name}")
            verified.append(name)
    before = {qid: pick(row, QUESTION + ANSWER) for qid, row in rows(paths["source_per_question"])}
    after, reviews = {}, {}
    for qid, row in rows(paths["final_per_question"]):
        check_fingerprint(row, fingerprint, qid)
        check_fingerprint(row.get("answer_review", {}), fingerprint, qid)
        after[qid] = pick(row, QUESTION + ANSWER)
    require(before and set(before) == set(after), "Baseline/final question coverage differs or is empty")
    for qid in before:
        correct(before[qid])
        correct(after[qid])
        require(pick(before[qid], QUESTION) == pick(after[qid], QUESTION),
                f"Baseline/final question metadata differs: {qid}")
    for qid, row in rows(paths["review_outputs"]):
        require(qid in before, f"Review question missing from source: {qid}")
        require(row.get("original_response_raw") == before[qid].get("response_raw"),
                f"Review baseline answer mismatch: {qid}")
        review = row["review"]
        check_fingerprint(row, fingerprint, qid)
        check_fingerprint(review, fingerprint, qid)
        for attempt in row.get("attempts", []):
            check_fingerprint(attempt, fingerprint, qid)
            require(attempt.get("question_id", qid) == qid, f"Attempt question mismatch: {qid}")
        if "selected_inputs" in identity:
            expected_input = identity["selected_inputs"].get(qid)
            require(expected_input is not None, f"Review question missing from manifest: {qid}")
            for item in (row, review, *row.get("attempts", [])):
                if "input_sha256" in item:
                    require(item["input_sha256"] == expected_input, f"Review input hash mismatch: {qid}")
        reviews[qid] = pick(review, REVIEW)
    if "selected_inputs" in identity:
        require(set(reviews) == set(identity["selected_inputs"]), "Manifest/review selection differs")
    abs_ids = [qid for qid, row in before.items() if abstention(row)]
    eligible = set(before) if scope == "all" else set(abs_ids)
    selected = eligible if requested is None else eligible & requested
    cases, prompt_ids = [], set()
    for qid, prompt in rows(paths["source_prompt_rows"]):
        prompt_ids.add(qid)
        require(qid in before, f"Prompt question missing from source results: {qid}")
        for key in QUESTION:
            if key in prompt and key in before[qid]:
                require(prompt[key] == before[qid][key], f"Prompt/source {key} mismatch: {qid}")
        if qid not in selected:
            continue
        omissions = []
        case = {"question_id": qid, **pick(prompt, QUESTION), **pick(before[qid], QUESTION),
                "before": {**pick(before[qid], ANSWER), "correct": correct(before[qid])},
                "after": {**pick(after[qid], ANSWER), "correct": correct(after[qid])},
                "saved_prompt": pick(prompt, PROMPT), "review": reviews.get(qid, {"status": "not_selected"}),
                "diagnostics": case_diagnostics(reviews.get(qid, {}), after[qid]),
                "omitted_message_fields": [key for key in ("messages", "prompt_messages") if key in prompt]}
        for key in case["omitted_message_fields"]:
            # Scan only for omission metadata; never retain message content or image bytes.
            clean(prompt[key], omissions)
        case = clean(case, omissions)
        case["omissions"] = omissions
        cases.append(case)
    require(prompt_ids == set(before), "Prompt/source question coverage differs")
    require(all(sha256(path) == hashes[name] for name, path in paths.items()),
            "An input changed during export; retry after the run stops writing")
    return {"review_dir": str(review_dir), "source_run_dir": str(source_dir), "fingerprint": fingerprint,
            "case_scope": scope, "diagnostic_groups": diagnostic_groups(cases),
            "input_sha256": hashes, "source_hashes_verified_against_manifest": verified,
            "overall": summary(list(before), before, after, reviews),
            "abstention": summary(abs_ids, before, after, reviews),
            "exported": summary([case["question_id"] for case in cases], before, after, reviews), "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_dirs", nargs="*", type=Path, help="Completed A2 review output directories")
    parser.add_argument("--output", type=Path, help="Required for export: new JSON path outside all input/source directories")
    parser.add_argument("--list-runs", type=Path, metavar="DIRECTORY", help="List actual saved review manifests without exporting")
    parser.add_argument("--scope", choices=("abstention", "all"), default="abstention",
                        help="all exports ordinary questions too, with correct controls and diagnosis groups")
    parser.add_argument("--question-ids", help="Optional comma-separated IDs within the selected scope")
    args = parser.parse_args()
    try:
        if args.list_runs is not None:
            require(not args.review_dirs and args.output is None and args.question_ids is None and args.scope == "abstention",
                    "--list-runs cannot be combined with export arguments")
            print(json.dumps(discover_runs(args.list_runs), ensure_ascii=False, indent=2))
            return
        require(args.review_dirs and args.output is not None, "Export requires review_dirs and --output")
        require(not args.output.expanduser().is_symlink(), "Output path already exists as a symlink")
        output = args.output.expanduser().resolve()
        require(not output.exists(), "Output already exists; choose a new path")
        requested = None if args.question_ids is None else set(args.question_ids.split(","))
        require(requested is None or all(re.fullmatch(r"[A-Za-z0-9_-]+", qid) for qid in requested),
                "--question-ids must contain nonempty comma-separated question IDs")
        inputs = []
        for path in args.review_dirs:
            review_dir = path.expanduser().resolve()
            manifest_path = review_dir / "answer_review_manifest.json"
            require(manifest_path.is_file(),
                    f"Review manifest not found: {manifest_path}. "
                    "Locate the actual output directory with: python3 export_abstention_review_cases.py --list-runs ./runs")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            source_dir = Path(manifest["source_run_dir"]).expanduser().resolve()
            require(isinstance(manifest.get("fingerprint"), str) and manifest["fingerprint"], "Missing fingerprint")
            require(all(directory != output and directory not in output.parents for directory in (review_dir, source_dir)),
                    "Output must be outside every input/source directory")
            require(review_dir not in [item[0] for item in inputs], "Duplicate review directory")
            inputs.append((review_dir, manifest, source_dir))
        runs = [export_run(*item, requested, scope=args.scope) for item in inputs]
        if requested is not None:
            exported = {case["question_id"] for run in runs for case in run["cases"]}
            require(requested <= exported, "Requested IDs are missing or outside the selected scope: " +
                    ",".join(sorted(requested - exported)))
        report = {"schema_version": 1, "case_scope": args.scope,
                  "note": "Saved answers/grades only; all selected cases include correct controls. "
                  "No retrieval, model calls, scoring, or input writes. Image paths are not image content; "
                  "messages and data URLs are omitted. Run scores describe all rows, independently of the export filter. "
                  "Rejected proposals are unscored; rejection alone does not establish a validator mistake. "
                  "Evidence availability describes saved sources, not the entire trajectory corpus.",
                  "runs": runs}
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps({"output": str(output), "runs": [{"fingerprint": run["fingerprint"],
                         "abstention": run["abstention"], "exported_count": len(run["cases"]),
                         "diagnostic_counts": {name: group["count"] for name, group in run["diagnostic_groups"].items()}}
                         for run in runs]}, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
