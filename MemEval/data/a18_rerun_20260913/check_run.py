"""Verify the frozen rerun and report execution errors independently of F1."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path(__file__).with_name("protocol.json")


def verify_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    expected_hashes = {
        **protocol["code_sha256"],
        protocol["dataset"]: protocol["dataset_file_sha256"],
        protocol["navigation"]: protocol["navigation_sha256"],
    }
    for relative, expected in expected_hashes.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen file changed: {relative}")
    return protocol


def inspect_completion(directory, protocol):
    manifest = json.loads((directory / "manifest.json").read_text())
    expected_ids = set(protocol["question_ids"])
    reports = {}
    complete = manifest["status"] == "complete"
    has_errors = False
    for name in protocol["required_execution_stages"]:
        payload = json.loads((directory / f"{name}_results.json").read_text())
        if payload["gateway_configuration"] != manifest["identity"]:
            raise ValueError(f"Mixed run identity: {name}")
        rows = payload["results"]
        complete &= len(rows) == len(expected_ids) and {r["question_id"] for r in rows} == expected_ids
        answer_errors = [r for r in rows if r.get("answer_status") != "ok"]
        judge_errors = [r for r in rows if r.get("judge_status") == "error"]
        missing_judge = [r for r in rows if r.get("judge_status") != "ok"]
        review_errors = [r for r in rows if r.get("answer_diagnostics", {}).get("anchored_status") == "reader_error_fallback"]
        upstream_errors = sum(r.get("answer_diagnostics", {}).get("upstream_reader_fallbacks", 0) for r in rows)
        has_errors |= bool(answer_errors or missing_judge or review_errors or upstream_errors)
        reports[name] = {
            "n_recorded": len(rows),
            "n_answered": len(rows) - len(answer_errors),
            "answer_failures": len(answer_errors),
            "n_judged": len(rows) - len(missing_judge),
            "judge_request_failures": len(judge_errors),
            "judge_not_run": sum(r.get("judge_status") is None for r in rows),
            "own_reader_error_fallbacks": len(review_errors),
            "upstream_reader_error_fallback_events": upstream_errors,
            "answer_error_types": dict(Counter(r.get("answer_error", "missing status") for r in answer_errors)),
            "review_error_types": dict(Counter(r["answer_diagnostics"].get("anchored_error", "missing error") for r in review_errors)),
            "failure_zero_conversation_macro_f1": payload["summary"]["failure_zero_conversation_macro_f1"],
        }
    status = "incomplete" if not complete else "completed_with_errors" if has_errors else "completed_without_execution_errors"
    return {"status": status, "manifest_status": manifest["status"], "n_expected": len(expected_ids), "variants": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    protocol = verify_protocol()
    if args.preflight:
        print(json.dumps({"status": "frozen_files_verified", "python": sys.executable, "n_questions": protocol["question_count"], "run_directory": protocol["run_directory"]}, indent=2))
        return
    directory = ROOT / protocol["run_directory"]
    report = inspect_completion(directory, protocol)
    (directory / "execution_health.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "completed_without_execution_errors":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
