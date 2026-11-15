#!/usr/bin/env python3
"""Export all applied v17 Enterprise answers plus unchanged frozen Web answers.

Run the independent v17 audit first. This exporter does not pick individual
answers by their grades, edit source runs or apply ordinary diagnostic answers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
ENTERPRISE = ROOT / "runs/abstention_v17_20260922"
WEB = ANALYSIS / "imported_web_full_v11_128k_c8_20260921/runs/web_full_v11_v5_128k_c8_20260921"
OUTPUT = ANALYSIS / "abstention_v17_combined_predictions_20260922.jsonl"
AUDIT = ANALYSIS / "abstention_v17_result_20260922.json"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    values = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r["question_id"]: r for r in values}
    if len(result) != len(values):
        raise ValueError("duplicate_question_id")
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export():
    audit = read(AUDIT)
    require(audit.get("status") == "verified_complete"
            and audit.get("method") == "abstention_compact_sort_verification_v17", "Missing completed v17 audit")
    audited = audit["export_binding"]
    require(audited.get("actual_answer_changes_require_successful_selection") is True
            and audited.get("ordinary_diagnostics_not_applied") is True
            and audited.get("combined_count") == 451, "Incomplete application audit")
    manifests, result = {}, []
    for domain, directory, manifest_name, count in (
        ("enterprise", ENTERPRISE, "v12_manifest.json", 211),
        ("web", WEB, "full_manifest.json", 240),
    ):
        manifest = read(directory / manifest_name)
        require(manifest["outcome"] == "complete", "Run is incomplete")
        names = manifest["output_files"] if domain == "enterprise" else manifest["final_files"]
        binding = audited[domain]
        require(Path(binding["run_dir"]).resolve() == directory.resolve()
                and Path(binding["manifest_path"]).resolve() == (directory / manifest_name).resolve()
                and binding["manifest_sha256"] == digest(directory / manifest_name)
                and binding["run_fingerprint"] == manifest["fingerprint"]
                and binding["output_files" if domain == "enterprise" else "final_files"] == names,
                "Completed audit does not match this run")
        require(all(digest(directory / name) == sha for name, sha in names.items()), "Completed outputs changed")
        predictions = rows(directory / "predictions.jsonl")
        require(len(predictions) == count, "Wrong cohort size")
        if domain == "enterprise":
            require(manifest["identity"]["method"] == "abstention_compact_sort_verification_v17", "Wrong Enterprise method")
            binding = manifest["identity"]["inputs"]["enterprise"]
            overlay = binding["current_baseline"]
            previous_path = Path(overlay["run_dir"]) / "predictions.jsonl"
            require(digest(previous_path) == overlay["files_sha256"]["predictions.jsonl"], "v13 baseline changed")
            previous = rows(previous_path)
            prompts = rows(Path(binding["source_run"]) / "prompt_rows.jsonl")
            candidates = rows(directory / "candidate_results.jsonl")
            require(set(predictions) == set(previous) == set(prompts) == set(candidates), "Enterprise inventory differs")
            for qid, prediction in predictions.items():
                row = candidates[qid]
                require((prediction["answer"], prediction["score_bool"]) == (row["applied_answer"], row["applied_score"]), "Applied result mismatch")
                if not prompts[qid]["is_abstention_problem"]:
                    require((prediction["answer"], prediction["score_bool"]) == (previous[qid]["answer"], previous[qid]["score_bool"]), "Normal diagnostic answer was applied")
        for qid, prediction in predictions.items():
            require(isinstance(prediction["answer"], str) and type(prediction["score_bool"]) is bool, "Incomplete prediction")
            result.append({"domain": domain, "question_id": qid, "answer": prediction["answer"], "score_bool": prediction["score_bool"]})
        manifests[domain] = {
            "predictions_path": str(directory / "predictions.jsonl"),
            "predictions_sha256": digest(directory / "predictions.jsonl"),
            "manifest_path": str(directory / manifest_name),
            "manifest_sha256": digest(directory / manifest_name),
        }
    encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result)
    require(len(result) == 451 and len({(r["domain"], r["question_id"]) for r in result}) == 451, "Combined inventory mismatch")
    if OUTPUT.exists():
        require(OUTPUT.read_text() == encoded, "Existing export differs")
    else:
        OUTPUT.write_text(encoded)
    receipt = {"method": "v17_enterprise_abstention_only_plus_frozen_web_v11",
        "audit_path": str(AUDIT), "audit_sha256": digest(AUDIT),
        "source_runs_unchanged": True, "sources": manifests, "output": str(OUTPUT), "output_sha256": digest(OUTPUT),
        "count": len(result), "correct": sum(r["score_bool"] for r in result),
        "accuracy": sum(r["score_bool"] for r in result) / len(result),
        "normal_v17_diagnostic_proposals_applied": False}
    receipt_path = OUTPUT.with_suffix(".receipt.json")
    encoded_receipt = json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    if receipt_path.exists():
        require(receipt_path.read_text() == encoded_receipt, "Existing receipt differs")
    else:
        receipt_path.write_text(encoded_receipt)
    print(json.dumps({"output": str(OUTPUT), "receipt": str(receipt_path), "count": receipt["count"], "correct": receipt["correct"]}, indent=2))


if __name__ == "__main__":
    export()
