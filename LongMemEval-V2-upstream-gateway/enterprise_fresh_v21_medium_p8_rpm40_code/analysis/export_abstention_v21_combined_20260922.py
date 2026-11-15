#!/usr/bin/env python3
"""Export all applied v21 Enterprise answers plus unchanged frozen Web answers.

Run the independent v21 audit first. This exporter does not pick individual
answers by their grades, edit source runs or apply ordinary diagnostic answers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
ENTERPRISE = ROOT / "runs/abstention_v21_20260922"
WEB = ANALYSIS / "imported_web_full_v11_128k_c8_20260921/runs/web_full_v11_v5_128k_c8_20260921"
OUTPUT = ANALYSIS / "abstention_v21_combined_predictions_20260922.jsonl"
AUDIT = ANALYSIS / "abstention_v21_result_20260922.json"
RUN_FINGERPRINT = "0239daeb770d377e3992b5b09ea1fddcdaa6d4b3aa4bed0e6b44355bd9d9a809"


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



def verify_files(directory, names):
    require(directory.is_dir() and not directory.is_symlink(), "Missing or linked source directory")
    for name, expected in names.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "Invalid receipt path")
        path = directory / relative
        require(path.is_file() and not path.is_symlink() and digest(path) == expected, "Bound source/output file changed")


def tree(directory):
    inventory = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink(), "Linked source file is not supported")
        if path.is_file():
            inventory[str(path.relative_to(directory))] = digest(path)
    return inventory


def verify_program_result(directory, qid, row, previous, fingerprint, generation_input):
    """The completed audit owns source entailment; recheck saved stage binding."""
    generation_dir = directory / "generation/enterprise" / qid
    require(not list(generation_dir.glob("attempt_*.json")), "Program generation contains HTTP attempts")
    generation = read(generation_dir / "result.json")
    expected = {"run_fingerprint": fingerprint, "domain": "enterprise", "question_id": qid,
        "phase": "generation", "input_sha256": generation_input,
        "generation_kind": "deterministic_structural_witness_candidate", "model_request": False}
    require(all(generation.get(key) == value for key, value in expected.items()), "Program result identity differs")
    require(generation["status"] == row["generation_status"]
        and generation["status"] in {"skipped", "kept", "proposal"}, "Unexpected deterministic generation status")
    if generation["status"] == "skipped":
        require(generation.get("answer") is None and generation.get("skip_status"), "Incomplete skipped result")
    else:
        require(generation["answer"] == row["generation_answer"]
            and generation.get("program_proof", {}).get("requires_full_packet_selection") is True
            and isinstance(generation.get("program_proof_sha256"), str)
            and len(generation["program_proof_sha256"]) == 64, "Unbound deterministic proposal")
        require((generation["status"] == "kept") == (generation["answer"] == previous["answer"]),
                "Program comparison to v17 differs")
    selection_dir = directory / "selection/enterprise" / qid
    selected = read(selection_dir / "result.json")
    expected = {"run_fingerprint": fingerprint, "domain": "enterprise", "question_id": qid, "phase": "selection"}
    require(all(selected.get(key) == value for key, value in expected.items())
        and selected["status"] == row["selection_status"], "Selection result identity differs")
    if selected["status"] == "selected":
        require(generation["status"] == "proposal" and selected["answer"] == generation["answer"]
            and selected["answer"] == row["final_answer"], "Selected answer is outside current/new comparison")
        attempts = [read(path) for path in sorted(selection_dir.glob("attempt_*.json"))]
        terminal = [attempt for attempt in attempts if attempt["status"] != "interrupted"]
        require(len(terminal) == 1, "Selected answer lacks exactly one terminal selector attempt")
        event = terminal[0]
        expected["input_sha256"] = selected["input_sha256"]
        require(all(event.get(key) == value for key, value in expected.items())
            and event["status"] == "ok" and event["finish_reason"] == "stop"
            and event["transport"]["complete"] is True and event["transport"]["done_marker"] is True,
            "Selected answer lacks successful bound selector transport")
    elif selected["status"] == "kept":
        require(selected["answer"] == previous["answer"] and row["final_answer"] == previous["answer"],
                "Kept selector result changed current answer")
    else:
        require(row["final_answer"] == previous["answer"], "Unsuccessful selector changed current answer")


def export():
    audit = read(AUDIT)
    require(audit.get("status") == "verified_complete"
            and audit.get("method") == "abstention_focused_component_selection_v21"
            and audit.get("run_fingerprint") == RUN_FINGERPRINT, "Missing completed v21 audit")
    verification = audit.get("verification", {})
    require(all(verification.get(name) is True for name in (
        "internally_retained_task_and_observation_strings_exact",
        "all_original_image_bindings_verified", "selector_complete_components_and_tasks_verified",
        "program_generation_has_zero_model_calls", "program_proofs_blind_to_answers_grades_categories",
        "all_generation_candidates_sources_and_current_baseline_equal_v20",
        "outside_component_ax_text_omission_explicit", "v18_v19_v20_results_excluded_from_baseline_and_score_reuse",
        "current_new_only_selection", "normal_diagnostics_not_applied", "web_unchanged"))
        and verification.get("selector_full_original_ax_text_sent") is False,
        "Incomplete v21 component/baseline verification")
    audited = audit["export_binding"]
    require(audited.get("actual_answer_changes_require_successful_selection") is True
            and audited.get("ordinary_diagnostics_not_applied") is True
            and audited.get("combined_count") == 451, "Incomplete application audit")
    manifests, result = {}, []
    audit_sha = digest(AUDIT)
    current_baseline_receipt = None
    abstention_ids = set()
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
        verify_files(directory, names)
        if domain == "enterprise":
            require({name: sha for name, sha in tree(directory).items() if name != manifest_name} == names,
                    "Enterprise output inventory changed")
        predictions = rows(directory / "predictions.jsonl")
        require(len(predictions) == count, "Wrong cohort size")
        if domain == "enterprise":
            require(manifest["identity"]["method"] == "abstention_focused_component_selection_v21"
                and manifest["identity"]["current_baseline"] == "completed_v17_abs_only"
                and audit["run_fingerprint"] == manifest["fingerprint"] == RUN_FINGERPRINT,
                "Wrong Enterprise method/baseline")
            binding = manifest["identity"]["inputs"]["enterprise"]
            overlay = binding["current_baseline"]
            previous_root = Path(overlay["run_dir"]).resolve()
            require(overlay["method"] == "abstention_compact_sort_verification_v17"
                and previous_root == (ROOT / "runs/abstention_v17_20260922").resolve(),
                "Current baseline is not the completed applied v17 run")
            verify_files(previous_root, overlay["files_sha256"])
            require(tree(previous_root) == overlay["files_sha256"], "v17 baseline inventory changed")
            previous_manifest = read(previous_root / "v12_manifest.json")
            require(previous_manifest["outcome"] == "complete"
                and previous_manifest["identity"]["method"] == overlay["method"]
                and previous_manifest["fingerprint"] == overlay["run_fingerprint"], "v17 baseline identity differs")
            current_baseline_receipt = {"run_dir": str(previous_root), "run_fingerprint": overlay["run_fingerprint"],
                "files_sha256": overlay["files_sha256"]}
            source_root = Path(binding["source_run"]).resolve()
            verify_files(source_root, binding["source_files"])
            previous_path = previous_root / "predictions.jsonl"
            require(digest(previous_path) == overlay["files_sha256"]["predictions.jsonl"], "v17 baseline changed")
            previous = rows(previous_path)
            prompts = rows(Path(binding["source_run"]) / "prompt_rows.jsonl")
            candidates = rows(directory / "candidate_results.jsonl")
            require(set(predictions) == set(previous) == set(prompts) == set(candidates), "Enterprise inventory differs")
            abstention_ids = {qid for qid, prompt in prompts.items() if prompt.get("is_abstention_problem") is True}
            require(len(abstention_ids) == 56 and len(predictions) - len(abstention_ids) == 155,
                "Abstention/ordinary denominator differs")
            require(not list((directory / "generation").rglob("attempt_*.json")),
                    "Program generation unexpectedly called a model")
            for qid, prediction in predictions.items():
                row = candidates[qid]
                require(row["baseline_origin"] == "v17_applied_predictions"
                    and (row["baseline_answer"], row["baseline_score"]) ==
                        (previous[qid]["answer"], previous[qid]["score_bool"]), "Applied v17 comparison differs")
                verify_program_result(directory, qid, row, previous[qid], manifest["fingerprint"],
                                      binding["generation_inputs"][qid])
                expected = (row["final_answer"], row["final_score"]) if qid in abstention_ids else (
                    previous[qid]["answer"], previous[qid]["score_bool"])
                require((prediction["answer"], prediction["score_bool"]) == expected,
                    "Prediction did not follow the predeclared final/application policy")
                if qid in abstention_ids and prediction["answer"] != previous[qid]["answer"]:
                    require(row["selection_status"] == "selected"
                        and row["final_answer"] == row["generation_answer"], "Changed answer lacks selected new proposal")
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
    correct = sum(row["score_bool"] for row in result)
    abstention_correct = sum(row["score_bool"] for row in result
        if row["domain"] == "enterprise" and row["question_id"] in abstention_ids)
    require(audit["combined_with_unchanged_web"]["full"]["final"]["count"] == 451
        and audit["combined_with_unchanged_web"]["full"]["final"]["correct"] == correct
        and audit["enterprise"]["abstention"]["final"]["correct"] == abstention_correct
        and audit["target_assessment"]["actual_final_abstention_correct"] == abstention_correct,
        "Export arithmetic differs from completed independent audit")
    require(digest(AUDIT) == audit_sha, "Audit changed during export")
    if OUTPUT.exists():
        require(OUTPUT.read_text() == encoded, "Existing export differs")
    else:
        OUTPUT.write_text(encoded)
    receipt = {"method": "v21_enterprise_abstention_only_plus_frozen_web_v11",
         "audit_path": str(AUDIT), "audit_sha256": audit_sha,
        "current_v17_baseline": current_baseline_receipt,
        "target_assessment": audit["target_assessment"],
        "enterprise_abstention_correct": abstention_correct,
        "generation_model_requests": 0,
        "candidate_alone_authorizes_application": False,
        "per_question_grade_selection_performed": False,
        "source_runs_unchanged": True, "sources": manifests, "output": str(OUTPUT), "output_sha256": digest(OUTPUT),
        "count": len(result), "correct": sum(r["score_bool"] for r in result),
        "accuracy": sum(r["score_bool"] for r in result) / len(result),
        "normal_v21_diagnostic_proposals_applied": False}
    receipt_path = OUTPUT.with_suffix(".receipt.json")
    encoded_receipt = json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    if receipt_path.exists():
        require(receipt_path.read_text() == encoded_receipt, "Existing receipt differs")
    else:
        receipt_path.write_text(encoded_receipt)
    print(json.dumps({"output": str(OUTPUT), "receipt": str(receipt_path), "count": receipt["count"], "correct": receipt["correct"]}, indent=2))


if __name__ == "__main__":
    export()
