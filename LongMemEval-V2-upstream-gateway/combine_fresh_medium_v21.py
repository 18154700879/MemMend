#!/usr/bin/env python3
"""Verify and combine completed fresh medium v21 Enterprise and Web runs.

This program reads only run artifacts. It never calls a model or selects an
answer by its grade. Both domains must have completed the same five-stage
fresh recipe; the score is recomputed from their final, applied predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


STAGES = {
    "source": "00_source",
    "v11": "01_full_v11",
    "v13": "02_v13",
    "v17": "03_v17",
    "v21": "04_v21",
}
EXPECTED = {
    "enterprise": {"questions": 211, "abstention": 56, "ordinary": 155},
    "web": {"questions": 240, "abstention": 72, "ordinary": 168},
}
METHODS = {
    domain: f"{domain}_fresh_retrieval_stratified_v21_medium_p8_e4_rpm40"
    for domain in EXPECTED
}
CORRECTION_METHODS = {
    "enterprise": "abstention_focused_component_selection_v21",
    "web": "web_abstention_focused_component_selection_v21",
}
V17_METHODS = {
    "enterprise": "abstention_compact_sort_verification_v17",
    "web": "web_abstention_compact_sort_verification_v17",
}
COMBINED_METHOD = "combined_fresh_retrieval_stratified_v21_medium_p8_e4_rpm40"
FINAL_FILES = {"predictions.jsonl", "aggregated_metrics.json"}
HEX_DIGITS = set("0123456789abcdef")


class VerificationError(ValueError):
    """A result cannot be used as a completed fresh medium v21 score."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    require(path.is_file() and not path.is_symlink(), f"Missing or linked file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    file_digest(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"Invalid JSON object: {path}") from exc
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def indexed_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    file_digest(path)
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            require(bool(line.strip()), f"Blank JSONL row in {path}:{line_number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise VerificationError(f"Invalid JSONL row in {path}:{line_number}") from exc
            require(isinstance(row, dict), f"Expected JSONL object in {path}:{line_number}")
            qid = row.get("question_id")
            require(isinstance(qid, str) and bool(qid), f"Invalid question ID in {path}:{line_number}")
            require(qid not in rows, f"Duplicate question ID {qid} in {path}")
            rows[qid] = row
    return rows


def valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX_DIGITS


def stage_inventory(directory: Path, *, allow_symlinks: bool) -> dict[str, Any]:
    require(directory.is_dir() and not directory.is_symlink(), f"Missing or linked stage: {directory}")
    files: dict[str, Any] = {}
    for path in sorted(directory.rglob("*")):
        name = str(path.relative_to(directory))
        if path.is_symlink():
            require(allow_symlinks, f"Linked correction-stage artifact: {path}")
            files[name] = {"symlink_target": os.readlink(path)}
        elif path.is_file():
            files[name] = file_digest(path)
    return files


def _option_value(argv: Any, option: str) -> str:
    require(isinstance(argv, list) and argv.count(option) == 1, f"Missing or repeated source option {option}")
    index = argv.index(option)
    require(index + 1 < len(argv) and isinstance(argv[index + 1], str), f"Invalid source option {option}")
    return argv[index + 1]


def _validate_cohort(identity: dict[str, Any], domain: str) -> tuple[set[str], set[str], dict[str, str]]:
    cohort = identity.get("cohort")
    require(isinstance(cohort, dict), f"{domain}: missing raw cohort")
    counts = EXPECTED[domain]
    require(cohort.get("domain") == domain and cohort.get("tier") == "medium",
            f"{domain}: cohort is not medium {domain}")
    require(all(type(cohort.get(key)) is int and cohort[key] == value for key, value in counts.items()),
            f"{domain}: wrong cohort counts")
    qids = cohort.get("question_ids")
    abs_ids = cohort.get("abstention_ids")
    require(isinstance(qids, list) and len(qids) == counts["questions"]
            and all(isinstance(qid, str) and qid for qid in qids)
            and qids == sorted(set(qids)), f"{domain}: invalid full question inventory")
    require(isinstance(abs_ids, list) and len(abs_ids) == counts["abstention"]
            and all(isinstance(qid, str) and qid for qid in abs_ids)
            and abs_ids == sorted(set(abs_ids)) and set(abs_ids) <= set(qids),
            f"{domain}: invalid abstention question inventory")
    expected_meta = {"questions.jsonl", "trajectories.jsonl", "haystacks/lme_v2_medium.json"}
    metadata = cohort.get("metadata_sha256")
    require(isinstance(metadata, dict) and set(metadata) == expected_meta
            and all(valid_sha256(value) for value in metadata.values()),
            f"{domain}: incomplete medium raw-data hashes")
    return set(qids), set(abs_ids), metadata


def _validate_fresh_identity(root: Path, domain: str, fresh: dict[str, Any]) -> tuple[set[str], set[str], dict[str, str]]:
    identity = fresh.get("identity")
    require(isinstance(identity, dict) and identity.get("method") == METHODS[domain],
            f"{domain}: wrong fresh method (old Web v11 or small runs are excluded)")
    require(fresh.get("run_fingerprint") == canonical_digest(identity),
            f"{domain}: fresh fingerprint differs from identity")
    require(identity.get("historical_run_inputs") == []
            and identity.get("application_uses_dataset_abstention_labels") is True
            and identity.get("label_blind_end_to_end") is False,
            f"{domain}: fresh method or application policy differs")
    code_hashes = identity.get("code_sha256")
    require(isinstance(code_hashes, dict) and bool(code_hashes)
            and all(isinstance(name, str) and name and valid_sha256(value)
                    for name, value in code_hashes.items()),
            f"{domain}: missing bound implementation hashes")
    expected_paths = {stage: str(root / dirname) for stage, dirname in STAGES.items()}
    require(identity.get("stage_paths") == expected_paths,
            f"{domain}: stage paths do not belong to this result directory")
    argv = identity.get("source_argv")
    require(_option_value(argv, "--domain") == domain
            and _option_value(argv, "--tier") == "medium"
            and _option_value(argv, "--output-dir") == expected_paths["source"]
            and _option_value(argv, "--data-root") == identity.get("data_root")
            and all(flag not in argv for flag in ("--limit", "--question-ids", "--resume-prompt-build")),
            f"{domain}: source did not request the full fresh medium cohort")
    return _validate_cohort(identity, domain)


def _completed_manifest(root: Path, domain: str, fresh: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    recovery_path = root / "recovery_manifest.json"
    if not os.path.lexists(recovery_path):
        require(fresh.get("outcome") == "complete", f"{domain}: fresh run is incomplete")
        return root / "fresh_manifest.json", fresh
    recovery = read_object(recovery_path)
    identity = recovery.get("identity")
    original = fresh.get("identity")
    require(fresh.get("outcome") == "interrupted" and fresh.get("active_stage") == "source"
            and fresh.get("stages") == {}, f"{domain}: invalid original interruption for recovery")
    require(isinstance(identity, dict) and identity.get("method") == METHODS[domain] + "_recovery"
            and recovery.get("run_fingerprint") == canonical_digest(identity)
            and recovery.get("outcome") == "complete", f"{domain}: recovery is incomplete or has the wrong method")
    require(identity.get("original_run_fingerprint") == fresh.get("run_fingerprint")
            and identity.get("original_manifest_sha256") == file_digest(root / "fresh_manifest.json")
            and identity.get("cohort") == original.get("cohort")
            and identity.get("data_root") == original.get("data_root")
            and identity.get("frozen_code_sha256") == original.get("code_sha256")
            and identity.get("application_uses_dataset_abstention_labels") is True
            and identity.get("label_blind_end_to_end") is False,
            f"{domain}: recovery is not bound to the original medium run")
    argv = identity.get("source_argv")
    require(_option_value(argv, "--domain") == domain and _option_value(argv, "--tier") == "medium"
            and _option_value(argv, "--output-dir") == str(root / STAGES["source"])
            and isinstance(argv, list) and argv.count("--resume-prompt-build") == 1,
            f"{domain}: recovery did not resume the matching medium source")
    return recovery_path, recovery


def _validate_stages(root: Path, domain: str, manifest: dict[str, Any]) -> None:
    stages = manifest.get("stages")
    require(isinstance(stages, dict) and set(stages) == set(STAGES),
            f"{domain}: the five fresh stages did not all finish")
    for stage, dirname in STAGES.items():
        receipt = stages[stage]
        require(isinstance(receipt, dict) and receipt.get("outcome") == "complete",
                f"{domain}: incomplete {stage} stage")
        inventory = stage_inventory(root / dirname, allow_symlinks=stage == "source")
        require(receipt.get("files") == inventory, f"{domain}: {stage} artifact receipt differs")


def _validate_v21(root: Path, domain: str, qids: set[str], abs_ids: set[str],
                  manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    stage_root = root / STAGES["v21"]
    stage_manifest = read_object(stage_root / "v12_manifest.json")
    identity = stage_manifest.get("identity")
    require(isinstance(identity, dict) and identity.get("method") == CORRECTION_METHODS[domain]
            and identity.get("domains") == [domain]
            and identity.get("controls_per_domain") == EXPECTED[domain]["ordinary"]
            and stage_manifest.get("fingerprint") == canonical_digest(identity)
            and stage_manifest.get("outcome") == "complete"
            and isinstance(stage_manifest.get("invocations"), list)
            and bool(stage_manifest["invocations"])
            and stage_manifest["invocations"][-1].get("outcome") == "complete",
            f"{domain}: v21 correction stage is incomplete or has the wrong method")
    selected = identity.get("inputs", {}).get(domain, {}).get("selected")
    require(isinstance(selected, dict) and set(selected) == qids
            and all(selected[qid] == ("abstention" if qid in abs_ids else "normal_control") for qid in qids),
            f"{domain}: v21 did not select the complete raw cohort")
    binding = identity["inputs"][domain]
    source = root / STAGES["source"]
    v11 = root / STAGES["v11"]
    v13 = root / STAGES["v13"]
    v17 = root / STAGES["v17"]
    source_files = binding.get("source_files")
    require(binding.get("source_run") == str(source)
            and isinstance(source_files, dict)
            and set(source_files) == {"per_question.jsonl", "prompt_rows.jsonl", "run_args.json"}
            and all(manifest["stages"]["source"]["files"].get(name) == value
                    and valid_sha256(value) for name, value in source_files.items()),
            f"{domain}: v21 did not use this run's fresh source")
    v11_manifest = read_object(v11 / "full_manifest.json")
    v11_identity = v11_manifest.get("identity")
    v11_files = binding.get("v11_files_sha256")
    require(isinstance(v11_identity, dict)
            and v11_identity.get("method") == f"{domain}_full_saved_evidence_v11_v5_128k_c8"
            and (v11_identity.get("domain") == "web" if domain == "web"
                 else v11_identity.get("domain") in (None, "enterprise"))
            and v11_identity.get("source_run") == str(source)
            and v11_manifest.get("outcome") == "complete"
            and v11_manifest.get("fingerprint") == canonical_digest(v11_identity)
            and binding.get("v11_run") == str(v11)
            and binding.get("v11_fingerprint") == v11_manifest["fingerprint"]
            and v11_identity.get("source_files") == source_files
            and v11_identity.get("expected_questions") == len(qids)
            and isinstance(v11_identity.get("selected_ids"), list)
            and len(v11_identity["selected_ids"]) == len(qids)
            and set(v11_identity["selected_ids"]) == qids
            and isinstance(v11_files, dict) and bool(v11_files)
            and all(manifest["stages"]["v11"]["files"].get(name) == value
                    and valid_sha256(value) for name, value in v11_files.items()),
            f"{domain}: v21 did not use this run's completed v11")
    v13_manifest = read_object(v13 / "v12_manifest.json")
    v13_identity = v13_manifest.get("identity")
    v13_binding = v13_identity.get("inputs", {}).get(domain, {}) if isinstance(v13_identity, dict) else {}
    require(isinstance(v13_identity, dict)
            and v13_identity.get("method") == "abstention_state_comparison_v13"
            and v13_identity.get("domains") == [domain]
            and v13_manifest.get("outcome") == "complete"
            and v13_manifest.get("fingerprint") == canonical_digest(v13_identity)
            and v13_binding.get("source_run") == str(source)
            and v13_binding.get("source_files") == source_files
            and v13_binding.get("v11_run") == str(v11)
            and v13_binding.get("v11_fingerprint") == v11_manifest["fingerprint"]
            and v13_binding.get("selected") == selected,
            f"{domain}: v13 is not bound to this run's source and v11")
    v17_manifest = read_object(v17 / "v12_manifest.json")
    v17_identity = v17_manifest.get("identity")
    v17_binding = v17_identity.get("inputs", {}).get(domain, {}) if isinstance(v17_identity, dict) else {}
    prior = v17_binding.get("current_baseline")
    current = binding.get("current_baseline")
    require(isinstance(v17_identity, dict) and v17_identity.get("method") == V17_METHODS[domain]
            and v17_identity.get("domains") == [domain]
            and v17_manifest.get("outcome") == "complete"
            and v17_manifest.get("fingerprint") == canonical_digest(v17_identity)
            and v17_binding.get("source_run") == str(source)
            and v17_binding.get("source_files") == source_files
            and v17_binding.get("v11_run") == str(v11)
            and v17_binding.get("v11_fingerprint") == v11_manifest["fingerprint"]
            and v17_binding.get("selected") == selected
            and isinstance(prior, dict)
            and prior.get("method") == "abstention_state_comparison_v13"
            and prior.get("run_dir") == str(v13)
            and prior.get("run_fingerprint") == v13_manifest["fingerprint"]
            and prior.get("files_sha256") == manifest["stages"]["v13"]["files"]
            and isinstance(current, dict)
            and current.get("method") == V17_METHODS[domain]
            and current.get("run_dir") == str(v17)
            and current.get("run_fingerprint") == v17_manifest["fingerprint"]
            and current.get("files_sha256") == manifest["stages"]["v17"]["files"],
            f"{domain}: v21 did not use this run's completed v17")
    stage_files = stage_inventory(stage_root, allow_symlinks=False)
    stage_files.pop("v12_manifest.json")
    require(stage_manifest.get("output_files") == stage_files,
            f"{domain}: v21 output file inventory differs")
    predictions = indexed_jsonl(stage_root / "predictions.jsonl")
    candidates = indexed_jsonl(stage_root / "candidate_results.jsonl")
    require(set(predictions) == set(candidates) == qids,
            f"{domain}: incomplete v21 predictions or candidate records")
    for qid, row in predictions.items():
        candidate = candidates[qid]
        require(row.get("domain") == candidate.get("domain") == domain
                and row.get("selected") is True and candidate.get("selected") is True
                and candidate.get("group") == selected[qid]
                and isinstance(row.get("answer"), str) and type(row.get("score_bool")) is bool,
                f"{domain}: invalid applied prediction for {qid}")
        for key in ("baseline", "final", "applied"):
            require(isinstance(candidate.get(key + "_answer"), str)
                    and type(candidate.get(key + "_score")) is bool,
                    f"{domain}: incomplete {key} candidate for {qid}")
        applied = "final" if qid in abs_ids else "baseline"
        require((row["answer"], row["score_bool"])
                == (candidate["applied_answer"], candidate["applied_score"])
                == (candidate[applied + "_answer"], candidate[applied + "_score"]),
                f"{domain}: v21 stratified application differs for {qid}")
    stage_metrics = read_object(stage_root / "aggregated_metrics.json")
    cohorts = stage_metrics.get("cohorts", {}).get(domain, {})
    require(stage_metrics.get("method") == CORRECTION_METHODS[domain]
            and stage_metrics.get("run_fingerprint") == stage_manifest["fingerprint"]
            and stage_metrics.get("selected_total") == len(qids)
            and isinstance(cohorts, dict), f"{domain}: v21 stage metrics identity differs")
    # The normal_controls cohort reports diagnostic proposals; those answers
    # are intentionally not applied to the final ordinary predictions.
    for name, ids in (("full", qids), ("abstention", abs_ids)):
        score = cohorts.get(name, {}).get("final", {})
        require(score.get("count") == len(ids)
                and score.get("correct") == sum(predictions[qid]["score_bool"] for qid in ids),
                f"{domain}: v21 {name} stage score differs from applied predictions")
    return predictions


def group_score(rows: dict[str, dict[str, Any]], ids: set[str]) -> dict[str, int | float]:
    correct = sum(rows[qid]["score_bool"] for qid in ids)
    return {"count": len(ids), "correct": correct, "accuracy": correct / len(ids)}


def _match_score(actual: Any, expected: dict[str, int | float], label: str) -> None:
    require(isinstance(actual, dict), f"{label}: missing score")
    require(type(actual.get("count")) is int and actual["count"] == expected["count"]
            and type(actual.get("correct")) is int and actual["correct"] == expected["correct"],
            f"{label}: count or correct total differs from predictions")
    accuracy = actual.get("accuracy")
    require(type(accuracy) in (int, float) and math.isfinite(accuracy)
            and math.isclose(accuracy, expected["accuracy"], rel_tol=0, abs_tol=1e-12),
            f"{label}: accuracy differs from predictions")


def validate_run(result_dir: Path, domain: str) -> dict[str, Any]:
    require(domain in EXPECTED, f"Unknown domain: {domain}")
    require(result_dir.is_dir() and not result_dir.is_symlink(), f"Missing or linked result directory: {result_dir}")
    root = result_dir.resolve()
    fresh_path = root / "fresh_manifest.json"
    fresh = read_object(fresh_path)
    qids, abs_ids, metadata = _validate_fresh_identity(root, domain, fresh)
    manifest_path, manifest = _completed_manifest(root, domain, fresh)
    _validate_stages(root, domain, manifest)
    final_files = manifest.get("final_files")
    require(isinstance(final_files, dict) and set(final_files) == FINAL_FILES
            and all(valid_sha256(value) and file_digest(root / name) == value for name, value in final_files.items()),
            f"{domain}: final file hashes differ from completed manifest")
    metrics = read_object(root / "aggregated_metrics.json")
    require(metrics.get("method") == manifest["identity"]["method"]
            and metrics.get("tier") == "medium"
            and metrics.get("run_fingerprint") == manifest["run_fingerprint"]
            and metrics.get("fresh_retrieval") is True
            and metrics.get("historical_predictions_reused") is False
            and metrics.get("application_uses_dataset_abstention_labels") is True
            and metrics.get("label_blind_end_to_end") is False
            and metrics.get("stage_paths") == fresh["identity"]["stage_paths"],
            f"{domain}: final metrics identity or application policy differs")
    if manifest_path.name == "recovery_manifest.json":
        recovery = metrics.get("retrieval_recovery")
        require(isinstance(recovery, dict)
                and recovery.get("original_run_fingerprint") == fresh["run_fingerprint"]
                and recovery.get("recovery_manifest") == str(manifest_path)
                and type(recovery.get("reused_prompt_checkpoints")) is int
                and 0 <= recovery["reused_prompt_checkpoints"] <= len(qids),
                f"{domain}: final metrics are not bound to completed recovery")
    else:
        require("retrieval_recovery" not in metrics,
                f"{domain}: recovery metadata is present without a recovery manifest")
    rows = indexed_jsonl(root / "predictions.jsonl")
    require(set(rows) == qids, f"{domain}: final predictions do not cover the raw cohort")
    stage_rows = _validate_v21(root, domain, qids, abs_ids, manifest)
    require(rows == stage_rows, f"{domain}: top-level predictions differ from applied v21 stage")
    score = group_score(rows, qids)
    abstention = group_score(rows, abs_ids)
    ordinary = group_score(rows, qids - abs_ids)
    for name, expected in ((domain, score), ("abstention", abstention), ("ordinary", ordinary)):
        _match_score(metrics.get(name), expected, f"{domain}/{name}")
    return {"domain": domain, "root": root, "rows": rows, "qids": qids, "abs_ids": abs_ids,
            "metadata": metadata, "score": score, "abstention": abstention, "ordinary": ordinary,
            "metrics": metrics, "manifest": manifest,
            "source": {"result_dir": str(root), "method": metrics["method"], "tier": "medium",
                       "run_fingerprint": manifest["run_fingerprint"],
                       "manifest": str(manifest_path), "manifest_sha256": file_digest(manifest_path),
                       "predictions_sha256": final_files["predictions.jsonl"],
                       "metrics_sha256": final_files["aggregated_metrics.json"]}}


def combine(enterprise_result: Path, web_result: Path) -> tuple[dict[str, Any], bytes]:
    enterprise = validate_run(enterprise_result, "enterprise")
    web = validate_run(web_result, "web")
    require(enterprise["root"] != web["root"], "Enterprise and Web result directories must differ")
    require(not (enterprise["qids"] & web["qids"]), "Enterprise and Web question IDs overlap")
    require(enterprise["metadata"] == web["metadata"],
            "Enterprise and Web runs used different raw datasets or medium haystacks")
    all_rows: list[dict[str, Any]] = []
    for run in (enterprise, web):
        for qid in sorted(run["rows"]):
            row = run["rows"][qid]
            all_rows.append({"domain": run["domain"], "question_id": qid,
                             "group": "abstention" if qid in run["abs_ids"] else "ordinary",
                             "answer": row["answer"], "score_bool": row["score_bool"]})
    require(len(all_rows) == 451, "Combined result must contain 451 distinct questions")
    combined_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows).encode("utf-8")
    total_correct = enterprise["score"]["correct"] + web["score"]["correct"]
    abstention_correct = enterprise["abstention"]["correct"] + web["abstention"]["correct"]
    ordinary_correct = enterprise["ordinary"]["correct"] + web["ordinary"]["correct"]
    require(total_correct == abstention_correct + ordinary_correct, "Combined group scores do not add up")
    payload = {"method": COMBINED_METHOD, "tier": "medium",
               "combined": {"count": 451, "correct": total_correct, "accuracy": total_correct / 451},
               "enterprise": enterprise["score"], "web": web["score"],
               "abstention": {"count": 128, "correct": abstention_correct,
                               "accuracy": abstention_correct / 128},
               "ordinary": {"count": 323, "correct": ordinary_correct,
                            "accuracy": ordinary_correct / 323},
               "fresh_retrieval": True, "historical_predictions_reused": False,
               "application_uses_dataset_abstention_labels": True, "label_blind_end_to_end": False,
               "notes": [
                   "This is a label-aware development recipe: dataset abstention labels determine where later corrections apply.",
                   "Web v13/v17/v21 transfer the Enterprise correction rules; their applicability to Web questions may be limited.",
               ],
               "raw_data_sha256": enterprise["metadata"],
               "source_runs": {run["domain"]: run["source"] for run in (enterprise, web)},
               "combined_predictions_sha256": hashlib.sha256(combined_bytes).hexdigest()}
    return payload, combined_bytes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enterprise-result", type=Path, required=True,
                        help="Completed Enterprise medium fresh v21 result directory")
    parser.add_argument("--web-result", type=Path, required=True,
                        help="Completed Web medium fresh v21 result directory")
    parser.add_argument("--output-dir", type=Path,
                        help="Create a new directory with combined metrics and predictions; default is stdout")
    args = parser.parse_args(argv)
    output_dir = None
    if args.output_dir is not None:
        require(not os.path.lexists(args.output_dir.expanduser()),
                f"Use a new combined output directory: {args.output_dir}")
        output_dir = args.output_dir.expanduser().resolve()
        for source in (args.enterprise_result.resolve(), args.web_result.resolve()):
            require(not output_dir.is_relative_to(source) and not source.is_relative_to(output_dir),
                    "Combined output directory must be outside both source runs")
    payload, predictions = combine(args.enterprise_result, args.web_result)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "combined_predictions.jsonl").write_bytes(predictions)
        (output_dir / "combined_metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
