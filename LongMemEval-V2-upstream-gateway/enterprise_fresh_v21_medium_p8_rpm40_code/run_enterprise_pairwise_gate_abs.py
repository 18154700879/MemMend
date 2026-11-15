#!/usr/bin/env python3
"""Compare frozen v6 candidates for 56 Enterprise abstention cases and 24 controls.

Run without arguments in the longmemeval environment. A repeat invocation reuses
completed assessments and scores; only incomplete Reader calls are requested.
Benchmark metadata selects an offline evaluation cohort, never Reader hints or
a production routing policy. Both fixed answers are visible under blinded labels;
original answers and scores remain immutable. This launcher requires a completed full80
v6 generation run and reports generation costs separately from gate costs.
"""
from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import enterprise_abs_selection as selection
from memory_modules import enterprise_pairwise_gate_v9 as protocol

METHOD = protocol.METHOD
READER_SCOPE = "blinded_pairwise_gate"
CONCURRENCY = 4
MAX_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 450
DRY_RUN = False

_spec = importlib.util.spec_from_file_location(
    "_enterprise_pairwise_gate_abs_engine", ROOT / "run_enterprise_candidate_gate.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing Enterprise candidate gate driver")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.__file__ = str(Path(__file__).resolve())
engine.protocol = protocol
engine.METHOD = METHOD
engine.READER_SCOPE = READER_SCOPE
engine.OUTPUT_NAME = engine.SOURCE_NAME + "_pairwise_gate_v9_abs56_control24_20260918"
engine.GENERATION_NAME = engine.SOURCE_NAME + "_facts_reader_v6_abs56_control24_20260918"
engine.CONCURRENCY = CONCURRENCY
engine.MAX_TOKENS = MAX_TOKENS
engine.REQUEST_TIMEOUT_SECONDS = REQUEST_TIMEOUT_SECONDS
engine.METHOD_FILES = tuple(dict.fromkeys((*engine.METHOD_FILES,
    "run_enterprise_candidate_gate.py", "run_enterprise_pairwise_gate.py",
    "run_enterprise_pairwise_gate_abs.py", "evaluation/enterprise_abs_selection.py",
    "memory_modules/enterprise_pairwise_gate_v9.py")))
SOURCE_NAME = engine.SOURCE_NAME
OUTPUT_NAME = engine.OUTPUT_NAME
GENERATION_NAME = engine.GENERATION_NAME


def cohort_summary(rows, reviews):
    """Counterfactual paired scores plus coverage; never independent accuracy."""
    result = engine.summarize_rows(rows)
    selected = [reviews[row["question_id"]] for row in rows]
    valid = [r for r in selected if r.get("validation", {}).get("valid") is True]
    corrected = result["scored_candidates"]
    result.update(
        valid_assessments=len(valid),
        valid_assessment_rate=len(valid) / len(rows) if rows else None,
        kept_assessments=sum(r["status"] in {"kept", "unchanged_proposal"} for r in selected),
        missing_evidence_assessments=sum(r["status"] == "needs_evidence" for r in selected),
        transport_failed_questions=sum(r["status"] == "review_failed" for r in selected),
        invalid_assessments=sum(r["status"] == "invalid_review" for r in selected),
        preflight_skipped_questions=sum("validation" not in r and r["status"] != "review_failed" for r in selected),
        baseline_retained_questions=len(rows) - corrected,
        candidate_accuracy=result["candidate_correct"] / corrected if corrected else None,
        wrong_baseline_corrected=result["improved"],
        correct_baseline_damaged=result["regressed"],
        correct_baseline_damage_rate=(result["regressed"] / result["baseline_correct"]
                                     if result["baseline_correct"] else None),
        validation_errors=dict(Counter(error for r in selected
            for error in r.get("validation", {}).get("errors", []))),
    )
    return result


def build_cohort_report(destination, metrics, metadata):
    rows = engine.load_rows(destination / "candidate_results.jsonl")
    outputs = engine.load_rows(destination / "review_outputs.jsonl")
    expected_ids = set(selection.PILOT_QUESTION_IDS)
    engine.require(len(rows) == len(expected_ids) and {r["question_id"] for r in rows} == expected_ids,
                   "Cohort candidate identities changed")
    engine.require(len(outputs) == len(expected_ids) and {r["question_id"] for r in outputs} == expected_ids,
                   "Cohort review identities changed")
    review_by_id = {r["question_id"]: r["review"] for r in outputs}
    groups = {name: tuple(qids) for name, qids in selection.GROUP_QUESTION_IDS.items()}
    groups.update(
        all_abs=groups["abs_dev24"] + groups["abs_non_dev24"],
        normal_controls=groups["normal_dev24"] + groups["normal_hash_control"],
        original_dev24=groups["abs_dev24"] + groups["normal_dev24"],
        all_selected=selection.PILOT_QUESTION_IDS,
    )
    latest_attempts = [r["attempts"][-1] for r in outputs if r["attempts"]]
    report = {
        "method": protocol.METHOD, "scope": engine.READER_SCOPE,
        "run_fingerprint": metrics["run_fingerprint"],
        "selection_policy": selection.SELECTION_POLICY,
        "selection_provenance": selection.SELECTION_PROVENANCE,
        "source_metadata_validation": metadata,
        "source_baseline": metrics["source_baseline"],
        "cohorts": {name: cohort_summary([r for r in rows if r["question_id"] in qids], review_by_id)
                    for name, qids in groups.items()},
        "abs_by_category": {category: cohort_summary([r for r in rows
            if selection.SOURCE_CATEGORY_BY_ID[r["question_id"]] == category], review_by_id)
            for category in sorted(selection.ABS_CATEGORIES)},
        "latest_attempt_statuses": dict(Counter(r["status"] for r in latest_attempts)),
        "transport": metrics["transport"],
        "generation_stage": metrics["generation_stage"],
        "stage_costs": metrics["stage_costs"],
        "candidate_application": "disabled", "applied_revisions": 0,
        "candidate_answer_visible": True,
        "provenance_policy": "program_owned_packet_provenance",
        "citation_policy": "no_model_citation_claim",
        "notes": [
            "All 56 source benchmark abstention cases are included, not only answers containing UNKNOWN.",
            "The 44 non-dev24 cases are reported separately; absence of other historical exposure is not claimed.",
            "Normal controls include 12 historical dev24 cases and 12 frozen seeded-ID cases, without score filtering.",
            "Benchmark category, gold, score and cohort labels are excluded from Reader messages.",
            "The two fixed answers are presented under blinded labels. The gate only selects one; the original Judge scores only a selected fixed candidate. Retention does not certify support.",
            "Paired scores retain original answers for non-proposals and are not independent answering accuracy.",
            "Program-owned packet provenance identifies supplied evidence. The model generates no citation claim; semantic entailment remains unverified.",
            "Correct-baseline damage is measured on all controls, including previously wrong ones; denominator is explicit.",
            "No retrieval ran. Gap reports require evidence inspection before changing retrieval.",
            f"The gate token ceiling is {MAX_TOKENS}; thinking is explicitly enabled. Generation grades never route gate requests.",
            "Generation and gate costs are separate stages. The entire completed generation cost remains reported even when reused.",
        ],
    }
    engine.atomic_write_json(destination / "cohort_metrics.json", report)
    return report


def run_review(*, run_dir=None, generation_dir=None, output_dir=None, dry_run=False):
    source = Path(run_dir or ROOT / "runs" / SOURCE_NAME).expanduser().resolve()
    destination = Path(output_dir or ROOT / "runs" / OUTPUT_NAME).expanduser().resolve()
    paths = {name: source / name for name in ("per_question.jsonl", "prompt_rows.jsonl")}
    source_hashes = {name: engine.file_sha256(path) for name, path in paths.items()}
    records = engine.load_rows(paths["per_question.jsonl"])
    prompts = engine.load_rows(paths["prompt_rows.jsonl"])
    metadata = selection.validate_source_metadata(records, prompts)
    selected = selection.select_questions(records)
    engine.require(all(engine.file_sha256(path) == source_hashes[name] for name, path in paths.items()),
                   "Source changed during cohort selection")
    print(json.dumps({"cohort": selection.SELECTION_POLICY, "metadata": metadata,
        "selection_metadata_sha256": selection.SELECTION_METADATA_SHA256,
        "groups": {name: len(group) for name, group in selected.items()}}, ensure_ascii=False, indent=2), flush=True)
    # Explicit selection is essential: the frozen driver otherwise labels dev24.
    metrics = engine.run_pilot(run_dir=source, generation_dir=generation_dir,
        output_dir=destination, dry_run=dry_run, selection=selected)
    if dry_run:
        return {**metrics, "source_metadata_validation": metadata,
                "cohort_selection_provenance": selection.SELECTION_PROVENANCE}
    manifest = json.loads((destination / "pilot_manifest.json").read_text())
    engine.require(all(manifest["identity"]["source_files"][name] == digest for name, digest in source_hashes.items()),
                   "Source changed between cohort validation and execution")
    report = build_cohort_report(destination, metrics, metadata)
    print(json.dumps({"cohort_metrics": str(destination / "cohort_metrics.json"),
        "cohorts": {name: report["cohorts"][name] for name in
            ("all_abs", "abs_non_dev24", "normal_controls")}}, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    if DRY_RUN:
        run_review(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_review()
    else:
        engine.require(len(sys.argv) == 1, "Run this launcher without arguments")
        engine.bootstrap()

