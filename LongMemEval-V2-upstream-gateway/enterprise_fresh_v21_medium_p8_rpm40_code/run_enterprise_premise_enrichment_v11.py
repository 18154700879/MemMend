#!/usr/bin/env python3
"""Conservative premise enrichment plus one pass over v9 UNKNOWN answers.

All 80 outputs are materialized; selection uses visible answer text, not grades.
The v9 baseline and v10 proposals are immutable. New recovery answers take
precedence over accepted v10 proposals, then the v9 baseline is retained.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import fcntl
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import enterprise_abs_selection as selection
from memory_modules import enterprise_unknown_reader_v11 as protocol
from memory_modules.enterprise_premise_enrichment_v11 import accept_revision
from analysis import confirm_enterprise_multi_candidate_scores as snapshot

_spec = importlib.util.spec_from_file_location("_enterprise_unknown_v11_engine", ROOT / "run_enterprise_blind_reader.py")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.__file__ = str(Path(__file__).resolve())
engine.protocol = protocol
engine.METHOD = protocol.METHOD
engine.CONCURRENCY = 4
engine.MAX_TOKENS = 16384
engine.REQUEST_TIMEOUT_SECONDS = 450
SOURCE_NAME = engine.SOURCE_NAME
RECOVERY_NAME = SOURCE_NAME + "_unknown_reader_v11_20260918"
OUTPUT_NAME = SOURCE_NAME + "_premise_enrichment_v11_abs56_control24_20260918"
V10_NAME = SOURCE_NAME + "_multi_candidate_gate_v10_abs56_control24_20260918"
engine.METHOD_FILES = tuple(dict.fromkeys((*engine.METHOD_FILES,
    *snapshot.runner.engine.METHOD_FILES,
    "analysis/confirm_enterprise_multi_candidate_scores.py",
    "memory_modules/enterprise_unknown_reader_v11.py",
    "memory_modules/enterprise_premise_enrichment_v11.py",
    "run_enterprise_premise_enrichment_v11.py")))
require = engine.require
_bound = None
_score_candidates = engine.score_candidates


@contextmanager
def _output_lock(destination, dry_run):
    if dry_run:
        yield
        return
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def score_candidates(jobs, outputs, records, prompts, args, destination, fingerprint):
    # Preserve exact-answer scores rather than re-sampling an existing answer.
    for qid, result in outputs.items():
        if result["status"] != "correction_proposed":
            continue
        path = destination / "score_checkpoints" / f"{qid}.json"
        if path.exists():
            continue
        try:
            score, origin, digest = _bound.exact_score(qid, result["candidate_answer"], args)
        except ValueError as exc:
            if str(exc) != "No frozen score for the exact selected candidate":
                raise
            continue
        engine.atomic_write_json(path, {"run_fingerprint": fingerprint, "question_id": qid,
            "output_sha256": engine.payload_sha256("\\boxed{" + result["candidate_answer"] + "}"),
            "score_bool": score, "reused_from": origin, "reused_from_sha256": digest})
    _bound.assert_unchanged()
    return _score_candidates(jobs, outputs, records, prompts, args, destination, fingerprint)


engine.score_candidates = score_candidates


def combine_rows(previous, comparisons, recovery, prompts):
    """A grade-independent priority rule chooses text; grades follow that text."""
    rows = []
    for qid, old in previous.items():
        baseline = old["candidate_answer"] if old["status"] == "correction_proposed" else old["baseline_answer"]
        before = old["candidate_score"] if old["candidate_score"] is not None else old["baseline_score"]
        proposed = comparisons[qid]
        candidate, score, origin = None, None, "v9_retained"
        accepted, reason = False, "no_v10_proposal"
        if proposed["status"] == "correction_proposed":
            accepted, reason = accept_revision(prompts[qid]["question_text"], baseline, proposed["candidate_answer"])
            if accepted:
                candidate, score, origin = proposed["candidate_answer"], proposed["candidate_score"], "v10_enrichment"
        recovered = recovery.get(qid)
        if recovered is not None:
            require(baseline.strip().upper() == "UNKNOWN", "Recovery applied outside observable UNKNOWN subset")
            if recovered["status"] == "correction_proposed":
                allowed, _ = accept_revision(prompts[qid]["question_text"], baseline, recovered["candidate_answer"])
                require(allowed, "Invalid recovery answer")
                candidate, score, origin = recovered["candidate_answer"], recovered["candidate_score"], "v11_recovery"
        if candidate == baseline:
            candidate, score, origin = None, None, "v9_retained"
        if candidate is not None:
            require(type(score) is bool, "Selected candidate must have a valid score")
        outcome = "not_proposed" if score is None else (
            ("both_correct" if score else "regressed") if before else ("improved" if score else "both_wrong"))
        rows.append({"question_id": qid, "group": proposed["group"], "status": "kept" if score is None else "correction_proposed",
            "baseline_answer": baseline, "baseline_score": before, "candidate_answer": candidate,
            "candidate_score": score, "candidate_applied": False, "outcome": outcome, "origin": origin,
            "v10_enrichment_accepted": accepted, "v10_enrichment_reason": reason,
            "recovery_status": recovered["status"] if recovered is not None else None})
    return rows


def materialize(destination, previous, comparisons, recovery, prompts, identity, costs):
    fingerprint = engine.payload_sha256(identity)
    rows = combine_rows(previous, comparisons, recovery, prompts)
    require(len(rows) == 80 and {r["question_id"] for r in rows} == set(selection.PILOT_QUESTION_IDS),
            "Final result must cover all 80 frozen questions")
    groups = {k: tuple(v) for k, v in selection.GROUP_QUESTION_IDS.items()}
    groups.update(all_abs=groups["abs_dev24"] + groups["abs_non_dev24"],
        normal_controls=groups["normal_dev24"] + groups["normal_hash_control"],
        all_selected=selection.PILOT_QUESTION_IDS)
    cohorts = {name: engine.summarize_rows([r for r in rows if r["question_id"] in ids]) for name, ids in groups.items()}
    for value in cohorts.values():
        for key in tuple(value):
            if key.startswith("independent_"):
                del value[key]
    metrics = {"method": "enterprise_premise_enrichment_v11", "run_fingerprint": fingerprint,
        "cohorts": cohorts, "stage_costs": costs, "origin_counts": dict(Counter(r["origin"] for r in rows)),
        "gate_reasons": dict(Counter(r["v10_enrichment_reason"] for r in rows)), "applied_revisions": 0,
        "notes": ["Primary baseline is all 80 effective v9 answers; original and previous results remain unchanged.",
            "The enrichment guard was developed after v10 and applies uniformly using question and answer text, not IDs or scores.",
            "New requests select only exact observable UNKNOWN answers; no-source cases are included as skips.",
            "Complete recovery has priority over accepted v10 enrichment, which has priority over v9 retention; grades never choose the origin.",
            "This exposed diagnostic cohort is not an unseen holdout. The text guard limits editing scope and does not verify semantic entailment."]}
    manifest = {"identity": identity, "fingerprint": fingerprint, "completed_at_utc": engine.utc_now_iso()}
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        existing = json.loads((destination / "manifest.json").read_text())
        require(existing["fingerprint"] == fingerprint, "Use a new final directory for a different input snapshot")
    engine.atomic_write_jsonl(destination / "candidate_results.jsonl", rows)
    engine.atomic_write_json(destination / "cohort_metrics.json", metrics)
    engine.atomic_write_json(destination / "manifest.json", manifest)
    print(json.dumps({"cohorts": {k: cohorts[k] for k in ("all_selected", "all_abs", "normal_controls")}},
                     ensure_ascii=False, indent=2), flush=True)
    return metrics


def run_review(*, dry_run=False):
    global _bound
    source = ROOT / "runs" / SOURCE_NAME
    v10 = ROOT / "runs" / V10_NAME
    recovery_dir, destination = ROOT / "runs" / RECOVERY_NAME, ROOT / "runs" / OUTPUT_NAME
    with snapshot._locked_snapshot(v10) as bound, _output_lock(destination, dry_run):
        validated = snapshot.prepare_confirmation(v10, generation=bound)
        _bound = bound
        try:
            records = {r["question_id"]: r for r in engine.load_rows(source / "per_question.jsonl")}
            prompts = {r["question_id"]: r for r in engine.load_rows(source / "prompt_rows.jsonl")}
            prior_outputs = bound.previous_outputs
            ids = [qid for qid in selection.PILOT_QUESTION_IDS
                   if (prior_outputs[qid]["review"].get("candidate_answer")
                       if prior_outputs[qid]["review"]["status"] == "correction_proposed"
                       else protocol.base.prepare_job(records[qid], prompts[qid])["candidate_final"]).strip().upper() == "UNKNOWN"]
            previous = {r["question_id"]: r for r in engine.load_rows(bound.references[0] / "candidate_results.jsonl")}
            comparisons = {r["question_id"]: r for r in engine.load_rows(v10 / "candidate_results.jsonl")}
            reference_identity = {"files": validated["snapshot"], "observable_unknown_ids": ids,
                "method_sha256": {name: engine.file_sha256(ROOT / name) for name in engine.METHOD_FILES},
                "priority": ["valid_v11_recovery", "accepted_v10_enrichment", "v9_retained"]}
            protocol.REFERENCE_SHA256 = engine.payload_sha256(reference_identity)
            print(json.dumps({"method": "enterprise_premise_enrichment_v11", "selected_unknown": len(ids),
                "selection_uses_gold_or_grades": False, "reference_fingerprint": protocol.REFERENCE_SHA256,
                "baseline": "effective_v9", "other_answers_subject_only_to_uniform_enrichment_guard": True}, indent=2), flush=True)
            metrics = engine.run_pilot(run_dir=source, output_dir=recovery_dir, dry_run=dry_run,
                                      selection={"observable_v9_unknown": [records[qid] for qid in ids]})
            bound.assert_unchanged()
            snapshot._unchanged(validated["snapshot"])
            if dry_run:
                guarded = combine_rows(previous, comparisons, {}, prompts)
                return {"recovery": metrics, "guarded_before_recovery": engine.summarize_rows(guarded)}
            recovery = {r["question_id"]: r for r in engine.load_rows(recovery_dir / "candidate_results.jsonl")}
            require(set(recovery) == set(ids), "Recovery inventory mismatch")
            recovery_manifest = json.loads((recovery_dir / "pilot_manifest.json").read_text())
            require(recovery_manifest["invocations"][-1].get("outcome") == "complete", "Recovery did not finish")
            require(all(engine.file_sha256(ROOT / name) == h for name, h in recovery_manifest["identity"]["method_sha256"].items()),
                    "Recovery method changed during execution")
            identity = {"method": "enterprise_premise_enrichment_v11", "references": reference_identity,
                "recovery_fingerprint": recovery_manifest["fingerprint"], "recovery_files": {
                    name: engine.file_sha256(recovery_dir / name) for name in
                    ("pilot_manifest.json", "review_outputs.jsonl", "candidate_results.jsonl", "aggregated_metrics.json")}}
            old_costs = json.loads((v10 / "aggregated_metrics.json").read_text())["stage_costs"]
            return materialize(destination, previous, comparisons, recovery, prompts, identity,
                               {**old_costs, "v11_recovery": metrics["transport"]})
        finally:
            _bound = None
            protocol.REFERENCE_SHA256 = None


if __name__ == "__main__":
    if sys.argv[1:] == ["--dry-run"]:
        print(json.dumps(run_review(dry_run=True), ensure_ascii=False, indent=2))
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_review()
    else:
        require(len(sys.argv) == 1, "Use no arguments or --dry-run")
        engine.bootstrap()
