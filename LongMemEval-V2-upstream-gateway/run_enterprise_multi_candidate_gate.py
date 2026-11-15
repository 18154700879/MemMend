#!/usr/bin/env python3
"""Frozen full80 comparison of all complete v5/v6 candidates, without retrieval."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import fcntl
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import enterprise_abs_selection as selection
from evaluation.enterprise_generation_snapshot import MultiGenerationSnapshot
from memory_modules import enterprise_multi_candidate_gate_v10 as protocol
from memory_modules import enterprise_pairwise_gate_v9 as previous_protocol
import run_enterprise_blind_abs as v5
import run_enterprise_facts_abs as v6

_spec = importlib.util.spec_from_file_location("_enterprise_v10_engine", ROOT / "run_enterprise_candidate_gate.py")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.__file__ = str(Path(__file__).resolve())
engine.protocol = protocol
engine.METHOD = protocol.METHOD
engine.READER_SCOPE = "anonymous_multiple_fixed_answers"
engine.CONCURRENCY = 4
engine.MAX_TOKENS = 16384
engine.REQUEST_TIMEOUT_SECONDS = 450
SOURCE_NAME = engine.SOURCE_NAME
OUTPUT_NAME = SOURCE_NAME + "_multi_candidate_gate_v10_abs56_control24_20260918"
REFERENCE_SUFFIXES = ("_pairwise_gate_v9_abs56_control24_20260918",
                      "_facts_reader_v6_abs56_control24_20260918",
                      "_blind_reader_v5_abs56_control24_20260918")
engine.METHOD_FILES = tuple(dict.fromkeys((*engine.METHOD_FILES,
    *v5.engine.METHOD_FILES, *v6.engine.METHOD_FILES,
    "evaluation/enterprise_abs_selection.py", "evaluation/enterprise_generation_snapshot.py",
    "memory_modules/enterprise_multi_candidate_gate_v10.py", "run_enterprise_multi_candidate_gate.py")))
require = engine.require


class BoundReferences:
    """Bind score-cache bytes before generation; read grades only for scoring.

    Priority is fixed v9, then v6, then v5. It does not depend on any grade.
    The generator snapshots still contain only candidate identities and content.
    """
    def __init__(self, generation, references, source):
        self.generation = generation
        self.directory = generation.directory
        self.source = source
        self.references = tuple(Path(p).resolve() for p in references)
        self.file_hashes = dict(generation.file_hashes)
        self.manifests = {}
        self.cache_inputs = {}
        for p in self.references:
            manifest = json.loads((p / "pilot_manifest.json").read_text())
            ident = manifest["identity"]
            require(engine.payload_sha256(ident) == manifest["fingerprint"], "Score reference manifest changed")
            require(manifest["invocations"][-1].get("outcome") == "complete", "Score reference is incomplete")
            require(ident["source_files"] == generation.source_hashes, "Score reference source mismatch")
            require(all(engine.file_sha256(ROOT / n) == h for n, h in ident["method_sha256"].items()),
                    "Score reference method changed")
            self.manifests[p] = manifest
            paths = [p / n for n in ("pilot_manifest.json", "candidate_results.jsonl", "aggregated_metrics.json")]
            paths += sorted((p / "score_checkpoints").glob("*.json"))
            for path in paths:
                require(path.is_file() and not path.is_symlink(), "Invalid score reference path")
                self.file_hashes[str(path.relative_to(self.directory))] = engine.file_sha256(path)
        self.fingerprint = engine.payload_sha256({"generation": generation.fingerprint,
            "score_priority": [str(p) for p in self.references], "files": self.file_hashes})
        previous_outputs = engine.load_rows(self.references[0] / "review_outputs.jsonl")
        require(len(previous_outputs) == len(generation.reviews)
                and {r["question_id"] for r in previous_outputs} == set(generation.reviews),
                "Retained v9 answer inventory differs")
        self.previous_outputs = {r["question_id"]: r for r in previous_outputs}
        self.reviews = {qid: {**review, "retained_review": self.previous_outputs[qid]["review"]}
                        for qid, review in generation.reviews.items()}
        previous_paths = [self.references[0] / "review_outputs.jsonl"]
        previous_paths += sorted((self.references[0] / "review_checkpoints").glob("*/result.json"))
        for path in previous_paths:
            require(path.is_file() and not path.is_symlink(), "Invalid retained answer checkpoint")
            self.file_hashes[str(path.relative_to(self.directory))] = engine.file_sha256(path)
        self.fingerprint = engine.payload_sha256({"generation": generation.fingerprint,
            "score_priority": [str(p) for p in self.references], "files": self.file_hashes})
        self.transport_cost = generation.transport_cost
        self.prior_gate_cost = json.loads((self.references[0] / "aggregated_metrics.json").read_text())["transport"]
        self.report = {**generation.report, "run_fingerprint": self.fingerprint,
            "files_sha256": dict(self.file_hashes), "retained_answer_stage": str(self.references[0]),
            "prior_v9_gate_transport": self.prior_gate_cost,
            "score_reference_priority": [str(p) for p in self.references],
            "score_policy": "Reuse the first exact-answer match in fixed v9/v6/v5 order; never choose a favourable score."}
        self.assert_unchanged()

    def assert_unchanged(self):
        self.generation.assert_unchanged()
        require(all((self.directory / n).is_file() and not (self.directory / n).is_symlink()
                    and engine.file_sha256(self.directory / n) == h for n, h in self.file_hashes.items()),
                "Candidate or score-reference snapshot changed")

    def validate_inputs(self, records, prompts, ids):
        self.generation.validate_inputs(records, prompts, ids)
        previous = self.references[0]
        manifest = self.manifests[previous]
        for qid in ids:
            job = previous_protocol.prepare_job({**records[qid], "_generation_review":
                self.generation.reviews[qid]["members"][protocol.facts.METHOD]}, prompts[qid])
            output = self.previous_outputs[qid]
            saved = json.loads((previous / "review_checkpoints" / qid / "result.json").read_text())
            expected = {"run_fingerprint": manifest["fingerprint"], "question_id": qid,
                        "input_sha256": job["input_sha256"]}
            require(manifest["identity"]["selected_inputs"][qid] == job["input_sha256"]
                    and all(saved.get(k) == v for k, v in expected.items()), "Retained review input mismatch")
            require({k: v for k, v in saved.items() if k not in expected}
                    == {k: v for k, v in output["review"].items() if k not in expected},
                    "Retained review differs from checkpoint")
            if saved["status"] != "correction_proposed":
                continue
            require(saved.get("terminal") is True and saved.get("decision") == "CORRECT"
                    and saved.get("validation", {}).get("valid") is True
                    and saved["validation"].get("candidate_answer") == saved.get("candidate_answer")
                    and saved["validation"].get("input_sha256") == job["input_sha256"],
                    "Retained correction metadata is inconsistent")
            matched = False
            for event in output["attempts"]:
                require(all(event.get(k) == v for k, v in expected.items())
                        and event.get("messages_sha256") == engine.payload_sha256(job["messages"]),
                        "Retained selection message identity mismatch")
                transport = event.get("transport", {})
                if not (event.get("status") == "ok" and event.get("finish_reason") == "stop"
                        and transport.get("complete") is True and transport.get("done_marker") is True):
                    continue
                checked = previous_protocol.validate_assessment(
                    previous_protocol.parse_assessment(event["response_raw"]), job)
                matched |= (checked.get("valid") is True and checked.get("decision") == "CORRECT"
                            and checked.get("candidate_answer") == saved.get("candidate_answer"))
            require(matched, "Retained revision lacks a complete valid v9 selection")

    def exact_score(self, qid, answer, args):
        """Called after all model selections, and never from prepare_job."""
        output_hash = engine.payload_sha256("\\boxed{" + answer + "}")
        for p in self.references:
            ident = self.manifests[p]["identity"]
            settings = ident["settings"]
            for key in ("evaluator_model", "evaluator_reasoning_effort", "evaluator_max_completion_tokens",
                        "evaluator_timeout_seconds"):
                require(settings.get(key) == getattr(args, key), "Judge configuration mismatch")
            require(settings["evaluator_base_url_sha256"] == engine.payload_sha256(args.evaluator_base_url),
                    "Judge endpoint mismatch")
            if p not in self.cache_inputs:
                rows = engine.load_rows(p / "candidate_results.jsonl")
                require(len(rows) == len(self.reviews) and {r["question_id"] for r in rows} == set(self.reviews),
                        "Score reference cohort mismatch")
                self.cache_inputs[p] = {r["question_id"]: r for r in rows}
            row = self.cache_inputs[p][qid]
            if row.get("candidate_answer") != answer or row.get("status") != "correction_proposed":
                continue
            cache_path = p / "score_checkpoints" / f"{qid}.json"
            require(str(cache_path.relative_to(self.directory)) in self.file_hashes,
                    "Selected candidate score was not frozen")
            saved = json.loads(cache_path.read_text())
            require(saved.get("run_fingerprint") == self.manifests[p]["fingerprint"]
                    and saved.get("question_id") == qid and saved.get("output_sha256") == output_hash
                    and type(saved.get("score_bool")) is bool
                    and saved["score_bool"] is row.get("candidate_score"), "Invalid fixed score cache")
            return saved["score_bool"], str(cache_path), self.file_hashes[str(cache_path.relative_to(self.directory))]
        raise ValueError("No frozen score for the exact selected candidate")


async def diagnose_one(job, *, client, args, store):
    base = {"terminal": True, "decision": None, "candidate_answer": None, "candidate_applied": False,
        "semantic_entailment_checked": False, "candidate_answer_visible": True, "scope": engine.READER_SCOPE,
        "generation_status": job["generation_status"], "generation_input_sha256": job["generation_input_sha256"],
        "gate_can_author_answer": False, "provenance_policy": "program_owned_packet_provenance",
        "citation_policy": "no_model_citation_claim", "packet_diagnostics": job["packet_diagnostics"]}
    if job["skip_status"]:
        return {**base, "status": job["skip_status"], "skip_detail": job.get("skip_detail")}
    event = await engine.request_once(job, client=client, args=args, store=store)
    if event["status"] != "ok":
        print(json.dumps({"qid": job["question_id"], "status": event["status"]}), flush=True)
        return {**base, "status": "review_failed", "terminal": False, "failure_status": event["status"]}
    try:
        proposal = protocol.parse_assessment(event["response_raw"])
        validation = protocol.validate_assessment(proposal, job)
    except (ValueError, TypeError, RecursionError):
        proposal = None
        validation = {"valid": False, "errors": ["invalid_multi_selection"], "candidate_answer": None}
    base.update(proposal=proposal, validation=validation)
    if not validation["valid"]:
        return {**base, "status": "invalid_review"}
    decision, answer = validation["decision"], validation.get("candidate_answer")
    require(decision != "CORRECT" or answer in job["gate_candidate_answers"], "Selector authored a new answer")
    return {**base, "status": "correction_proposed" if decision == "CORRECT" else "kept",
        "decision": decision, "candidate_answer": answer, "assessment": validation["normalized_proposal"]}


def score_candidates(jobs, outputs, records, prompts, args, destination, fingerprint, *, verify_inputs=None):
    rows = []
    previous = {r["question_id"]: r for r in engine.load_rows(
        _active_reference.references[0] / "candidate_results.jsonl")}
    require(set(previous) == set(jobs), "Previous score cohort mismatch")
    for qid, job in jobs.items():
        result = outputs[qid]
        retained = previous[qid]
        require(retained["baseline_score"] == engine.correct(records[qid])
                and retained["baseline_answer"] == job["source_original_final"], "Original comparison changed")
        if retained["candidate_score"] is not None:
            require(retained["status"] == "correction_proposed"
                    and retained["candidate_answer"] == job["candidate_final"], "Retained answer-score mismatch")
            prior_score, _, _ = _active_reference.exact_score(qid, job["candidate_final"], args)
            require(prior_score is retained["candidate_score"], "Retained score mismatch")
        else:
            prior_score = retained["baseline_score"]
            require(job["candidate_final"] == job["source_original_final"], "Retained fallback mismatch")
        row = {"question_id": qid, "group": job["group"], "status": result["status"],
            "scope": engine.READER_SCOPE, "candidate_answer_visible": True,
            "generation_status": job["generation_status"], "baseline_answer": job["candidate_final"],
            "baseline_score": prior_score, "original_baseline_score": engine.correct(records[qid]),
            "original_baseline_answer": job["source_original_final"], "candidate_answer": result.get("candidate_answer"),
            "candidate_score": None, "candidate_applied": False, "outcome": "not_proposed"}
        if result["status"] == "correction_proposed":
            answer = result["candidate_answer"]
            require(answer in job["gate_candidate_answers"], "Selected answer is outside fixed pool")
            verify_inputs()
            if answer == job["source_original_final"]:
                score = engine.correct(records[qid])
                origin = str(_active_reference.source / "per_question.jsonl")
                digest = engine.file_sha256(Path(origin))
            else:
                score, origin, digest = _active_reference.exact_score(qid, answer, args)
            saved = {"run_fingerprint": fingerprint, "question_id": qid,
                "output_sha256": engine.payload_sha256("\\boxed{" + answer + "}"), "score_bool": score,
                "reused_from": origin, "reused_from_sha256": digest,
                "policy": "fixed_v9_then_v6_then_v5_exact_answer_cache"}
            path = destination / "score_checkpoints" / f"{qid}.json"
            if path.exists():
                require(json.loads(path.read_text()) == saved, "Resumed score cache differs")
            else:
                _write_json(path, saved)
            row.update(candidate_score=score, score_reused_from=origin,
                outcome=("both_correct" if score else "regressed") if row["baseline_score"] else
                        ("improved" if score else "both_wrong"))
        rows.append(row)
    return rows, 0, sum(r["candidate_score"] is not None for r in rows)


def build_cohorts(destination, metrics):
    rows = engine.load_rows(destination / "candidate_results.jsonl")
    require(len(rows) == 80 and {r["question_id"] for r in rows} == set(selection.PILOT_QUESTION_IDS),
            "Full cohort inventory mismatch")
    groups = {k: tuple(v) for k, v in selection.GROUP_QUESTION_IDS.items()}
    groups.update(all_abs=groups["abs_dev24"] + groups["abs_non_dev24"],
        normal_controls=groups["normal_dev24"] + groups["normal_hash_control"],
        all_selected=selection.PILOT_QUESTION_IDS)
    previous = {r["question_id"]: r for r in engine.load_rows(
        _active_reference.references[0] / "candidate_results.jsonl")}
    def score(row):
        return row["baseline_score"] if row["candidate_score"] is None else row["candidate_score"]
    comparisons = {}
    for name, ids in groups.items():
        chosen = [r for r in rows if r["question_id"] in ids]
        improved = [r["question_id"] for r in chosen if score(r) and not score(previous[r["question_id"]])]
        regressed = [r["question_id"] for r in chosen if not score(r) and score(previous[r["question_id"]])]
        comparisons[name] = {"count": len(chosen), "v9_correct": sum(score(previous[r["question_id"]]) for r in chosen),
            "v10_correct": sum(score(r) for r in chosen), "improved_ids": improved, "regressed_ids": regressed,
            "net_correct_change": len(improved) - len(regressed)}
    report = {"method": protocol.METHOD, "run_fingerprint": metrics["run_fingerprint"],
        "cohorts": {name: engine.summarize_rows([r for r in rows if r["question_id"] in ids]) for name, ids in groups.items()},
        "comparison_to_v9": comparisons, "stage_costs": metrics["stage_costs"],
        "generation_stage": metrics["generation_stage"], "transport": metrics["transport"],
        "original_source_cohort_correct": sum(r["original_baseline_score"] for r in rows),
        "applied_revisions": 0, "notes": metrics["notes"]}
    _write_json(destination / "cohort_metrics.json", report)


_write_json = engine.atomic_write_json
_active_reference = None


def write_json(path, value):
    # The base driver invokes this while holding its output lock. Emit the
    # cohort report in the same critical section, before completing invocation.
    if Path(path).name == "aggregated_metrics.json" and value.get("method") == protocol.METHOD:
        value["stage_costs"]["prior_v9_gate"] = _active_reference.prior_gate_cost
        value["notes"] = [
            "All complete different answers from the two frozen full80 generators are included and exactly deduplicated; grades do not route candidates.",
            "All 80 questions remain in paired denominators; this exposed development cohort is not an unseen holdout.",
            "Only an exact supplied answer may be selected; TIE, malformed or incomplete responses retain the effective v9 answer. Primary paired baseline is 39/80; source-original cohort is separately reported.",
            "Score reuse priority was frozen as v9, v6, v5 for identical question/complete boxed answer/source/Judge configuration. No best-score selection or new Judge calls.",
            "Prior generator costs remain visible separately; selection costs alone do not represent the whole pipeline.",
            "No original answer, score, source, or previous experiment was modified; semantic entailment is not program-verified."]
        _write_json(path, value)
        build_cohorts(Path(path).parent, value)
    else:
        _write_json(path, value)


engine.diagnose_one = diagnose_one
engine.score_candidates = score_candidates
engine.atomic_write_json = write_json


def run_review(*, run_dir=None, output_dir=None, dry_run=False):
    global _active_reference
    source = Path(run_dir or ROOT / "runs" / SOURCE_NAME).resolve()
    destination = Path(output_dir or ROOT / "runs" / OUTPUT_NAME).resolve()
    members = {
        protocol.blind.METHOD: (ROOT / "runs" / (SOURCE_NAME + REFERENCE_SUFFIXES[2]), protocol.blind,
            v5.engine.METHOD_FILES, ("run_enterprise_blind_reader.py", "run_enterprise_blind_abs.py")),
        protocol.facts.METHOD: (ROOT / "runs" / (SOURCE_NAME + REFERENCE_SUFFIXES[1]), protocol.facts,
            v6.engine.METHOD_FILES, ("run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py"))}
    references = [ROOT / "runs" / (SOURCE_NAME + suffix) for suffix in REFERENCE_SUFFIXES]
    for protected in (source, *references):
        require(not destination.is_relative_to(protected) and not protected.is_relative_to(destination),
                "Output must be separate from original and all references")
    records = engine.load_rows(source / "per_question.jsonl")
    prompts = engine.load_rows(source / "prompt_rows.jsonl")
    metadata = selection.validate_source_metadata(records, prompts)
    selected = selection.select_questions(records)
    with ExitStack() as stack:
        generation = stack.enter_context(MultiGenerationSnapshot(members, source))
        # v5/v6 already have shared locks; additionally freeze the v9 scoring reference.
        lock = stack.enter_context((references[0].parent / (references[0].name + ".lock")).open("r"))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        bound = BoundReferences(generation, references, source)
        _active_reference = bound
        try:
            result = engine._run_pilot(run_dir=source, output_dir=destination, dry_run=dry_run,
                                      selection=selected, generation=bound)
            bound.assert_unchanged()
            return {**result, "source_metadata_validation": metadata}
        finally:
            _active_reference = None


if __name__ == "__main__":
    if sys.argv[1:] == ["--dry-run"]:
        run_review(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_review()
    else:
        require(len(sys.argv) == 1, "Use no arguments or --dry-run")
        engine.bootstrap()
