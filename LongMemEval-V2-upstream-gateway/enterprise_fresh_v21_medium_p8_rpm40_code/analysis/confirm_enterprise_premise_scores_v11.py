#!/usr/bin/env python3
"""Confirm all final v11 gains/losses against effective v9, without replacing scores."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, ExitStack
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(ROOT), *(entry for entry in sys.path if entry != str(ROOT))]

from evaluation.harness import make_eval_config, require, score_prediction
from evaluation.prompt_checkpoints import atomic_write_json, file_sha256, payload_sha256
from evaluation.replay_reader import reader_args
from evaluation.enterprise_generation_snapshot import GenerationSnapshot
from analysis import confirm_enterprise_multi_candidate_scores as v10
import run_enterprise_premise_enrichment_v11 as runner

SOURCE_NAME = runner.SOURCE_NAME
RUN_NAME = runner.OUTPUT_NAME
OUTPUT_NAME = "enterprise_premise_enrichment_v11_abs80_score_confirmation_20260918"
METHOD = "paired_premise_enrichment_original_judge_confirmation_v11"
scoring_inputs = v10.scoring_inputs
_read, _rows, _unchanged, _outcome = v10._read, v10._rows, v10._unchanged, v10._outcome


def _final_manifest(run, snapshot):
    manifest = _read(run / "manifest.json", snapshot)
    identity = manifest.get("identity")
    require(isinstance(identity, dict) and payload_sha256(identity) == manifest.get("fingerprint"),
            "Final v11 manifest fingerprint mismatch")
    require(identity.get("method") == "enterprise_premise_enrichment_v11"
            and manifest.get("completed_at_utc"), "Final v11 has not completed")
    references = identity.get("references", {})
    require(isinstance(references.get("files"), dict)
            and isinstance(references.get("method_sha256"), dict), "Missing v11 reference identity")
    require(references.get("priority") == ["valid_v11_recovery", "accepted_v10_enrichment", "v9_retained"],
            "v11 answer priority changed")
    return manifest


def _v10_directory(manifest):
    found = []
    for filename, digest in manifest["identity"]["references"]["files"].items():
        path = Path(filename)
        if path.name != "pilot_manifest.json":
            continue
        require(path.is_absolute() and path.is_file() and not path.is_symlink()
                and file_sha256(path) == digest, "Bound reference manifest hash mismatch")
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("identity", {}).get("method") == v10.protocol.METHOD:
            found.append(path.parent)
    require(len(found) == 1, "Expected one frozen v10 reference")
    return found[0]


def _private_recovery_protocol(reference_fingerprint):
    # Its relative import resolves in memory_modules, while REFERENCE_SHA256 is
    # isolated from the frozen launcher's live module and other confirmations.
    spec = importlib.util.spec_from_file_location("memory_modules._confirmation_recovery_v11",
        ROOT / "memory_modules/enterprise_unknown_reader_v11.py")
    require(spec is not None and spec.loader is not None, "Missing recovery protocol")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.REFERENCE_SHA256 = reference_fingerprint
    return module


@contextmanager
def _locked_snapshot(run, recovery_dir=None):
    with ExitStack() as stack:
        v10._shared_lock(stack, run)
        manifest = _final_manifest(run, {})
        comparison_dir = _v10_directory(manifest)
        bound = stack.enter_context(v10._locked_snapshot(comparison_dir))
        recovery = Path(recovery_dir or run.parent / runner.RECOVERY_NAME).expanduser().resolve()
        require(recovery not in {run, comparison_dir, *bound.references}, "Recovery must be a distinct run")
        v10._shared_lock(stack, recovery)
        protocol = _private_recovery_protocol(payload_sha256(manifest["identity"]["references"]))
        completed = stack.enter_context(GenerationSnapshot(recovery, bound.source, protocol=protocol,
            required_method_files=runner.engine.METHOD_FILES,
            allowed_launchers=("run_enterprise_premise_enrichment_v11.py",)))
        yield SimpleNamespace(run=run, v10_dir=comparison_dir, v10_bound=bound,
                              recovery_dir=recovery, recovery=completed, protocol=protocol)


def _judge_config(saved_args, identity):
    args = reader_args(saved_args)
    args.evaluator_timeout_seconds = min(args.evaluator_timeout_seconds,
        identity["runtime_policy"]["request_timeout_seconds"])
    config = make_eval_config(args)
    for key, value in config.items():
        expected = identity["settings"].get(key + "_sha256") if key == "evaluator_base_url" else identity["settings"].get(key)
        actual = payload_sha256(value) if key == "evaluator_base_url" else value
        require(actual == expected, f"Recovery Judge configuration mismatch: {key}")
    return args, config


def prepare_confirmation(run_dir=None, *, recovery_dir=None, generation=None):
    run = Path(run_dir or ROOT / "runs" / RUN_NAME).expanduser().resolve()
    if generation is None:
        with _locked_snapshot(run, recovery_dir) as bound:
            return prepare_confirmation(run, generation=bound)
    bound = generation
    require(bound.run == run, "Confirmation run binding mismatch")
    snapshot = {}
    manifest = _final_manifest(run, snapshot)
    identity, fingerprint = manifest["identity"], manifest["fingerprint"]
    comparison = v10.prepare_confirmation(bound.v10_dir, generation=bound.v10_bound)
    references = identity["references"]
    require(references["files"] == comparison["snapshot"], "v11/v10 reference snapshot mismatch")
    snapshot.update(comparison["snapshot"])
    hashes = references["method_sha256"]
    require(set(runner.engine.METHOD_FILES).issubset(hashes), "Missing frozen v11 method hashes")
    for name, digest in hashes.items():
        path = ROOT / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts
                and path.is_file() and not path.is_symlink() and file_sha256(path) == digest,
                f"Frozen v11 method hash mismatch: {name}")
        snapshot[str(path.resolve())] = digest
    expected_recovery_files = {"pilot_manifest.json", "review_outputs.jsonl", "candidate_results.jsonl", "aggregated_metrics.json"}
    require(set(identity.get("recovery_files", {})) == expected_recovery_files,
            "Unexpected recovery file inventory")
    for name, digest in identity["recovery_files"].items():
        path = bound.recovery_dir / name
        require(path.is_file() and not path.is_symlink() and file_sha256(path) == digest,
                f"Recovery hash mismatch: {name}")
        snapshot[str(path)] = digest
    require(identity.get("recovery_fingerprint") == bound.recovery.fingerprint,
            "Recovery fingerprint mismatch")
    source = bound.v10_bound.source
    require(not run.is_relative_to(source) and not source.is_relative_to(run), "Final and source directories overlap")
    records = _rows(source / "per_question.jsonl", snapshot)
    prompts = _rows(source / "prompt_rows.jsonl", snapshot)
    saved_args = _read(source / "run_args.json", snapshot)
    previous = _rows(bound.v10_bound.references[0] / "candidate_results.jsonl", snapshot)
    comparisons = _rows(bound.v10_dir / "candidate_results.jsonl", snapshot)
    recovery = _rows(bound.recovery_dir / "candidate_results.jsonl", snapshot)
    final = _rows(run / "candidate_results.jsonl", snapshot)
    metrics = _read(run / "cohort_metrics.json", snapshot)
    require(set(final) == set(previous) == set(comparisons), "Final v11 cohort inventory mismatch")
    require(metrics.get("method") == identity["method"] and metrics.get("run_fingerprint") == fingerprint,
            "Final v11 metrics fingerprint mismatch")
    baselines = {qid: row["candidate_answer"] if row["status"] == "correction_proposed" else row["baseline_answer"]
                 for qid, row in previous.items()}
    unknown = {qid for qid, answer in baselines.items() if answer.strip().upper() == "UNKNOWN"}
    ids = references.get("observable_unknown_ids")
    require(isinstance(ids, list) and len(ids) == len(set(ids)) and set(ids) == unknown
            and set(recovery) == unknown and set(bound.recovery.reviews) == unknown,
            "Observable UNKNOWN recovery selection mismatch")
    require(bound.recovery.identity["groups"] == {"observable_v9_unknown": ids},
            "Recovery group identity mismatch")
    bound.recovery.validate_inputs(records, prompts, ids)
    snapshot.update({str(bound.recovery_dir / name): digest for name, digest in bound.recovery.file_hashes.items()})
    args, config = _judge_config(saved_args, bound.recovery.identity)
    require(config == comparison["judge_config"], "Recovery and original Judge configurations differ")
    recovery_provenance = {}
    for qid, row in recovery.items():
        review = bound.recovery.reviews[qid]
        job = bound.protocol.prepare_job(records[qid], prompts[qid])
        require(row.get("status") == review.get("status")
                and row.get("candidate_answer") == review.get("candidate_answer")
                and row.get("candidate_applied") is False
                and row.get("baseline_answer") == job["candidate_final"]
                and row.get("baseline_score") is runner.engine.correct(records[qid]),
                f"Recovery candidate/review mismatch: {qid}")
        if row["status"] != "correction_proposed":
            require(row.get("candidate_score") is None and row.get("outcome") in {"not_proposed", "unchanged_proposal"},
                    f"Non-proposal recovery has a grade: {qid}")
            continue
        answer = row["candidate_answer"]
        allowed, _ = runner.accept_revision(prompts[qid]["question_text"], baselines[qid], answer)
        require(allowed and type(row.get("candidate_score")) is bool, f"Recovery answer violates guard: {qid}")
        cache_path = bound.recovery_dir / "score_checkpoints" / (qid + ".json")
        cache = _read(cache_path, snapshot)
        expected = {"run_fingerprint": bound.recovery.fingerprint, "question_id": qid,
            "output_sha256": payload_sha256("\\boxed{" + answer + "}"), "score_bool": row["candidate_score"]}
        try:
            prior_score, origin, digest = bound.v10_bound.exact_score(qid, answer, args)
        except ValueError as exc:
            if str(exc) != "No frozen score for the exact selected candidate":
                raise
            origin = str(cache_path)
        else:
            require(row["candidate_score"] is prior_score, f"Recovery reused grade mismatch: {qid}")
            expected.update(reused_from=origin, reused_from_sha256=digest)
        require(cache == expected, f"Recovery score cache provenance mismatch: {qid}")
        require(row.get("outcome") == _outcome(row["baseline_score"], row["candidate_score"]),
                f"Recovery outcome mismatch: {qid}")
        recovery_provenance[qid] = origin
    # This recomputes every guard result and both priority levels from text. A
    # favourable grade cannot override a complete recovery or a rejected guard.
    expected_rows = runner.combine_rows(previous, comparisons, recovery, prompts)
    require({row["question_id"]: row for row in expected_rows} == final,
            "Final v11 rows differ from the uniform guard and fixed priority rule")
    summary = runner.engine.summarize_rows(expected_rows)
    for name in tuple(summary):
        if name.startswith("independent_"):
            del summary[name]
    require(metrics.get("cohorts", {}).get("all_selected") == summary,
            "Final all-selected cohort metrics mismatch")
    require(metrics.get("origin_counts") == dict(Counter(r["origin"] for r in expected_rows))
            and metrics.get("gate_reasons") == dict(Counter(r["v10_enrichment_reason"] for r in expected_rows)),
            "Final origin/guard metrics mismatch")
    changed = []
    for qid, row in final.items():
        if row["outcome"] not in {"improved", "regressed"}:
            continue
        prior = previous[qid]
        baseline_from_source = prior.get("candidate_score") is None
        source_correct = runner.engine.correct(records[qid])
        if baseline_from_source:
            baseline_origin = str(source / "per_question.jsonl")
        else:
            prior_score, baseline_origin, _ = bound.v10_bound.exact_score(qid, row["baseline_answer"], args)
            require(prior_score is row["baseline_score"], f"Final effective v9 grade mismatch: {qid}")
        if row["origin"] == "v11_recovery":
            candidate_origin = recovery_provenance[qid]
        else:
            require(row["origin"] == "v10_enrichment", "Unknown final candidate origin")
            candidate_origin = comparisons[qid]["score_reused_from"]
        inputs = scoring_inputs(records[qid], prompts[qid], row["candidate_answer"],
            baseline_answer=row["baseline_answer"], baseline_from_source=baseline_from_source)
        changed.append({"question_id": qid, "initial_outcome": row["outcome"],
            "initial_baseline_correct": row["baseline_score"], "source_original_correct": source_correct,
            "source_baseline_score_bool": records[qid]["score_bool"],
            "source_baseline_is_unknown": records[qid]["is_unknown"],
            "initial_candidate_grade": row["candidate_score"], "baseline_answer": row["baseline_answer"],
            "candidate_answer": row["candidate_answer"], "baseline_from_source": baseline_from_source,
            "baseline_origin": "source_original" if baseline_from_source else "v9_fixed_candidate",
            "baseline_score_reference": baseline_origin, "candidate_score_reference": candidate_origin,
            "origin": row["origin"], "v10_enrichment_reason": row["v10_enrichment_reason"], "inputs": inputs})
    changed.sort(key=lambda row: row["question_id"])
    bound.v10_bound.assert_unchanged()
    bound.recovery.assert_unchanged()
    _unchanged(snapshot)
    return {"run_dir": run, "source_dir": source, "run_fingerprint": fingerprint,
        "generation_dir": bound.v10_bound.directory, "generation_fingerprint": payload_sha256(references),
        "reference_dirs": (bound.v10_dir, *bound.v10_bound.references, bound.recovery_dir),
        "snapshot": snapshot, "judge_config": config, "public_judge_config": comparison["public_judge_config"],
        "cases": changed, "source_cohort_questions": len(final),
        "effective_v9_baseline_correct": summary["baseline_correct"],
        "source_original_cohort_correct": sum(runner.engine.correct(records[qid]) for qid in final)}


def _write_confirmation(path, value):
    if Path(path).name == "confirmation.json" and value.get("method") == METHOD:
        value["confirmation_cost"]["scope"] = "Independent confirmation only; historical generation, gates and recovery excluded."
        value["notes"] = [
            "All initially improved/regressed final v11 cases relative to effective v9 are confirmed; this selected audit is not a fresh full-cohort estimate.",
            "The final v11 result, recovery and v10/v9/v6/v5 runs remain under shared locks. Every bound source/method/reference hash, complete fixed answer and score-cache provenance is validated.",
            "Every final row is recomputed with the frozen uniform text guard and priority: complete v11 recovery, accepted v10 enrichment, retained v9. Grades do not select the branch.",
            "Source-fallback baselines retain original raw/parsed/UNKNOWN fields. A v9 correction and every candidate use their complete boxed fixed answer.",
            "The original evaluator and saved metadata are unchanged. Independent confirmation caches preserve all disagreements and never replace initial scores or select the better grade.",
            "Completed side scores are reused on restart; failed scoring calls may be retried with their invocation costs retained. Judge SDK retry policy is unchanged.",
            "The text guard constrains editing scope; it does not verify semantic entailment or correctness."]
    atomic_write_json(path, value)


def _confirmation_runtime():
    # Reuse the tested independent-cache implementation in a private namespace.
    # No global in the frozen v10 confirmation or v11 runner is changed.
    spec = importlib.util.spec_from_file_location("_premise_confirmation_runtime", Path(v10.__file__).resolve())
    require(spec is not None and spec.loader is not None, "Missing confirmation runtime")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.__file__ = str(Path(__file__).resolve())
    module.METHOD, module.RUN_NAME, module.OUTPUT_NAME = METHOD, RUN_NAME, OUTPUT_NAME
    module.prepare_confirmation = prepare_confirmation
    module.score_prediction = lambda row, config: score_prediction(row, config)
    module.atomic_write_json = _write_confirmation
    return module


def run_confirmation(*, run_dir=None, output_dir=None, dry_run=False, recovery_dir=None):
    run = Path(run_dir or ROOT / "runs" / RUN_NAME).expanduser().resolve()
    with _locked_snapshot(run, recovery_dir) as generation:
        return _confirmation_runtime()._run_confirmation_locked(run_dir=run, output_dir=output_dir,
            dry_run=dry_run, generation=generation)


def bootstrap():
    spec = importlib.util.spec_from_file_location("_premise_confirmation_bootstrap",
        ROOT / "run_enterprise_premise_enrichment_v11.py")
    require(spec is not None and spec.loader is not None, "Missing original bootstrap driver")
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    private.engine.__file__ = str(Path(__file__).resolve())
    private.engine.bootstrap()


def main():
    if sys.argv[1:] == ["--self-test"]:
        import unittest
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(
            "tests.test_enterprise_premise_score_confirmation_v11"))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if sys.argv[1:] == ["--dry-run"]:
        run_confirmation(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_confirmation()
    else:
        require(len(sys.argv) == 1, "Run without arguments, or use --dry-run / --self-test")
        prepare_confirmation()
        bootstrap()


if __name__ == "__main__":
    main()
