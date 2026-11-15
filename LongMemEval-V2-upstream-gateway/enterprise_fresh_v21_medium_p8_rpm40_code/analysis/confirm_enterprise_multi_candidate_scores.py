#!/usr/bin/env python3
"""Independently confirm every v10 gain/loss against its effective v9 answer.

The four completed runs stay locked and unchanged. No-argument execution uses
the frozen launcher's credential bootstrap; --dry-run and --self-test are offline.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, ExitStack
import copy
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(ROOT), *(entry for entry in sys.path if entry != str(ROOT))]

from evaluation.harness import make_eval_config, require, score_prediction, utc_now_iso
from evaluation.prompt_checkpoints import atomic_write_json, file_sha256, payload_sha256
from evaluation.qa_eval_metrics import extract_boxed_answer, is_unknown
from evaluation.replay_reader import _check_saved_run, load_rows, reader_args
from evaluation.enterprise_generation_snapshot import MultiGenerationSnapshot
import run_enterprise_multi_candidate_gate as runner

protocol = runner.protocol
SOURCE_NAME = runner.SOURCE_NAME
RUN_NAME = runner.OUTPUT_NAME
OUTPUT_NAME = "enterprise_multi_candidate_v10_abs80_score_confirmation_20260918"
METHOD = "paired_multi_candidate_original_judge_confirmation_v10"


def _read(path, snapshot):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing or linked confirmation input: {path.name}")
    digest = file_sha256(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(file_sha256(path) == digest, f"Input changed while reading: {path.name}")
    snapshot[str(path.resolve())] = digest
    return value


def _rows(path, snapshot):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing or linked confirmation input: {path.name}")
    digest = file_sha256(path)
    values = load_rows(path)
    require(file_sha256(path) == digest, f"Input changed while reading: {path.name}")
    result = {row["question_id"]: row for row in values}
    require(len(result) == len(values), "Duplicate confirmation question rows")
    snapshot[str(path.resolve())] = digest
    return result


def _unchanged(snapshot):
    require(all(Path(path).is_file() and not Path(path).is_symlink()
                and file_sha256(Path(path)) == digest for path, digest in snapshot.items()),
            "Confirmation inputs changed")


def _outcome(baseline, candidate):
    return ("both_correct" if candidate else "regressed") if baseline else (
        "improved" if candidate else "both_wrong")


def _complete_manifest(manifest, method):
    require(isinstance(manifest, dict) and isinstance(manifest.get("identity"), dict)
            and payload_sha256(manifest["identity"]) == manifest.get("fingerprint"),
            "Run manifest fingerprint mismatch")
    require(manifest["identity"].get("method") == method, "Unexpected frozen method")
    invocations = manifest.get("invocations") or []
    require(invocations and invocations[-1].get("outcome") == "complete"
            and invocations[-1].get("completed_at_utc") and not invocations[-1].get("interrupted_at_utc"),
            "Source invocation has not completed")


def scoring_inputs(record, prompt, answer, *, baseline_answer=None, baseline_from_source=True):
    """Preserve source fallback fields; use boxed text for an effective v9 edit."""
    required = ("eval_name", "eval_function", "answer_gold")
    require(all(key in prompt for key in required), "Missing original evaluation metadata")
    meta = {key: copy.deepcopy(prompt[key]) for key in (*required, "question_item") if key in prompt}

    def boxed(value):
        require(isinstance(value, str) and value.strip(), "Missing fixed scoring answer")
        text = "\\boxed{" + value + "}"
        parsed = extract_boxed_answer(text)
        require(parsed == value, "Boxed answer does not match its saved scoring text")
        return {**copy.deepcopy(meta), "response_raw": text,
                "response_parsed_boxed": parsed, "is_unknown": is_unknown(value)}

    if baseline_from_source:
        require(isinstance(record.get("response_raw"), str)
                and isinstance(record.get("response_parsed_boxed"), str)
                and type(record.get("is_unknown")) is bool, "Invalid original scoring fields")
        baseline = {**copy.deepcopy(meta), **{key: record[key] for key in
            ("response_raw", "response_parsed_boxed", "is_unknown")}}
    else:
        baseline = boxed(baseline_answer)
        require(not baseline["is_unknown"], "A fixed v9 correction cannot be UNKNOWN")
    return {"baseline": baseline, "candidate": boxed(answer)}


def _reference_inventory(run):
    """Discover references only through the exact manifests bound by v10."""
    manifest = _read(run / "pilot_manifest.json", {})
    _complete_manifest(manifest, protocol.METHOD)
    binding = manifest["identity"].get("generation_inputs", {})
    require(isinstance(binding.get("run_dir"), str) and isinstance(binding.get("files_sha256"), dict),
            "Missing fixed multi-generation binding")
    directory = Path(binding["run_dir"]).expanduser().resolve()
    references = {}
    for relative, digest in binding["files_sha256"].items():
        name = Path(relative)
        require(not name.is_absolute() and ".." not in name.parts, "Invalid bound reference path")
        if name.name != "pilot_manifest.json":
            continue
        require(len(name.parts) == 2, "Generation reference is not a sibling run")
        path = directory / name
        require(path.is_file() and not path.is_symlink() and file_sha256(path) == digest,
                "Bound reference manifest hash mismatch")
        value = _read(path, {})
        method = value.get("identity", {}).get("method")
        require(method not in references, "Duplicate bound reference method")
        _complete_manifest(value, method)
        references[method] = path.parent
    expected = {protocol.blind.METHOD, protocol.facts.METHOD, runner.previous_protocol.METHOD}
    require(set(references) == expected, "Expected exactly the frozen v5/v6/v9 references")
    return manifest, references


def _shared_lock(stack, run):
    path = run.parent / (run.name + ".lock")
    require(path.is_file() and not path.is_symlink(), "Missing original run lock")
    lock = stack.enter_context(path.open("r"))
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Original run is active; wait for it to finish") from exc


@contextmanager
def _locked_snapshot(run):
    with ExitStack() as stack:
        _shared_lock(stack, run)
        manifest, refs = _reference_inventory(run)
        source = Path(manifest["source_run_dir"]).expanduser().resolve()
        # Acquire all four existing locks before constructing snapshots. The
        # generic snapshots also hold their generator locks for their lifetime.
        for path in sorted(refs.values()):
            _shared_lock(stack, path)
        members = {
            protocol.blind.METHOD: (refs[protocol.blind.METHOD], protocol.blind,
                runner.v5.engine.METHOD_FILES, ("run_enterprise_blind_reader.py", "run_enterprise_blind_abs.py")),
            protocol.facts.METHOD: (refs[protocol.facts.METHOD], protocol.facts,
                runner.v6.engine.METHOD_FILES, ("run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py")),
        }
        generation = stack.enter_context(MultiGenerationSnapshot(members, source))
        bound = runner.BoundReferences(generation,
            [refs[runner.previous_protocol.METHOD], refs[protocol.facts.METHOD], refs[protocol.blind.METHOD]], source)
        yield bound


def prepare_confirmation(run_dir=None, *, generation=None):
    run = Path(run_dir or ROOT / "runs" / RUN_NAME).expanduser().resolve()
    if generation is None:
        with _locked_snapshot(run) as bound:
            return prepare_confirmation(run, generation=bound)
    snapshot = {}
    manifest = _read(run / "pilot_manifest.json", snapshot)
    _complete_manifest(manifest, protocol.METHOD)
    identity, fingerprint = manifest["identity"], manifest["fingerprint"]
    source = Path(manifest["source_run_dir"]).expanduser().resolve()
    require(not source.is_relative_to(run) and not run.is_relative_to(source),
            "Source and v10 output must be separate directories")
    require(set(identity.get("source_files", {})) == {"per_question.jsonl", "prompt_rows.jsonl", "run_args.json"},
            "Unexpected source file inventory")
    for name, digest in identity["source_files"].items():
        require((source / name).is_file() and file_sha256(source / name) == digest,
                f"Source hash mismatch: {name}")
    records = _rows(source / "per_question.jsonl", snapshot)
    prompts = _rows(source / "prompt_rows.jsonl", snapshot)
    saved_args = _read(source / "run_args.json", snapshot)
    require(all(snapshot[str(source / name)] == digest for name, digest in identity["source_files"].items()),
            "Source hash changed between verification and reading")
    _check_saved_run(list(records.values()), list(prompts.values()))
    method_hashes = identity.get("method_sha256", {})
    require(isinstance(method_hashes, dict) and set(runner.engine.METHOD_FILES).issubset(method_hashes),
            "Missing frozen method hashes")
    require(identity.get("launcher_sha256") == file_sha256(ROOT / "run_enterprise_multi_candidate_gate.py"),
            "Frozen v10 launcher hash mismatch")
    for hashes in (method_hashes, *(m["identity"]["method_sha256"] for m in generation.manifests.values())):
        for name, digest in hashes.items():
            path = ROOT / name
            require(not Path(name).is_absolute() and ".." not in Path(name).parts
                    and path.is_file() and not path.is_symlink() and file_sha256(path) == digest,
                    f"Frozen method hash mismatch: {name}")
            snapshot[str(path.resolve())] = digest
    args = reader_args(saved_args)
    args.evaluator_timeout_seconds = min(args.evaluator_timeout_seconds,
        identity["runtime_policy"]["request_timeout_seconds"])
    config = make_eval_config(args)
    for key, value in config.items():
        expected = identity["settings"].get(key + "_sha256") if key == "evaluator_base_url" else identity["settings"].get(key)
        actual = payload_sha256(value) if key == "evaluator_base_url" else value
        require(actual == expected, f"Original Judge configuration mismatch: {key}")
    public_config = {key: value for key, value in config.items() if key != "evaluator_base_url"}
    public_config["evaluator_base_url_sha256"] = payload_sha256(config["evaluator_base_url"])
    binding = identity.get("generation_inputs", {})
    require(Path(binding.get("run_dir", "")).expanduser().resolve() == generation.directory
            and binding.get("run_fingerprint") == generation.fingerprint
            and binding.get("files_sha256") == generation.file_hashes,
            "Gate multi-generation/reference binding mismatch")
    require(generation.source == source and generation.generation.source_hashes == identity["source_files"],
            "Generation and gate original sources differ")
    selected = identity["selected_inputs"]
    group_ids = [qid for ids in identity["groups"].values() for qid in ids]
    require(len(group_ids) == len(set(group_ids)) and set(group_ids) == set(selected),
            "Gate group inventory mismatch")
    generation.validate_inputs(records, prompts, selected)
    snapshot.update({str(generation.directory / name): digest for name, digest in generation.file_hashes.items()})
    candidates = _rows(run / "candidate_results.jsonl", snapshot)
    outputs = _rows(run / "review_outputs.jsonl", snapshot)
    previous = _rows(generation.references[0] / "candidate_results.jsonl", snapshot)
    metrics = _read(run / "aggregated_metrics.json", snapshot)
    require(metrics.get("method") == protocol.METHOD and metrics.get("run_fingerprint") == fingerprint,
            "Metrics fingerprint mismatch")
    require(set(candidates) == set(outputs) == set(previous) == set(selected) and set(selected).issubset(records),
            "Candidate/review/reference selection mismatch")
    changed = []
    effective_correct = 0
    for qid, row in candidates.items():
        source_row, review, prior = records[qid], outputs[qid]["review"], previous[qid]
        require(type(source_row.get("score_bool")) is bool and type(source_row.get("is_unknown")) is bool,
                "Original score fields must be boolean")
        original_correct = runner.engine.correct(source_row)
        job = protocol.prepare_job({**source_row, "_generation_review": generation.reviews[qid]}, prompts[qid])
        require(job["input_sha256"] == selected[qid] and job["candidate_final"] == row["baseline_answer"],
                f"Source comparison identity mismatch: {qid}")
        require(prior["baseline_answer"] == job["source_original_final"]
                and prior["baseline_score"] is original_correct, f"v9 original baseline mismatch: {qid}")
        baseline_from_source = prior.get("candidate_score") is None
        if baseline_from_source:
            require(prior["status"] != "correction_proposed"
                    and job["candidate_final"] == job["source_original_final"], f"v9 retained source mismatch: {qid}")
            old_correct = original_correct
            baseline_provenance = str(source / "per_question.jsonl")
        else:
            require(prior["status"] == "correction_proposed" and type(prior["candidate_score"]) is bool
                    and prior["candidate_answer"] == job["candidate_final"], f"v9 retained correction mismatch: {qid}")
            old_correct, baseline_provenance, _ = generation.exact_score(qid, job["candidate_final"], args)
            require(old_correct is prior["candidate_score"]
                    and Path(baseline_provenance).parent.parent == generation.references[0],
                    f"v9 retained grade mismatch: {qid}")
        effective_correct += old_correct
        require(row.get("baseline_score") is old_correct
                and row.get("original_baseline_score") is original_correct
                and row.get("original_baseline_answer") == job["source_original_final"],
                f"Effective baseline score mismatch: {qid}")
        require(row.get("status") == review.get("status")
                and row.get("candidate_answer") == review.get("candidate_answer")
                and row.get("candidate_applied") is False, f"Candidate/review mismatch: {qid}")
        saved_review = _read(run / "review_checkpoints" / qid / "result.json", snapshot)
        expected = {"run_fingerprint": fingerprint, "question_id": qid, "input_sha256": selected[qid]}
        require(all(saved_review.get(key) == value for key, value in expected.items())
                and all(key not in review or review[key] == value for key, value in expected.items())
                and {key: value for key, value in saved_review.items() if key not in expected}
                    == {key: value for key, value in review.items() if key not in expected},
                f"Candidate review checkpoint mismatch: {qid}")
        complete_choices = []
        for event in outputs[qid]["attempts"]:
            require(all(event.get(key) == value for key, value in expected.items())
                    and event.get("messages_sha256") == payload_sha256(job["messages"]),
                    f"Gate request identity mismatch: {qid}")
            transport = event.get("transport", {})
            if not (event.get("status") == "ok" and event.get("finish_reason") == "stop"
                    and transport.get("complete") is True and transport.get("done_marker") is True
                    and transport.get("finish_reason") == "stop"):
                continue
            try:
                checked = protocol.validate_assessment(protocol.parse_assessment(event.get("response_raw")), job)
                if checked.get("valid") is True:
                    complete_choices.append(checked)
            except (ValueError, TypeError, RecursionError):
                continue
        if row["status"] in {"correction_proposed", "kept"}:
            decision = "CORRECT" if row["status"] == "correction_proposed" else "KEEP"
            require(saved_review.get("terminal") is True and saved_review.get("decision") == decision
                    and saved_review.get("validation", {}).get("valid") is True
                    and saved_review["validation"].get("input_sha256") == selected[qid]
                    and saved_review["validation"].get("candidate_answer") == row.get("candidate_answer"),
                    f"Invalid gate selection metadata: {qid}")
            require(any(c["decision"] == decision and c.get("candidate_answer") == row.get("candidate_answer")
                        for c in complete_choices), f"Gate answer lacks a complete fixed-pool selection: {qid}")
        if row["status"] != "correction_proposed":
            require(row.get("candidate_score") is None and row.get("outcome") == "not_proposed",
                    f"Non-proposal has a candidate score: {qid}")
            continue
        answer = row["candidate_answer"]
        require(job["generation_status"] == "correction_proposed" and answer in job["gate_candidate_answers"],
                f"Gate candidate is outside the fixed answer pool: {qid}")
        inputs = scoring_inputs(source_row, prompts[qid], answer,
            baseline_answer=job["candidate_final"], baseline_from_source=baseline_from_source)
        if answer == job["source_original_final"]:
            expected_score, origin, digest = original_correct, str(source / "per_question.jsonl"), identity["source_files"]["per_question.jsonl"]
        else:
            expected_score, origin, digest = generation.exact_score(qid, answer, args)
        require(row.get("candidate_score") is expected_score and row.get("score_reused_from") == origin
                and row.get("outcome") == _outcome(old_correct, expected_score),
                f"Candidate fixed score provenance/outcome mismatch: {qid}")
        checkpoint = _read(run / "score_checkpoints" / (qid + ".json"), snapshot)
        expected_checkpoint = {"run_fingerprint": fingerprint, "question_id": qid,
            "output_sha256": payload_sha256(inputs["candidate"]["response_raw"]), "score_bool": expected_score,
            "reused_from": origin, "reused_from_sha256": digest, "policy": "fixed_v9_then_v6_then_v5_exact_answer_cache"}
        require(checkpoint == expected_checkpoint, f"Candidate score cache reference mismatch: {qid}")
        if row["outcome"] in {"improved", "regressed"}:
            changed.append({"question_id": qid, "initial_outcome": row["outcome"],
                "initial_baseline_correct": old_correct, "source_original_correct": original_correct,
                "source_baseline_score_bool": source_row["score_bool"],
                "source_baseline_is_unknown": source_row["is_unknown"],
                "initial_candidate_grade": expected_score, "baseline_answer": job["candidate_final"],
                "candidate_answer": answer, "baseline_from_source": baseline_from_source,
                "baseline_origin": "source_original" if baseline_from_source else "v9_fixed_candidate",
                "baseline_score_reference": baseline_provenance, "candidate_score_reference": origin,
                "inputs": inputs})
    changed.sort(key=lambda row: row["question_id"])
    require(metrics["pilot"]["baseline_correct"] == effective_correct, "Effective v9 baseline metrics mismatch")
    for outcome, field in (("improved", "improved_ids"), ("regressed", "regressed_ids")):
        expected = sorted(row["question_id"] for row in changed if row["initial_outcome"] == outcome)
        require(sorted(metrics["pilot"][field]) == expected and metrics["pilot"][outcome] == len(expected),
                "Changed-case metrics do not match candidate results")
    generation.assert_unchanged()
    _unchanged(snapshot)
    return {"run_dir": run, "source_dir": source, "run_fingerprint": fingerprint,
        "generation_dir": generation.directory, "generation_fingerprint": generation.fingerprint,
        "reference_dirs": tuple(generation.references), "snapshot": snapshot,
        "judge_config": config, "public_judge_config": public_config, "cases": changed,
        "source_cohort_questions": len(selected), "effective_v9_baseline_correct": effective_correct,
        "source_original_cohort_correct": sum(runner.engine.correct(records[qid]) for qid in selected)}


def _cache_spec(destination, case, side, scoring_row, plan, confirmation_fingerprint):
    identity = {"question_id": case["question_id"], "variant": side,
        "run_fingerprint": plan["run_fingerprint"], "output_sha256": payload_sha256(scoring_row["response_raw"]),
        "scoring_input_sha256": payload_sha256(scoring_row), "confirmation_fingerprint": confirmation_fingerprint}
    key = payload_sha256(identity)
    return destination / "score_checkpoints" / case["question_id"] / (side + "_" + key + ".json"), identity, key


def _read_cache(path, identity, key):
    require(path.is_file() and not path.is_symlink(), "Invalid confirmation cache path")
    saved = json.loads(path.read_text(encoding="utf-8"))
    require(saved.get("identity") == identity and saved.get("cache_key") == key
            and type(saved.get("score_bool")) is bool
            and isinstance(saved.get("score_seconds"), (int, float)) and saved["score_seconds"] >= 0,
            "Confirmation score cache mismatch")
    return saved


def run_confirmation(*, run_dir=None, output_dir=None, dry_run=False):
    run = Path(run_dir or ROOT / "runs" / RUN_NAME).expanduser().resolve()
    with _locked_snapshot(run) as generation:
        return _run_confirmation_locked(run_dir=run, output_dir=output_dir, dry_run=dry_run, generation=generation)


def _run_confirmation_locked(*, run_dir, output_dir=None, dry_run=False, generation):
    plan = prepare_confirmation(run_dir, generation=generation)
    destination = Path(output_dir or ROOT / "analysis" / OUTPUT_NAME).expanduser().resolve()
    for protected in (plan["source_dir"], plan["run_dir"], *plan["reference_dirs"]):
        require(not destination.is_relative_to(protected) and not protected.is_relative_to(destination),
                "Confirmation output must be separate from source and every frozen run")
    script_path = Path(__file__).resolve()
    plan["snapshot"][str(script_path)] = file_sha256(script_path)
    identity = {"method": METHOD, "run_fingerprint": plan["run_fingerprint"],
        "selection": "all_initial_improved_and_regressed_relative_to_effective_v9_without_filtering",
        "input_file_sha256": plan["snapshot"], "judge_config": plan["public_judge_config"],
        "script_sha256": file_sha256(script_path),
        "scoring_inputs": {case["question_id"]: {side: payload_sha256(value)
            for side, value in case["inputs"].items()} for case in plan["cases"]}}
    confirmation_fingerprint = payload_sha256(identity)
    public_plan = {"method": METHOD, "run_dir": str(plan["run_dir"]), "output_dir": str(destination),
        "reference_dirs": [str(path) for path in plan["reference_dirs"]],
        "generation_dir": str(plan["generation_dir"]), "generation_fingerprint": plan["generation_fingerprint"],
        "run_fingerprint": plan["run_fingerprint"], "confirmation_fingerprint": confirmation_fingerprint,
        "source_cohort_questions": plan["source_cohort_questions"],
        "effective_v9_baseline_correct": plan["effective_v9_baseline_correct"],
        "source_original_cohort_correct": plan["source_original_cohort_correct"],
        "selected_questions": len(plan["cases"]), "max_new_scores": 2 * len(plan["cases"]),
        "selected_ids": [case["question_id"] for case in plan["cases"]],
        "judge_config": plan["public_judge_config"], "source_and_initial_scores_unchanged": True,
        "policy": "One completed original-evaluator score per side, independently cached; preserve every disagreement."}
    print(json.dumps(public_plan, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        return public_plan
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this score confirmation") from exc
        manifest_path = destination / "confirmation_manifest.json"
        if manifest_path.exists() or manifest_path.is_symlink():
            require(not manifest_path.is_symlink(), "Symlinked confirmation manifest is forbidden")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            require(manifest.get("confirmation_fingerprint") == confirmation_fingerprint
                    and payload_sha256(manifest["identity"]) == confirmation_fingerprint,
                    "Confirmation resume identity mismatch; use a new analysis directory")
        else:
            require(not destination.exists() or not any(destination.iterdir()), "New confirmation output must be empty")
            manifest = {"identity": identity, "confirmation_fingerprint": confirmation_fingerprint,
                        "created_at_utc": utc_now_iso(), "invocations": []}
        expected_caches = {}
        for case in plan["cases"]:
            for side, scoring_row in case["inputs"].items():
                path, cache_identity, cache_key = _cache_spec(destination, case, side, scoring_row,
                    plan, confirmation_fingerprint)
                expected_caches[path] = (cache_identity, cache_key)
        cache_root = destination / "score_checkpoints"
        expected_dirs = {cache_root, *(path.parent for path in expected_caches)}
        if cache_root.exists() or cache_root.is_symlink():
            for path in (cache_root, *cache_root.rglob("*")):
                require(not path.is_symlink(), "Symlinked confirmation cache is forbidden")
                require((path.is_dir() and path in expected_dirs) or (path.is_file() and path in expected_caches),
                        "Unexpected confirmation score cache path")
        saved_caches = {path: _read_cache(path, cache_identity, cache_key)
            for path, (cache_identity, cache_key) in expected_caches.items() if path.exists()}
        report_path = destination / "confirmation.json"
        if report_path.exists() or report_path.is_symlink():
            require(not report_path.is_symlink(), "Symlinked confirmation report is forbidden")
            completed = json.loads(report_path.read_text(encoding="utf-8"))
            require(completed.get("confirmation_fingerprint") == confirmation_fingerprint
                    and completed.get("run_fingerprint") == plan["run_fingerprint"],
                    "Completed confirmation report identity mismatch")
            previous_cases = completed.get("cases")
            require(isinstance(previous_cases, list) and len(previous_cases) == len(plan["cases"])
                    and {case.get("question_id") for case in previous_cases}
                        == {case["question_id"] for case in plan["cases"]},
                    "Completed confirmation report case inventory mismatch")
            by_id = {case["question_id"]: case for case in previous_cases}
            for path, (cache_identity, _) in expected_caches.items():
                require(path in saved_caches, "Completed confirmation score cache is missing")
                previous = by_id[cache_identity["question_id"]].get(cache_identity["variant"], {})
                require(previous.get("cache_file") == str(path.relative_to(destination))
                        and previous.get("confirmed_score") is saved_caches[path]["score_bool"],
                        "Completed confirmation report score mismatch")
        invocation = {"started_at_utc": utc_now_iso(), "score_prediction_calls": 0,
                      "score_seconds": 0.0, "scores_new": 0, "scores_reused": 0}
        manifest.setdefault("invocations", []).append(invocation)
        atomic_write_json(manifest_path, manifest)
        started = time.monotonic()
        results = []
        try:
            for case in plan["cases"]:
                sides = {}
                for side, scoring_row in case["inputs"].items():
                    path, cache_identity, cache_key = _cache_spec(destination, case, side, scoring_row,
                        plan, confirmation_fingerprint)
                    _unchanged(plan["snapshot"])
                    if path.exists():
                        saved = _read_cache(path, cache_identity, cache_key)
                        invocation["scores_reused"] += 1
                    else:
                        score_started = time.monotonic()
                        invocation["score_prediction_calls"] += 1
                        try:
                            score = bool(score_prediction(copy.deepcopy(scoring_row), plan["judge_config"])[0])
                        finally:
                            elapsed = time.monotonic() - score_started
                            invocation["score_seconds"] += elapsed
                        saved = {"identity": cache_identity, "cache_key": cache_key,
                            "score_bool": score, "score_seconds": elapsed, "scored_at_utc": utc_now_iso()}
                        require(not path.exists(), "Refusing to overwrite a confirmation score")
                        atomic_write_json(path, saved)
                        invocation["scores_new"] += 1
                    initial = case["initial_baseline_correct"] if side == "baseline" else case["initial_candidate_grade"]
                    sides[side] = {"initial_score": initial, "confirmed_score": saved["score_bool"],
                        "score_agreement": initial == saved["score_bool"], "score_seconds": saved["score_seconds"],
                        "output_sha256": cache_identity["output_sha256"],
                        "scoring_input_sha256": cache_identity["scoring_input_sha256"],
                        "cache_file": str(path.relative_to(destination))}
                    print(f"[score-confirmation] {case['question_id']} {side}: {saved['score_bool']}; "
                          f"agreement={sides[side]['score_agreement']}", flush=True)
                final = _outcome(sides["baseline"]["confirmed_score"], sides["candidate"]["confirmed_score"])
                results.append({**{key: value for key, value in case.items() if key != "inputs"},
                    "baseline": sides["baseline"], "candidate": sides["candidate"],
                    "confirmed_outcome": final, "outcome_agreement": final == case["initial_outcome"],
                    "both_scores_agree": all(value["score_agreement"] for value in sides.values())})
            _unchanged(plan["snapshot"])
            invocation.update(outcome="complete", completed_at_utc=utc_now_iso(),
                              wall_seconds=time.monotonic() - started)
            report = {**public_plan, "completed_at_utc": invocation["completed_at_utc"],
                "scores_new": invocation["scores_new"], "scores_reused": invocation["scores_reused"],
                "initial_outcomes": dict(Counter(case["initial_outcome"] for case in results)),
                "confirmed_outcomes": dict(Counter(case["confirmed_outcome"] for case in results)),
                "baseline_score_disagreements": sum(not row["baseline"]["score_agreement"] for row in results),
                "candidate_score_disagreements": sum(not row["candidate"]["score_agreement"] for row in results),
                "confirmation_cost": {"scope": "Independent confirmation only; generation and v9/v10 gate costs excluded.",
                    "score_prediction_calls_this_invocation": invocation["score_prediction_calls"],
                    "score_prediction_calls_all_invocations": sum(i["score_prediction_calls"] for i in manifest["invocations"]),
                    "score_seconds_this_invocation": invocation["score_seconds"],
                    "score_seconds_all_invocations": sum(i["score_seconds"] for i in manifest["invocations"]),
                    "wall_seconds_this_invocation": invocation["wall_seconds"],
                    "completed_score_seconds": sum(row[side]["score_seconds"] for row in results for side in ("baseline", "candidate")),
                    "note": "Counts logical original-evaluator calls, including failed calls; SDK retries are not separate calls here."},
                "cases": results, "applied_revisions": 0,
                "notes": ["Every initially improved/regressed v10 case relative to its effective v9 answer is included; this selected stability audit is not a new full-cohort estimate.",
                    "The completed v10/v9/v5/v6 manifests, original source, method files, fixed answer pools and exact scoring-cache provenance are checked under shared locks.",
                    "A v9 correction uses its complete boxed fixed answer as baseline. A v9 fallback preserves the source raw response, parsed response and UNKNOWN flag.",
                    "The v10 candidate is the same complete boxed text bound by its initial score checkpoint, including when the selector returned to the source answer.",
                    "The original evaluator and evaluation metadata are reused. Confirmation scores have separate immutable caches and never replace any initial score or select the more favourable grade.",
                    "Every disagreement is retained. Completed side scores are reused on restart; a failed scoring call may be retried, retaining invocation cost history.",
                    "The existing Judge SDK retry policy is unchanged. Deterministic evaluator calls may require no external model request."]}
            atomic_write_json(report_path, report)
            atomic_write_json(manifest_path, manifest)
            return report
        except BaseException as exc:
            invocation.update(outcome=type(exc).__name__, interrupted_at_utc=utc_now_iso(),
                              wall_seconds=time.monotonic() - started)
            atomic_write_json(manifest_path, manifest)
            raise


def bootstrap():
    spec = importlib.util.spec_from_file_location("_multi_score_confirmation_bootstrap",
        ROOT / "run_enterprise_multi_candidate_gate.py")
    require(spec is not None and spec.loader is not None, "Missing original bootstrap driver")
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    private.engine.__file__ = str(Path(__file__).resolve())
    private.engine.bootstrap()


def main():
    if sys.argv[1:] == ["--self-test"]:
        import unittest
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(
            "tests.test_enterprise_multi_candidate_score_confirmation"))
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
