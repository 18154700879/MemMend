#!/usr/bin/env python3
"""Independently re-score both sides of every improved/regressed v9 gate case.

Run without arguments after the full80 run finishes, in the longmemeval env.
Credentials use the original driver's KEYS_FILE bootstrap. --dry-run and
--self-test do not load credentials or call a Judge. Existing results stay intact.
"""
from __future__ import annotations

from collections import Counter
import copy
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# A KEYS_FILE can export PYTHONPATH containing an older checkout before this
# one. The analysis/ entrypoint must prioritize its own frozen evaluation code.
sys.path[:] = [str(ROOT), *(entry for entry in sys.path if entry != str(ROOT))]

from evaluation.harness import make_eval_config, require, score_prediction, utc_now_iso
from evaluation.prompt_checkpoints import atomic_write_json, file_sha256, payload_sha256
from evaluation.qa_eval_metrics import extract_boxed_answer, is_unknown
from evaluation.replay_reader import _check_saved_run, load_rows, reader_args
from memory_modules import enterprise_pairwise_gate_v9 as protocol
from run_enterprise_pairwise_gate import engine as gate_driver

SOURCE_NAME = "upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050"
RUN_NAME = SOURCE_NAME + "_pairwise_gate_v9_abs56_control24_20260918"
OUTPUT_NAME = "enterprise_pairwise_gate_v9_abs80_score_confirmation_20260918"
METHOD = "paired_pairwise_original_judge_confirmation_v9"


def _read(path, snapshot):
    path = Path(path).resolve()
    require(path.is_file(), f"Missing confirmation input: {path.name}")
    digest = file_sha256(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(file_sha256(path) == digest, f"Input changed while reading: {path.name}")
    snapshot[str(path)] = digest
    return value


def _rows(path, snapshot):
    path = Path(path).resolve()
    require(path.is_file(), f"Missing confirmation input: {path.name}")
    digest = file_sha256(path)
    values = load_rows(path)
    require(file_sha256(path) == digest, f"Input changed while reading: {path.name}")
    snapshot[str(path)] = digest
    return {row["question_id"]: row for row in values}


def _unchanged(snapshot):
    require(all(Path(path).is_file() and file_sha256(Path(path)) == digest
                for path, digest in snapshot.items()), "Confirmation inputs changed")


def _outcome(baseline, candidate):
    return ("both_correct" if candidate else "regressed") if baseline else (
        "improved" if candidate else "both_wrong")


def _cache_spec(destination, case, side, scoring_row, plan, confirmation_fingerprint):
    identity = {"question_id": case["question_id"], "variant": side,
        "run_fingerprint": plan["run_fingerprint"],
        "output_sha256": payload_sha256(scoring_row["response_raw"]),
        "scoring_input_sha256": payload_sha256(scoring_row),
        "confirmation_fingerprint": confirmation_fingerprint}
    key = payload_sha256(identity)
    path = destination / "score_checkpoints" / case["question_id"] / (side + "_" + key + ".json")
    return path, identity, key


def _read_cache(path, identity, key):
    saved = json.loads(path.read_text(encoding="utf-8"))
    require(saved.get("identity") == identity and saved.get("cache_key") == key
            and type(saved.get("score_bool")) is bool, "Confirmation score cache mismatch")
    return saved


def scoring_inputs(record, prompt, answer):
    """Keep the original raw/parsed/UNKNOWN triplet; box only the new answer."""
    required = ("eval_name", "eval_function", "answer_gold")
    require(all(key in prompt for key in required), "Missing original evaluation metadata")
    meta = {key: copy.deepcopy(prompt[key]) for key in (*required, "question_item") if key in prompt}
    require(isinstance(record.get("response_raw"), str)
            and isinstance(record.get("response_parsed_boxed"), str)
            and type(record.get("is_unknown")) is bool, "Invalid original scoring fields")
    require(isinstance(answer, str) and bool(answer.strip()), "Missing candidate final answer")
    text = "\\boxed{" + answer + "}"
    baseline = {**meta, **{key: record[key] for key in
        ("response_raw", "response_parsed_boxed", "is_unknown")}}
    candidate = {**copy.deepcopy(meta), "response_raw": text,
                 "response_parsed_boxed": extract_boxed_answer(text), "is_unknown": is_unknown(answer)}
    require(candidate["response_parsed_boxed"] == answer and not candidate["is_unknown"],
            "Candidate boxed answer does not match its saved scoring text")
    return {"baseline": baseline, "candidate": candidate}


def _generation_snapshot(run):
    manifest = json.loads((run / "pilot_manifest.json").read_text(encoding="utf-8"))
    binding = manifest.get("identity", {}).get("generation_inputs")
    require(isinstance(binding, dict) and isinstance(binding.get("run_dir"), str),
            "Missing frozen v6 generation binding")
    return gate_driver.GenerationSnapshot(binding["run_dir"], manifest["source_run_dir"])


def prepare_confirmation(run_dir=None, *, generation=None):
    """Validate the completed frozen run and every candidate checkpoint first."""
    run = Path(run_dir or ROOT / "runs" / RUN_NAME).expanduser().resolve()
    if generation is None:
        with _generation_snapshot(run) as bound:
            return prepare_confirmation(run, generation=bound)
    snapshot = {}
    manifest = _read(run / "pilot_manifest.json", snapshot)
    identity, fingerprint = manifest["identity"], manifest["fingerprint"]
    require(payload_sha256(identity) == fingerprint, "Run manifest fingerprint mismatch")
    require(identity.get("method") == protocol.METHOD, "Expected the frozen v9 pairwise gate method")
    invocations = manifest.get("invocations") or []
    require(invocations and invocations[-1].get("outcome") == "complete"
            and invocations[-1].get("completed_at_utc")
            and not invocations[-1].get("interrupted_at_utc"), "Source v9 invocation has not completed")
    source = Path(manifest["source_run_dir"]).expanduser().resolve()
    require(source != run and not source.is_relative_to(run) and not run.is_relative_to(source),
            "Source and v9 output must be separate directories")
    expected_files = {"per_question.jsonl", "prompt_rows.jsonl", "run_args.json"}
    require(set(identity.get("source_files", {})) == expected_files, "Unexpected source file inventory")
    for name, digest in identity["source_files"].items():
        path = source / name
        require(path.is_file() and file_sha256(path) == digest, f"Source hash mismatch: {name}")
    records = _rows(source / "per_question.jsonl", snapshot)
    prompts = _rows(source / "prompt_rows.jsonl", snapshot)
    saved_args = _read(source / "run_args.json", snapshot)
    require(all(snapshot[str((source / name).resolve())] == digest
                for name, digest in identity["source_files"].items()),
            "Source hash changed between verification and reading")
    _check_saved_run(list(records.values()), list(prompts.values()))
    method_hashes = identity.get("method_sha256")
    require(isinstance(method_hashes, dict) and set(gate_driver.METHOD_FILES).issubset(method_hashes),
            "Missing frozen method hashes")
    for name, digest in method_hashes.items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and path.is_file() and file_sha256(path) == digest,
                f"Frozen method hash mismatch: {name}")
        snapshot[str(path)] = digest
    args = reader_args(saved_args)
    # Match the original v9 driver's only evaluator runtime override.
    args.evaluator_timeout_seconds = min(args.evaluator_timeout_seconds,
        identity["runtime_policy"]["request_timeout_seconds"])
    config = make_eval_config(args)
    settings = identity["settings"]
    for key, value in config.items():
        expected = settings.get(key + "_sha256") if key == "evaluator_base_url" else settings.get(key)
        actual = payload_sha256(value) if key == "evaluator_base_url" else value
        require(actual == expected, f"Original Judge configuration mismatch: {key}")
    public_config = {key: value for key, value in config.items() if key != "evaluator_base_url"}
    public_config["evaluator_base_url_sha256"] = payload_sha256(config["evaluator_base_url"])
    candidates = _rows(run / "candidate_results.jsonl", snapshot)
    outputs = _rows(run / "review_outputs.jsonl", snapshot)
    metrics = _read(run / "aggregated_metrics.json", snapshot)
    require(metrics.get("run_fingerprint") == fingerprint, "Metrics fingerprint mismatch")
    selected = identity["selected_inputs"]
    require(set(candidates) == set(outputs) == set(selected), "Candidate/review selection mismatch")
    require(set(selected).issubset(records), "Selected source questions are missing")
    binding = identity.get("generation_inputs", {})
    require(Path(binding.get("run_dir", "")).expanduser().resolve() == generation.directory
            and binding.get("run_fingerprint") == generation.fingerprint
            and binding.get("files_sha256") == generation.file_hashes,
            "Gate generation snapshot binding mismatch")
    require(generation.source == source and generation.source_hashes == identity["source_files"],
            "Generation and gate original sources differ")
    generation.validate_inputs(records, prompts, selected)
    snapshot.update({str((generation.directory / name).resolve()): digest
                     for name, digest in generation.file_hashes.items()})
    snapshot.update({str((ROOT / name).resolve()): digest
                     for name, digest in generation.method_hashes.items()})
    changed = []
    for qid, row in candidates.items():
        source_row, review = records[qid], outputs[qid]["review"]
        require(type(source_row.get("score_bool")) is bool and type(source_row.get("is_unknown")) is bool,
                "Original score fields must be boolean")
        old_correct = bool(source_row["score_bool"] and not source_row["is_unknown"])
        require(type(row.get("baseline_score")) is bool and row["baseline_score"] == old_correct,
                f"Original baseline score mismatch: {qid}")
        require(row.get("status") == review.get("status")
                and row.get("candidate_answer") == review.get("candidate_answer")
                and row.get("candidate_applied") is False, f"Candidate/review mismatch: {qid}")
        job = protocol.prepare_job({**source_row, "_generation_review": generation.reviews[qid]}, prompts[qid])
        require(job["input_sha256"] == selected[qid]
                and job["candidate_final"] == row["baseline_answer"], f"Source comparison identity mismatch: {qid}")
        saved_review = _read(run / "review_checkpoints" / qid / "result.json", snapshot)
        expected = {"run_fingerprint": fingerprint, "question_id": qid, "input_sha256": selected[qid]}
        require(all(saved_review.get(key) == value for key, value in expected.items())
                and all(key not in review or review[key] == value for key, value in expected.items())
                and {key: value for key, value in saved_review.items() if key not in expected}
                    == {key: value for key, value in review.items() if key not in expected},
                f"Candidate review checkpoint mismatch: {qid}")
        if row["status"] != "correction_proposed":
            require(row.get("candidate_score") is None and row.get("outcome") not in {"improved", "regressed"},
                    f"Non-proposal has a candidate score: {qid}")
            continue
        require(job["generation_status"] == "correction_proposed"
                and row["candidate_answer"] == job["gate_candidate_answer"]
                and saved_review.get("terminal") is True and saved_review.get("decision") == "CORRECT"
                and saved_review.get("validation", {}).get("valid") is True
                and saved_review["validation"].get("candidate_answer") == job["gate_candidate_answer"],
                f"Gate candidate is not the fixed v6 answer: {qid}")
        matched = False
        for event in outputs[qid]["attempts"]:
            require(all(event.get(key) == value for key, value in expected.items())
                    and event.get("messages_sha256") == payload_sha256(job["messages"]),
                    f"Gate request identity mismatch: {qid}")
            transport = event.get("transport", {})
            if (event.get("status") != "ok" or event.get("finish_reason") != "stop"
                    or transport.get("complete") is not True or transport.get("done_marker") is not True
                    or transport.get("finish_reason") != "stop"):
                continue
            try:
                parsed = protocol.parse_assessment(event.get("response_raw"))
                checked = protocol.validate_assessment(parsed, job)
                matched |= (checked.get("valid") is True and checked.get("decision") == "CORRECT"
                            and checked.get("candidate_answer") == job["gate_candidate_answer"])
            except (ValueError, TypeError):
                continue
        require(matched, f"Gate candidate lacks a complete fixed-candidate selection: {qid}")
        require(type(row.get("candidate_score")) is bool
                and row["outcome"] == _outcome(old_correct, row["candidate_score"]),
                f"Candidate outcome mismatch: {qid}")
        inputs = scoring_inputs(source_row, prompts[qid], row["candidate_answer"])
        checkpoint = _read(run / "score_checkpoints" / (qid + ".json"), snapshot)
        require(checkpoint.get("run_fingerprint") == fingerprint and checkpoint.get("question_id") == qid
                and checkpoint.get("output_sha256") == payload_sha256(inputs["candidate"]["response_raw"])
                and type(checkpoint.get("score_bool")) is bool
                and checkpoint["score_bool"] == row["candidate_score"],
                f"Candidate score checkpoint mismatch: {qid}")
        if row["outcome"] in {"improved", "regressed"}:
            changed.append({"question_id": qid, "initial_outcome": row["outcome"],
                "source_baseline_score_bool": source_row["score_bool"],
                "source_baseline_is_unknown": source_row["is_unknown"],
                "original_baseline_correct": old_correct,
                "initial_candidate_grade": row["candidate_score"],
                "baseline_answer": row["baseline_answer"], "candidate_answer": row["candidate_answer"],
                "inputs": inputs})
    changed.sort(key=lambda row: row["question_id"])
    for outcome, field in (("improved", "improved_ids"), ("regressed", "regressed_ids")):
        expected = sorted(row["question_id"] for row in changed if row["initial_outcome"] == outcome)
        require(sorted(metrics["pilot"][field]) == expected and metrics["pilot"][outcome] == len(expected),
                "Changed-case metrics do not match candidate results")
    _unchanged(snapshot)
    return {"run_dir": run, "source_dir": source, "run_fingerprint": fingerprint,
            "generation_dir": generation.directory, "generation_fingerprint": generation.fingerprint,
            "snapshot": snapshot, "judge_config": config, "public_judge_config": public_config,
            "cases": changed}


def run_confirmation(*, run_dir=None, output_dir=None, dry_run=False):
    # The original driver holds an exclusive flock while generating/scoring.
    # A read-only shared lock also excludes a resume starting after preflight.
    import fcntl
    run = Path(run_dir or ROOT / "runs" / RUN_NAME).expanduser().resolve()
    lock_path = run.parent / (run.name + ".lock")
    require(lock_path.is_file(), "Missing original v9 run lock")
    with lock_path.open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Original v9 run is active; wait for it to finish") from exc
        with _generation_snapshot(run) as generation:
            return _run_confirmation_locked(run_dir=run, output_dir=output_dir, dry_run=dry_run,
                                            generation=generation)


def _run_confirmation_locked(*, run_dir=None, output_dir=None, dry_run=False, generation=None):
    plan = prepare_confirmation(run_dir, generation=generation)
    destination = Path(output_dir or ROOT / "analysis" / OUTPUT_NAME).expanduser().resolve()
    for protected in (plan["source_dir"], plan["run_dir"], plan["generation_dir"]):
        require(not destination.is_relative_to(protected) and not protected.is_relative_to(destination),
                "Confirmation output must be separate from source, generation and v9 run")
    identity = {"method": METHOD, "run_fingerprint": plan["run_fingerprint"],
        "selection": "all_initial_improved_and_regressed_without_filtering",
        "input_file_sha256": plan["snapshot"], "judge_config": plan["public_judge_config"],
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "scoring_inputs": {case["question_id"]: {side: payload_sha256(value)
            for side, value in case["inputs"].items()} for case in plan["cases"]}}
    confirmation_fingerprint = payload_sha256(identity)
    public_plan = {"method": METHOD, "run_dir": str(plan["run_dir"]), "output_dir": str(destination),
        "generation_dir": str(plan["generation_dir"]), "generation_fingerprint": plan["generation_fingerprint"],
        "run_fingerprint": plan["run_fingerprint"], "confirmation_fingerprint": confirmation_fingerprint,
        "selected_questions": len(plan["cases"]), "max_new_scores": 2 * len(plan["cases"]),
        "selected_ids": [case["question_id"] for case in plan["cases"]],
        "judge_config": plan["public_judge_config"], "source_and_initial_scores_unchanged": True,
        "policy": "One fresh original-evaluator score per side; keep every result, never choose the better score."}
    print(json.dumps(public_plan, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        return public_plan
    import fcntl
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this score confirmation") from exc
        manifest_path = destination / "confirmation_manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            require(saved.get("confirmation_fingerprint") == confirmation_fingerprint
                    and payload_sha256(saved["identity"]) == confirmation_fingerprint,
                    "Confirmation resume identity mismatch; use a new analysis directory")
        else:
            require(not destination.exists() or not any(destination.iterdir()), "New confirmation output must be empty")
            atomic_write_json(manifest_path, {"identity": identity,
                "confirmation_fingerprint": confirmation_fingerprint, "created_at_utc": utc_now_iso()})
        # Detect every existing cache mismatch before a fresh Judge request,
        # including renamed files and nested links into a protected run.
        expected_caches = {}
        for case in plan["cases"]:
            for side, scoring_row in case["inputs"].items():
                path, cache_identity, cache_key = _cache_spec(destination, case, side,
                    scoring_row, plan, confirmation_fingerprint)
                expected_caches[path] = (cache_identity, cache_key)
        cache_root = destination / "score_checkpoints"
        expected_dirs = {cache_root, *(path.parent for path in expected_caches)}
        if cache_root.exists() or cache_root.is_symlink():
            for path in (cache_root, *cache_root.rglob("*")):
                require(not path.is_symlink(), "Symlinked confirmation cache is forbidden")
                require((path.is_dir() and path in expected_dirs)
                        or (path.is_file() and path in expected_caches),
                        "Unexpected confirmation score cache path")
        saved_caches = {}
        for path, (cache_identity, cache_key) in expected_caches.items():
            if path.exists():
                saved_caches[path] = _read_cache(path, cache_identity, cache_key)
        report_path = destination / "confirmation.json"
        if report_path.exists():
            require(not report_path.is_symlink(), "Symlinked confirmation report is forbidden")
            completed = json.loads(report_path.read_text(encoding="utf-8"))
            require(completed.get("confirmation_fingerprint") == confirmation_fingerprint
                    and completed.get("run_fingerprint") == plan["run_fingerprint"],
                    "Completed confirmation report identity mismatch")
            previous_cases = completed.get("cases")
            require(isinstance(previous_cases, list)
                    and len(previous_cases) == len(plan["cases"])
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
        results, new, reused = [], 0, 0
        for case in plan["cases"]:
            sides = {}
            for side, scoring_row in case["inputs"].items():
                path, cache_identity, cache_key = _cache_spec(destination, case, side,
                    scoring_row, plan, confirmation_fingerprint)
                if path.exists():
                    saved = _read_cache(path, cache_identity, cache_key)
                    reused += 1
                else:
                    score = bool(score_prediction(copy.deepcopy(scoring_row), plan["judge_config"])[0])
                    saved = {"identity": cache_identity, "cache_key": cache_key,
                             "score_bool": score, "scored_at_utc": utc_now_iso()}
                    require(not path.exists(), "Refusing to overwrite a confirmation score")
                    atomic_write_json(path, saved)
                    new += 1
                initial = case["original_baseline_correct"] if side == "baseline" else case["initial_candidate_grade"]
                sides[side] = {"initial_score": initial, "confirmed_score": saved["score_bool"],
                    "score_agreement": initial == saved["score_bool"],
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
        report = {**public_plan, "completed_at_utc": utc_now_iso(), "scores_new": new, "scores_reused": reused,
            "initial_outcomes": dict(Counter(case["initial_outcome"] for case in results)),
            "confirmed_outcomes": dict(Counter(case["confirmed_outcome"] for case in results)),
            "baseline_score_disagreements": sum(not row["baseline"]["score_agreement"] for row in results),
            "candidate_score_disagreements": sum(not row["candidate"]["score_agreement"] for row in results),
            "cases": results, "applied_revisions": 0,
            "notes": ["Selected by initial improvement/regression; this is a score-stability audit, not a new full-set estimate.",
                "Both completed stages and their source/method/input hashes are bound; every new answer is exactly its fixed v6 candidate.",
                "Anonymous A/B choices are mapped through the saved generation input identity; TIE or the original-answer label cannot support a candidate revision.",
                "Original baseline raw response, parsed response and UNKNOWN flag are preserved exactly for re-scoring.",
                "Only the complete boxed candidate is re-scored; no Reader preamble or baseline is added to its Judge input.",
                "The evaluator configuration is shared, but original baseline and candidate response envelopes differ by design; this is not an envelope-controlled comparison.",
                "Both deterministic and LLM evaluations call the original score_prediction with original saved evaluation metadata.",
                "Existing Judge SDK retry policy is retained. Completed confirmation scores are immutable and reused on restart.",
                "All disagreements are retained. Original scores, metrics, answers and checkpoints are never replaced."]}
        atomic_write_json(destination / "confirmation.json", report)
        return report


def bootstrap():
    # Load a private driver namespace solely to reuse its credential bootstrap.
    # Its run_pilot is never called and the imported frozen module is untouched.
    spec = importlib.util.spec_from_file_location("_score_confirmation_bootstrap",
                                                 ROOT / "run_enterprise_pairwise_gate.py")
    require(spec is not None and spec.loader is not None, "Missing original bootstrap driver")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.engine.__file__ = str(Path(__file__).resolve())
    engine.engine.bootstrap()


def main():
    if sys.argv[1:] == ["--self-test"]:
        import unittest
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromName("tests.test_enterprise_pairwise_gate_score_confirmation"))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if sys.argv[1:] == ["--dry-run"]:
        run_confirmation(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_confirmation()
    else:
        require(len(sys.argv) == 1, "Run without arguments, or use --dry-run / --self-test")
        # Fail before loading credentials if the run is incomplete or mismatched.
        prepare_confirmation()
        bootstrap()


if __name__ == "__main__":
    main()
