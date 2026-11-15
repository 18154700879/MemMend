#!/usr/bin/env python3
"""Recover validated Web medium prompts from an interrupted RPM40 source stage.

The original fresh manifest and frozen evaluation files remain unchanged.
Recovery has its own manifest, preserves replaced artifacts and only permits
Reader/Judge execution once all question checkpoints are present.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from start_web_medium_p8_rpm40 import BOOTSTRAP, CODE_DIRECTORY, ENTRY_NAME, run_logged

HERE = Path(__file__).resolve().parent
DEFAULT_ATTEMPT_SECONDS = 3600.0
METHOD = "web_fresh_retrieval_stratified_v21_medium_p8_e4_rpm40"
QUESTION_COUNT = 240


def require(value, message):
    if not value:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def own_hashes():
    files = [Path(__file__).resolve(), HERE / "start_web_medium_p8_rpm40.py",
             *sorted((HERE / "web_medium_p8_recovery_code").glob("*.py"))]
    return {str(path.relative_to(HERE)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def select_run(project, explicit=None):
    if explicit is not None:
        return explicit.expanduser().resolve()
    candidates = []
    paths = set((project / "runs").glob("web_fresh_v21_medium_p8_rpm40_*/result/fresh_manifest.json"))
    paths.update((project / "runs").glob("web_fresh_v21_medium_p8_rpm40_*/fresh_manifest.json"))
    for path in sorted(paths):
        try:
            value = read_json(path)
            if (value.get("outcome") == "interrupted" and value.get("active_stage") == "source"
                    and value.get("identity", {}).get("method") == METHOD
                    and not value.get("stages")
                    and not (path.parent / "00_source/fresh_reader_outputs.jsonl").exists()
                    and any((path.parent / "00_source/prompt_row_checkpoints").glob("*.json"))):
                candidates.append(path.parent.resolve())
        except (OSError, ValueError):
            continue
    require(len(candidates) == 1,
            "Expected one interrupted RPM40 run with checkpoints. Use --run-dir PATH. Candidates: "
            + (", ".join(map(str, candidates)) or "none"))
    return candidates[0]


def load_driver(project):
    code = project / CODE_DIRECTORY
    path = code / ENTRY_NAME
    require(path.is_file(), "Missing frozen RPM40 entry: " + str(path))
    sys.path.insert(0, str(code))
    spec = importlib.util.spec_from_file_location("_web_medium_recovery_frozen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_images(engine, rows):
    images = {}
    for row in rows.values():
        values = [item["value"] for item in row["memory_context"] if item.get("type") == "image"]
        if row.get("question_image"):
            values.append(row["question_image"])
        for value in values:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = engine.ROOT / path
            # Keep the original spelling of a symlink location; a cleanup can
            # move that link while its target is outside the workspace.
            path = Path(os.path.abspath(path))
            images[path] = engine.file_hash(path)
    return images


def verify_recovered_source(engine, source, cohort, original_source_argv):
    """Apply the fresh Web checks while accepting recorded resume invocations."""
    from web_medium_p8_recovery_code.validation import validate_source_provenance

    source = Path(source)
    records = engine.indexed(source / "per_question.jsonl")
    prompts = engine.indexed(source / "prompt_rows.jsonl")
    expected = set(cohort["question_ids"])
    require(len(expected) == QUESTION_COUNT and set(records) == set(prompts) == expected,
            "Recovered source coverage differs from 240 raw Web questions")
    saved_args = read_json(source / "run_args.json")
    require(isinstance(saved_args, dict) and saved_args.get("domain") == "web",
            "Recovered source did not run Web questions")
    validate_source_provenance(source / "runtime_inputs/run_provenance.json",
                               expected_source_argv=original_source_argv,
                               code_root=engine.ROOT, recovered=True)
    abstention = {qid for qid, row in prompts.items() if row.get("is_abstention_problem") is True}
    require(abstention == set(cohort["abstention_ids"]) and len(abstention) == 72,
            "Recovered Web source question groups differ")
    require(all(type(row.get("score_bool")) is bool and type(row.get("is_unknown")) is bool
                for row in records.values()), "Recovered Web source scores are incomplete")
    return records, prompts


def preserve_cleanup(harness, source, invocation, image_hashes):
    original = harness.clean_incomplete_prompt_artifacts
    archived = []

    def clean(*, root, pending_question_ids, expected_question_ids):
        root = Path(root)
        require(not root.is_symlink(), "Linked prompt cleanup root is not supported: " + str(root))
        harness.validate_prompt_artifact_root(root, expected_question_ids)
        require(root in (source / "query_traces", source / "memory_workspace"),
                "Unexpected prompt cleanup root: " + str(root))
        for qid in sorted(pending_question_ids):
            path = root / qid
            if not os.path.lexists(path):
                continue
            require(not path.is_symlink() and path.is_dir(), "Unsafe prompt artifact: " + str(path))
            target = invocation / "retired_artifacts" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.exists(), "Archive destination already exists: " + str(target))
            pinned = {}
            for image_path, expected in image_hashes.items():
                if image_path.is_relative_to(path):
                    # Materialized screenshots can be relative symlinks. Read
                    # their bytes before moving the parent changes resolution.
                    content = image_path.read_bytes()
                    require(hashlib.sha256(content).hexdigest() == expected,
                            "Checkpoint image changed before archival: " + str(image_path))
                    pin = invocation / "pinned_images" / expected
                    pin.parent.mkdir(parents=True, exist_ok=True)
                    if not pin.exists():
                        pin.write_bytes(content)
                    pinned[image_path] = (pin, expected)
            path.rename(target)
            archived.append({"original": str(path), "archived": str(target)})
            # Some completed rows reference images inside the shared workspace.
            # Preserve those exact bytes at their original names during rebuild.
            for image_path, (pin, expected) in pinned.items():
                image_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pin, image_path)
                require(hashlib.sha256(image_path.read_bytes()).hexdigest() == expected,
                        "Archived checkpoint image differs: " + str(image_path))
        from evaluation.prompt_checkpoints import atomic_write_json
        atomic_write_json(invocation / "retired_artifacts.json", archived)

    harness.clean_incomplete_prompt_artifacts = clean

    def restore():
        harness.clean_incomplete_prompt_artifacts = original

    return restore


def run_source(driver, checked, argv, invocation):
    from evaluation import fresh_embedding_parallel, fresh_enterprise_reader, fresh_retrieval_rate_limit, harness, run_eval
    from evaluation.prompt_checkpoints import load_prompt_checkpoints
    from web_medium_p8_recovery_code import attempt_timing, deferred_timeouts

    engine, source = driver.engine, checked["source"]
    guard = fresh_retrieval_rate_limit.install(
        log_path=invocation / "retrieval_rate_limit.jsonl", per_key_rpm=40,
        expected_key_count=5, initial_cooldown_seconds=60)
    restorers = ExitStack()
    previous_argv = sys.argv
    try:
        engine.write_json(invocation / "retrieval_rate_policy.json", guard.policy())
        restorers.callback(attempt_timing.install(guard, invocation / "attempt_timing.jsonl"))
        restorers.callback(deferred_timeouts.install(
            on_failure=guard.stop_event.set, log_path=invocation / "deferred_timeouts.jsonl"))
        restorers.callback(fresh_embedding_parallel.install())
        restorers.callback(fresh_enterprise_reader.install())
        old_validate = fresh_enterprise_reader.validate_args
        original_generate = harness.generate_all_reader_outputs
        images = checkpoint_images(engine, checked["rows"])
        restorers.callback(preserve_cleanup(harness, source, invocation, images))

        def validate_reader_args(args):
            require(Path(args.output_dir).resolve() == source, "Reader recovery source differs")
            require(args.resume_prompt_build is True, "Recovery requires validated prompt resume")
            fresh_args = copy.copy(args)
            fresh_args.resume_prompt_build = False
            old_validate(fresh_args)

        fresh_enterprise_reader.validate_args = validate_reader_args
        restorers.callback(setattr, fresh_enterprise_reader, "validate_args", old_validate)

        async def generate(args, prompt_rows, **kwargs):
            validate_reader_args(args)
            rows = load_prompt_checkpoints(source / "prompt_row_checkpoints",
                run_fingerprint=checked["prompt_manifest"]["fingerprint"],
                prepared_questions=checked["prepared_questions"],
                haystack=read_json(source / "runtime_inputs/haystack.json"))
            require(set(rows) == set(checked["cohort"]["question_ids"]),
                    "Reader requires all 240 complete prompt checkpoints")
            require(len(prompt_rows) == QUESTION_COUNT
                    and all(row == rows[row["question_id"]] for row in prompt_rows),
                    "Reader prompts differ from verified checkpoints")
            for name, expected in checked["checkpoint_hashes"].items():
                require(engine.file_hash(source.parent / name) == expected, "Previously completed checkpoint changed: " + name)
            for path, expected in images.items():
                require(engine.file_hash(path) == expected, "Previously completed evidence image changed: " + str(path))
            for name in ("fresh_reader_transport.jsonl", "fresh_reader_outputs.jsonl", "per_question.jsonl", "aggregated_metrics.json"):
                require(not (source / name).exists(), "Reader artifacts already exist: " + name)
            return await original_generate(args, prompt_rows, **kwargs)

        harness.generate_all_reader_outputs = generate
        restorers.callback(setattr, harness, "generate_all_reader_outputs", original_generate)
        sys.argv = ["evaluation.run_eval", *argv]
        run_eval.main()
    finally:
        sys.argv = previous_argv
        try:
            restorers.close()
        finally:
            guard.restore()
            engine.write_json(invocation / "retrieval_rate_summary.json", guard.summary())


def execute(driver, checked, run_dir, timeout_seconds):
    from evaluation import fresh_enterprise_stages
    from web_medium_p8_recovery_code import deferred_timeouts
    engine = driver.engine
    history = run_dir / "recovery_history"
    history.mkdir(exist_ok=True)
    invocation = Path(tempfile.mkdtemp(prefix="invocation_", dir=history))
    source, paths, cohort = checked["source"], checked["paths"], checked["cohort"]
    argv = engine.source_argv(checked["data_root"], source)
    argv[argv.index("--openai-sdk-timeout-seconds") + 1] = str(timeout_seconds)
    argv.append("--resume-prompt-build")
    identity = {"method": METHOD + "_recovery", "original_run_fingerprint": checked["manifest"]["run_fingerprint"],
        "original_manifest_sha256": engine.file_hash(run_dir / "fresh_manifest.json"),
        "recovery_code_sha256": own_hashes(), "frozen_code_sha256": engine.code_hashes(),
        "frozen_source_snapshot_sha256": checked["source_snapshot"]["source_snapshot_sha256"],
        "previous_checkpoint_sha256": checked["checkpoint_hashes"], "cohort": cohort,
        "data_root": str(checked["data_root"]), "source_argv": argv,
        "retrieval_attempt_timeout_seconds": timeout_seconds, "retrieval_attempts": 2,
        "retrieval_rate_policy": driver.retrieval_policy(),
        "timeout_policy": deferred_timeouts.runtime_policy(),
        "application_uses_dataset_abstention_labels": True, "label_blind_end_to_end": False}
    manifest = {"identity": identity, "run_fingerprint": engine.digest(identity), "outcome": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "stages": {}, "invocation_dir": str(invocation)}

    def save():
        engine.write_json(invocation / "recovery_manifest.json", manifest)
        engine.write_json(run_dir / "recovery_manifest.json", manifest)

    def check_code_and_data():
        from evaluation import run_eval
        require(engine.code_hashes() == identity["frozen_code_sha256"], "Frozen evaluation code changed during recovery")
        require(run_eval._source_provenance(engine.ROOT)["source_snapshot_sha256"]
                == identity["frozen_source_snapshot_sha256"],
                "Frozen Web source snapshot changed during recovery")
        require(own_hashes() == identity["recovery_code_sha256"], "Recovery code changed during execution")
        require(engine.file_hash(run_dir / "fresh_manifest.json") == identity["original_manifest_sha256"],
                "Original fresh manifest changed")
        require({name: engine.file_hash(checked["data_root"] / name) for name in engine.RAW_FILES}
                == cohort["metadata_sha256"], "Raw data changed during recovery")

    save()
    print(f"[recovery] Reusing {len(checked['rows'])}/{QUESTION_COUNT} verified prompt checkpoints; "
          f"pending={QUESTION_COUNT - len(checked['rows'])}; attempt_limit={timeout_seconds:g}s", flush=True)
    print("[recovery] diagnostics=" + str(invocation), flush=True)
    # Snapshot metadata before run_eval updates its invocation/runtime records.
    metadata = [run_dir / "fresh_manifest.json", source / "run_args.json",
                source / "prompt_rows.jsonl", source / "prompt_build_summary.json",
                *sorted((source / "runtime_inputs").glob("*.json")),
                *sorted(source.glob("retrieval_*.json"))]
    for path in metadata:
        if path.is_file():
            destination = invocation / "previous_metadata" / path.relative_to(run_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    original_verify_source = engine.verify_source
    engine.verify_source = lambda run_source_path, run_cohort: verify_recovered_source(
        engine, run_source_path, run_cohort, checked["identity"]["source_argv"])
    try:
        for stage in engine.STAGES:
            check_code_and_data()
            manifest["active_stage"] = stage
            save()
            print("[recovery] Starting " + stage, flush=True)
            if stage == "source":
                try:
                    run_source(driver, checked, argv, invocation)
                finally:
                    artifacts = engine.tree_hashes(invocation, allow_symlinks=True)
                    artifacts.pop("recovery_manifest.json", None)
                    manifest["source_recovery_artifacts"] = artifacts
                    save()
                engine.verify_source(source, cohort)
            else:
                fresh_enterprise_stages.run_stage(stage, source=source, destination=paths[stage],
                    **{name: paths[name] for name in ("v11", "v13", "v17")})
                if stage != "v11":
                    engine.verify_overlay(paths[stage])
            manifest["stages"][stage] = {"outcome": "complete", "files": engine.tree_hashes(paths[stage], allow_symlinks=stage == "source")}
            save()
        check_code_and_data()
        for stage, receipt in manifest["stages"].items():
            require(engine.tree_hashes(paths[stage], allow_symlinks=stage == "source") == receipt["files"],
                    "Finished recovery stage changed: " + stage)
        previous_method = engine.METHOD
        engine.METHOD = identity["method"]
        try:
            metrics = engine.export_final(paths, cohort, manifest["run_fingerprint"])
        finally:
            engine.METHOD = previous_method
        metrics["retrieval_recovery"] = {"original_run_fingerprint": identity["original_run_fingerprint"],
            "reused_prompt_checkpoints": len(checked["rows"]), "recovery_manifest": str(run_dir / "recovery_manifest.json"),
            "retrieval_attempt_timeout_seconds": timeout_seconds}
        engine.write_json(run_dir / "aggregated_metrics.json", metrics)
        manifest.update(outcome="complete", completed_at_utc=datetime.now(timezone.utc).isoformat(),
            final_files={name: engine.file_hash(run_dir / name) for name in ("predictions.jsonl", "aggregated_metrics.json")})
        save()
        print("[recovery] Complete: " + str(run_dir / "aggregated_metrics.json"), flush=True)
    except BaseException as exc:
        manifest.update(outcome="interrupted", error_type=type(exc).__name__)
        if isinstance(exc, deferred_timeouts.BatchTimeout):
            manifest["deferred_timeout_question_ids"] = list(exc.question_ids)
        save()
        print("[recovery] Checkpoints retained. Diagnostics: " + str(invocation), flush=True)
        raise
    finally:
        engine.verify_source = original_verify_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--keys-file", type=Path)
    parser.add_argument("--attempt-timeout-seconds", type=float, default=DEFAULT_ATTEMPT_SECONDS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrapped", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(0 < args.attempt_timeout_seconds <= 7200, "Attempt timeout must be in (0, 7200] seconds")
    project = args.project_root.expanduser().resolve()
    if project.name == CODE_DIRECTORY:
        project = project.parent
    run_dir = select_run(project, args.run_dir)
    driver = load_driver(project)
    from web_medium_p8_recovery_code.validation import validate
    checked = validate(driver.engine, run_dir)
    print("[recovery] run_dir=" + str(run_dir), flush=True)
    print(f"[recovery] verified_checkpoints={len(checked['rows'])}/{QUESTION_COUNT}", flush=True)
    if args.dry_run:
        print("[recovery] Validation passed; no files changed or model requests made", flush=True)
        return 0
    keys = args.keys_file
    launch_path = run_dir.parent / "launch.json"
    if keys is None and launch_path.is_file():
        launch = read_json(launch_path)
        if launch.get("output_dir") == str(run_dir) and isinstance(launch.get("keys_file"), str):
            keys = Path(launch["keys_file"])
    keys = (keys or project / "keys_pool/set_keys.sh").expanduser().resolve()
    require(keys.is_file(), "Missing credential script; use --keys-file PATH: " + str(keys))
    if not args.bootstrapped:
        logs = run_dir / "recovery_launch_logs"
        logs.mkdir(exist_ok=True)
        log_dir = Path(tempfile.mkdtemp(prefix="launch_", dir=logs))
        print("[recovery] console_log=" + str(log_dir / "console.log"), flush=True)
        options = ["--project-root", str(project), "--run-dir", str(run_dir), "--keys-file", str(keys),
                   "--attempt-timeout-seconds", str(args.attempt_timeout_seconds)]
        env = os.environ.copy()
        env["KEYS_FILE"] = str(keys)
        with (log_dir / "console.log").open("x", encoding="utf-8") as log:
            result = run_logged(["bash", "-c", BOOTSTRAP, "web-medium-recovery", str(keys),
                sys.executable, str(Path(__file__).resolve()), *options],
                cwd=project / CODE_DIRECTORY, env=env, log=log)
        return result if result >= 0 else 128 - result
    with (run_dir / "recovery.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another recovery process is using this run")
        checked = validate(driver.engine, run_dir)
        execute(driver, checked, run_dir, args.attempt_timeout_seconds)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[recovery] Interrupted; completed checkpoints retained", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except Exception as exc:
        print("[recovery] ERROR: " + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
