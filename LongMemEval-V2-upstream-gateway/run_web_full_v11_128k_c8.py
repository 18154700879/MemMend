#!/usr/bin/env python3
"""Run the frozen v11 recipe over EVERY question in a saved Web run.

Fresh v5/v6 generation -> v9 -> v10 -> UNKNOWN recovery -> fixed v11 merge.
No local pilot outputs, fixed question IDs, new retrieval, or grade-based routing.
Completed stages are immutable on resume, including their failed model requests.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.enterprise_generation_snapshot import GenerationSnapshot, MultiGenerationSnapshot
from evaluation.prompt_checkpoints import atomic_write_json, atomic_write_jsonl, file_sha256, payload_sha256, require
from evaluation.replay_reader import _check_saved_run, load_rows
from evaluation.harness import utc_now_iso

METHOD = "web_full_saved_evidence_v11_v5_128k_c8"
SOURCE_NAME = "upstream_gateway_web_prefilter_top10_20260901_130444"
STAGE_DIRS = {"v5": "01_blind_v5", "v6": "02_facts_v6", "v9": "03_pairwise_v9",
              "v10": "04_multiple_v10", "recovery": "05_unknown_v11"}
LAUNCHER = "run_web_full_v11_128k_c8.py"


def log_phase(name):
    print(json.dumps({"phase": name, "timestamp": utc_now_iso()}), flush=True)


def private_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    require(spec is not None and spec.loader is not None, "Missing full-run dependency: " + filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_stages():
    # Load the frozen c8 recipe privately, then use Web protocols and domain
    # validation. No Enterprise source, settings or result is rewritten.
    reference = private_module("run_enterprise_full_v11_128k_c8.py", "_web_full_reference")
    stages = reference.make_stages()
    from functools import partial
    from evaluation.web_full_stage import run_stage
    from memory_modules.web_saved_reader_v11 import make_protocols
    protocols = make_protocols()
    dependencies = tuple(sorted({LAUNCHER, "evaluation/web_full_stage.py",
        "memory_modules/web_saved_reader_v11.py",
        *(name for stage in stages.values() for name in stage.engine.METHOD_FILES)}))
    for name, stage in stages.items():
        stage.protocol = protocols[name]
        spec = stage.engine
        spec.protocol = protocols[name]
        spec.METHOD = protocols[name].METHOD
        spec.SOURCE_NAME = stage.SOURCE_NAME = SOURCE_NAME
        spec.__file__ = str(ROOT / LAUNCHER)
        spec.METHOD_FILES = dependencies
        spec.run_pilot = partial(run_stage, spec)
        spec._run_pilot = partial(run_stage, spec)
    # BoundReferences reconstructs v9 inputs using these same private Web
    # protocols. Its exact-score priority remains v9 -> v6 -> v5.
    stages["v10"].previous_protocol = protocols["v9"]
    return stages


def indexed(path):
    values = load_rows(path)
    result = {row["question_id"]: row for row in values}
    require(len(result) == len(values), "Duplicate question IDs: " + str(path))
    return result


def tree_hashes(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink(), "Linked output is not supported: " + str(path))
        if path.is_file():
            result[str(path.relative_to(directory))] = file_sha256(path)
    return result


def verify_tree(directory, expected):
    require(tree_hashes(directory) == expected, "Completed stage changed; use a new output directory: " + str(directory))


@contextmanager
def shared_stage(stack, directory):
    lock = stack.enter_context((directory.parent / (directory.name + ".lock")).open("a"))
    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    yield


def effective(row):
    if row.get("candidate_score") is not None:
        require(row["status"] == "correction_proposed" and type(row["candidate_score"]) is bool,
                "Invalid effective candidate")
        return row["candidate_answer"], row["candidate_score"]
    return row["baseline_answer"], row["baseline_score"]


def comparison(rows, records, prompts):
    require(len(rows) == len(records) and {r["question_id"] for r in rows} == set(records),
            "Full output does not cover every source question")
    groups = {"all_web": set(records)}
    for qid, prompt in prompts.items():
        group = "all_abs" if prompt.get("is_abstention_problem") is True else "all_normal"
        groups.setdefault(group, set()).add(qid)
        groups.setdefault("category:" + str(prompt.get("category", "unknown")), set()).add(qid)
    reports = {}
    for name, ids in groups.items():
        subset = [row for row in rows if row["question_id"] in ids]
        final_scores = {r["question_id"]: effective(r)[1] for r in subset}
        entry = {"count": len(subset), "final_correct": sum(final_scores.values()),
                 "final_accuracy": sum(final_scores.values()) / len(subset)}
        for baseline in ("original", "v9"):
            old = {r["question_id"]: (bool(records[r["question_id"]]["score_bool"] and not
                records[r["question_id"]]["is_unknown"]) if baseline == "original" else r["baseline_score"]) for r in subset}
            improved = [qid for qid in old if final_scores[qid] and not old[qid]]
            regressed = [qid for qid in old if old[qid] and not final_scores[qid]]
            entry["vs_" + baseline] = {"baseline_correct": sum(old.values()),
                "baseline_accuracy": sum(old.values()) / len(subset), "improved": len(improved),
                "regressed": len(regressed), "net_correct_change": len(improved) - len(regressed),
                "improved_ids": improved, "regressed_ids": regressed}
        reports[name] = entry
    return reports


def _run_full(source, destination, stages, records, prompts, identity, manifest, verify_inputs):
    paths = {name: destination / folder for name, folder in STAGE_DIRS.items()}
    selected = {"all_web": list(records.values())}
    stage_results = {}
    manifest_path = destination / "full_manifest.json"

    def stage(name, callback, recovery_ids=None):
        verify_inputs()
        path = paths[name]
        saved = manifest["stages"].get(name)
        if saved is not None:
            verify_tree(path, saved["files_sha256"])
            print(f"[web-full-v11] {name}: retained completed stage", flush=True)
        else:
            # A process may exit after finishing its stage but before saving the
            # pipeline receipt. Do not resample that completed stage on restart.
            stage_manifest = path / "pilot_manifest.json"
            already_complete = False
            if stage_manifest.is_file():
                previous = json.loads(stage_manifest.read_text())
                require(payload_sha256(previous["identity"]) == previous["fingerprint"], "Stage identity corrupted")
                spec = stages[name].engine
                expected_groups = ({"observable_v9_unknown": recovery_ids} if name == "recovery" else
                                   {"all_web": list(records)})
                stage_identity = previous["identity"]
                require(stage_identity["source_files"] == identity["source_files"] and
                        stage_identity["method_sha256"] == identity["method_sha256"], "Stage inputs changed")
                require(stage_identity.get("method") == spec.METHOD and
                        stage_identity.get("launcher_sha256") == file_sha256(ROOT / LAUNCHER) and
                        stage_identity.get("groups") == expected_groups and
                        set(stage_identity.get("selected_inputs", {})) ==
                            {qid for ids in expected_groups.values() for qid in ids},
                        "Interrupted stage method, launcher or selection changed")
                policy = stage_identity.get("runtime_policy", {})
                require(all(policy.get(k) == v for k, v in {
                    "concurrency": spec.CONCURRENCY, "max_completion_tokens": spec.MAX_TOKENS,
                    "request_timeout_seconds": spec.REQUEST_TIMEOUT_SECONDS, "stream": True,
                    "sdk_retries": 0, "transport_attempts_per_invocation": 1, "requires_stop_and_done": True}.items()),
                    "Interrupted stage runtime changed")
                already_complete = previous["invocations"][-1].get("outcome") == "complete"
            if not already_complete:
                log_phase(name + "_starting")
                print(f"[web-full-v11] {name}: running", flush=True)
                callback()
            require((path / "aggregated_metrics.json").is_file(), "Stage metrics missing")
            current = json.loads(stage_manifest.read_text())
            require(current["invocations"][-1].get("outcome") == "complete", "Stage is not complete")
            verify_inputs()
            manifest["stages"][name] = {"run_fingerprint": current["fingerprint"], "files_sha256": tree_hashes(path)}
            atomic_write_json(manifest_path, manifest)
        metrics = json.loads((path / "aggregated_metrics.json").read_text())
        require(metrics["run_fingerprint"] == manifest["stages"][name]["run_fingerprint"], "Stage metrics identity changed")
        stage_results[name] = metrics
        return metrics

    for name in ("v5", "v6"):
        stage(name, lambda name=name: stages[name].engine.run_pilot(run_dir=source, output_dir=paths[name], selection=selected))

    log_phase("v9_generation_snapshot_start")
    with GenerationSnapshot(paths["v6"], source, protocol=stages["v6"].protocol,
            required_method_files=stages["v6"].engine.METHOD_FILES, allowed_launchers=(LAUNCHER,)) as generation:
        log_phase("v9_generation_snapshot_ready")
        stage("v9", lambda: stages["v9"].engine._run_pilot(run_dir=source, output_dir=paths["v9"],
                              dry_run=False, selection=selected, generation=generation))
        generation.assert_unchanged()

    multi, recovery_driver = stages["v10"], stages["recovery"]
    members = {stages[name].protocol.METHOD: (paths[name], stages[name].protocol,
        stages[name].engine.METHOD_FILES, (LAUNCHER,)) for name in ("v5", "v6")}
    log_phase("v10_generation_snapshots_start")
    with ExitStack() as stack:
        generated = stack.enter_context(MultiGenerationSnapshot(members, source))
        log_phase("v10_generation_snapshots_ready")
        stack.enter_context(shared_stage(stack, paths["v9"]))
        log_phase("v10_score_reference_binding_start")
        bound = multi.BoundReferences(generated, [paths[name] for name in ("v9", "v6", "v5")], source)
        log_phase("v10_score_reference_binding_ready")
        multi._active_reference = bound
        recovery_driver._bound = bound
        try:
            stage("v10", lambda: multi.engine._run_pilot(run_dir=source, output_dir=paths["v10"],
                                    dry_run=False, selection=selected, generation=bound))
            stack.enter_context(shared_stage(stack, paths["v10"]))
            log_phase("recovery_reference_validation_start")
            bound.validate_inputs(records, prompts, records)
            log_phase("recovery_reference_validation_ready")
            previous = indexed(paths["v9"] / "candidate_results.jsonl")
            proposals = indexed(paths["v10"] / "candidate_results.jsonl")
            require(set(previous) == set(proposals) == set(records), "Full candidate cohort changed")
            unknown = [qid for qid in records if effective(previous[qid])[0].strip().upper() == "UNKNOWN"]
            reference = {"pipeline_fingerprint": manifest["fingerprint"], "stages": dict(manifest["stages"]),
                "unknown_ids": unknown, "priority": identity["priority"]}
            # Bind only the four preceding stages, making recovery resume stable.
            reference["stages"].pop("recovery", None)
            recovery_driver.engine.protocol.REFERENCE_SHA256 = payload_sha256(reference)
            if unknown:
                stage("recovery", lambda: recovery_driver.engine.run_pilot(run_dir=source, output_dir=paths["recovery"],
                    selection={"observable_v9_unknown": [records[qid] for qid in unknown]}), recovery_ids=unknown)
                with GenerationSnapshot(paths["recovery"], source, protocol=recovery_driver.engine.protocol,
                        required_method_files=recovery_driver.engine.METHOD_FILES, allowed_launchers=(LAUNCHER,)) as recovered:
                    recovered.validate_inputs(records, prompts, unknown)
                recovery = indexed(paths["recovery"] / "candidate_results.jsonl")
                require(set(recovery) == set(unknown), "Recovery subset changed")
            else:
                recovery = {}
                print("[web-full-v11] recovery: no observable UNKNOWN; zero requests", flush=True)
            bound.assert_unchanged()
            rows = recovery_driver.combine_rows(previous, proposals, recovery, prompts)
        finally:
            multi._active_reference = None
            recovery_driver._bound = None
            recovery_driver.engine.protocol.REFERENCE_SHA256 = None

    verify_inputs()
    for name, receipt in manifest["stages"].items():
        verify_tree(paths[name], receipt["files_sha256"])
    costs = {name: metrics["transport"] for name, metrics in stage_results.items()}
    total_requests = sum(c["requests_started"] for c in costs.values())
    metrics = {"method": METHOD, "run_fingerprint": manifest["fingerprint"], "cohorts": comparison(rows, records, prompts),
        "stage_costs": costs, "reader_requests_all_stages": total_requests,
        "origin_counts": dict(Counter(r["origin"] for r in rows)), "unknown_recovery_selected": len(unknown),
        "proposed_revisions": sum(r["candidate_score"] is not None for r in rows), "applied_to_source": False,
        "notes": ["All questions in the saved Web source are included, without fixed pilot IDs or score filtering.",
            "All stages were generated for this Web run; Enterprise and previous Web candidates are not copied into it.",
            "Category and abstention metadata are used only for reporting, not Reader routing or prompts.",
            "Both original-source and effective-full-v9 baselines are reported. This is not a held-out evaluation.",
            "All stage costs, failed requests and fallback answers remain included. The text guard does not verify semantic entailment.",
            "Predictions are written separately; original source answers, scores and retrieval are preserved."]}
    predictions = [{"question_id": r["question_id"], "answer": effective(r)[0], "score_bool": effective(r)[1],
                    "origin": r["origin"], "baseline_v9_answer": r["baseline_answer"],
                    "baseline_v9_score": r["baseline_score"]} for r in rows]
    atomic_write_jsonl(destination / "candidate_results.jsonl", rows)
    atomic_write_jsonl(destination / "predictions.jsonl", predictions)
    atomic_write_json(destination / "aggregated_metrics.json", metrics)
    manifest.update(outcome="complete", completed_at_utc=utc_now_iso(),
        final_files={name: file_sha256(destination / name) for name in
                     ("candidate_results.jsonl", "predictions.jsonl", "aggregated_metrics.json")})
    atomic_write_json(manifest_path, manifest)
    print(json.dumps({"output_dir": str(destination), "cohorts": metrics["cohorts"],
                      "reader_requests_all_stages": total_requests}, ensure_ascii=False, indent=2), flush=True)
    return metrics


def run_full(source_run, output_dir, *, dry_run=False, expected_questions=240):
    source, destination = Path(source_run).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    require(not destination.is_relative_to(source) and not source.is_relative_to(destination),
            "Full output must be separate from the source run")
    require(all((source / name).is_file() for name in
                ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")),
            "Web saved source requires per_question.jsonl, prompt_rows.jsonl and run_args.json: " + str(source))
    require(json.loads((source / "run_args.json").read_text()).get("domain") == "web",
            "Web full run requires an original Web source; other domains are excluded")
    stages = make_stages()
    source_hashes = {name: file_sha256(source / name) for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}
    records, prompts = indexed(source / "per_question.jsonl"), indexed(source / "prompt_rows.jsonl")
    _check_saved_run(list(records.values()), list(prompts.values()))
    require(len(records) == expected_questions and expected_questions > 0,
            f"Expected {expected_questions} Web questions, found {len(records)}; refusing a partial source")
    require(set(records) == set(prompts), "Source/prompt IDs differ")
    hashes = {name: file_sha256(ROOT / name) for name in stages["v5"].engine.METHOD_FILES}
    identity = {"method": METHOD, "domain": "web", "source_run": str(source), "source_files": source_hashes,
        "reference_recipe": "enterprise_full_saved_evidence_v11_v5_128k_c8",
        "protocol_adaptation": "application_domain_wording_only",
        "selection_and_merge_rules": "frozen_reference_recipe_unchanged",
        "method_sha256": hashes, "selected_ids": list(records), "expected_questions": expected_questions,
        "selection": "every_saved_web_question_without_score_or_category_filtering",
        "priority": ["valid_v11_recovery", "accepted_v10_enrichment", "v9_retained"],
        "stage_runtime": {name: {"max_tokens": s.engine.MAX_TOKENS, "concurrency": s.engine.CONCURRENCY,
            "deadline_seconds": s.engine.REQUEST_TIMEOUT_SECONDS} for name, s in stages.items()}}
    fingerprint = payload_sha256(identity)

    def verify_inputs():
        require(all(file_sha256(source / name) == value for name, value in source_hashes.items()), "Source changed")
        require(all(file_sha256(ROOT / name) == value for name, value in hashes.items()), "Full-run method changed")

    manifest_path = destination / "full_manifest.json"
    if dry_run:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            require(manifest.get("fingerprint") == fingerprint and payload_sha256(manifest["identity"]) == fingerprint,
                    "Full resume identity changed; choose a new output directory")
            for name, receipt in manifest["stages"].items():
                verify_tree(destination / STAGE_DIRS[name], receipt["files_sha256"])
        elif destination.exists():
            require(not any(destination.iterdir()), "New full output must be empty")
        plans = {name: stages[name].engine.run_pilot(run_dir=source,
            output_dir=destination / STAGE_DIRS[name], dry_run=True,
            selection={"all_web": list(records.values())}) for name in ("v5", "v6")}
        verify_inputs()
        plan = {"method": METHOD, "fingerprint": fingerprint, "source_run": str(source), "output_dir": str(destination),
            "selected_questions": len(records), "all_abs": sum(p.get("is_abstention_problem") is True for p in prompts.values()),
            "all_normal": sum(p.get("is_abstention_problem") is not True for p in prompts.values()),
            "preflight_skips": {name: p["preflight_skips"] for name, p in plans.items()},
            "stage_runtime": identity["stage_runtime"], "stages": list(STAGE_DIRS), "retrieval_reused": True,
            "historical_pilot_outputs_required": False, "downstream_request_counts": "depend on preceding complete model answers",
            "dry_run": True, "model_requests": 0}
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return plan
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            require(manifest.get("fingerprint") == fingerprint and payload_sha256(manifest["identity"]) == fingerprint,
                    "Full resume identity changed; choose a new output directory")
            if manifest.get("outcome") == "complete":
                verify_inputs()
                for name, receipt in manifest["stages"].items():
                    verify_tree(destination / STAGE_DIRS[name], receipt["files_sha256"])
                require(all(file_sha256(destination / name) == h for name, h in manifest["final_files"].items()),
                        "Completed full output changed")
                print("[web-full-v11] complete; no model or Judge requests", flush=True)
                return json.loads((destination / "aggregated_metrics.json").read_text())
        else:
            require(not destination.exists() or not any(destination.iterdir()), "New full output must be empty")
            destination.mkdir(parents=True, exist_ok=True)
            manifest = {"identity": identity, "fingerprint": fingerprint, "created_at_utc": utc_now_iso(),
                        "outcome": "running", "stages": {}}
            atomic_write_json(manifest_path, manifest)
        return _run_full(source, destination, stages, records, prompts, identity, manifest, verify_inputs)


def bootstrap(argv):
    keys = Path(os.environ.get("KEYS_FILE", ROOT / "keys_pool/set_keys.sh")).expanduser()
    if not keys.is_absolute():
        keys = Path.cwd() / keys
    require(keys.is_file(), "Set KEYS_FILE to the existing Reader/Judge credentials script")
    command = r'''
set +x
set -eo pipefail
if ! source "$1" >/dev/null 2>&1; then
  set +x
  echo 'ERROR: failed to load Reader/Judge credentials' >&2
  exit 1
fi
set +x
set +u
if [ -z "$READER_API_KEYS" ]; then export READER_API_KEYS="$OPENAI_API_KEYS"; fi
if [ -z "$READER_API_KEY" ]; then export READER_API_KEY="$OPENAI_API_KEY"; fi
if [ -z "$EVALUATOR_API_KEYS" ]; then export EVALUATOR_API_KEYS="$OPENAI_API_KEYS"; fi
if [ -z "$EVALUATOR_API_KEY" ]; then export EVALUATOR_API_KEY="$OPENAI_API_KEY"; fi
export READER_API_KEYS READER_API_KEY EVALUATOR_API_KEYS EVALUATOR_API_KEY
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$2" "$3" --bootstrapped "${@:4}"
'''
    raise SystemExit(subprocess.run(["bash", "-c", command, "web-full-v11", str(keys),
        sys.executable, str(ROOT / LAUNCHER), *argv], cwd=Path.cwd()).returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=ROOT / "runs" / SOURCE_NAME)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-questions", type=int, default=240)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrapped", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.dry_run and not args.bootstrapped:
        bootstrap(sys.argv[1:])
    run_full(args.source_run, args.output_dir, dry_run=args.dry_run, expected_questions=args.expected_questions)


engine = sys.modules[__name__]


if __name__ == "__main__":
    main()
