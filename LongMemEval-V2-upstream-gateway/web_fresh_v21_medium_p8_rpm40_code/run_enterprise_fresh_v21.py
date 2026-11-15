#!/usr/bin/env python3
"""Fresh Web medium retrieval and the v11/v13/v17/v21 correction recipe.

No historical run is an input. The final correction application still uses the
dataset abstention category, as did the accepted development recipe. This is a
fresh replication of that stratified experiment, not a label-blind benchmark.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
METHOD = "web_fresh_retrieval_stratified_v21_medium"
GATEWAY = "https://aigc.sankuai.com/v1/openai/native"
STAGES = {"source": "00_source", "v11": "01_full_v11", "v13": "02_v13",
          "v17": "03_v17", "v21": "04_v21"}
RAW_FILES = ("questions.jsonl", "trajectories.jsonl", "haystacks/lme_v2_medium.json")
CODE_GLOBS = ("run_*.py", "evaluation/**/*.py", "memory_modules/**/*.py",
              "data/*.py", "analysis/*.py", "leaderboard/*.py",
              "memory_modules/assets/**/*.md", "evaluation/memory_configs/*.json",
              "run_*foreground.sh", "requirements.txt", "pyproject.toml")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    from evaluation.prompt_checkpoints import payload_sha256
    return payload_sha256(value)


def file_hash(path):
    with Path(path).open("rb") as handle:
        result = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    from evaluation.prompt_checkpoints import atomic_write_json
    atomic_write_json(Path(path), value)


def indexed(path):
    from data.public_data import read_jsonl
    rows = read_jsonl(Path(path))
    ids = [row.get("question_id") for row in rows]
    require(all(isinstance(qid, str) and qid for qid in ids)
            and len(set(ids)) == len(ids), "Invalid or duplicate output question IDs")
    return dict(zip(ids, rows))


def code_hashes():
    paths = {path for pattern in CODE_GLOBS for path in ROOT.glob(pattern) if path.is_file()}
    return {str(path.relative_to(ROOT)): file_hash(path) for path in sorted(paths)}


def tree_hashes(directory, *, allow_symlinks=False):
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), "Missing or linked stage directory")
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            require(allow_symlinks, "Linked correction stage artifact is not supported")
            # The retriever's sandbox intentionally links trajectories/images
            # and Python shims. Bind the links without traversing outside this
            # run; bytes actually supplied to models are saved in prompt rows.
            result[str(path.relative_to(directory))] = {"symlink_target": os.readlink(path)}
            continue
        if path.is_file():
            result[str(path.relative_to(directory))] = file_hash(path)
    return result


def preflight(data_root):
    """Validate every Web question and its medium trajectory/image inputs."""
    from data.public_data import (load_trajectories, prepare_runtime_haystack,
                                  prepare_runtime_questions)
    from evaluation.qa_eval_metrics import eval_name
    data_root = Path(data_root).resolve()
    for name in RAW_FILES:
        require((data_root / name).is_file(), "Missing raw dataset file: " + str(data_root / name))
    questions = prepare_runtime_questions(data_root=data_root, domain="web", question_ids=None, limit=None)
    ids = [row["id"] for row in questions]
    require(all(isinstance(qid, str) and qid for qid in ids)
            and len(ids) == len(set(ids)) == 240, "Expected all 240 unique Web questions")
    groups = {row["id"]: eval_name(row["eval_function"]) == "llm_abstention_checker" for row in questions}
    require(sum(groups.values()) == 72, "Expected 72 abstention and 168 ordinary Web questions")
    question_images = set()
    for row in questions:
        question = row.get("question")
        if isinstance(question, dict):
            image = question.get("image")
            require(isinstance(image, str) and Path(image).is_file(),
                    "Missing Web question image for " + row["id"])
            question_images.add(image)
    haystack = prepare_runtime_haystack(data_root=data_root, tier="medium", selected_questions=questions)
    require(set(haystack) == set(ids), "Web medium haystack coverage differs")
    trajectories = load_trajectories(data_root)
    selected_trajectories, screenshots = set(), set()
    for qid, values in haystack.items():
        require(values and len(values) == len(set(values)), "Empty or duplicate trajectory pool for " + qid)
        for tid in values:
            require(tid in trajectories and trajectories[tid].get("domain") == "web",
                    "Missing or cross-domain trajectory: " + tid)
            selected_trajectories.add(tid)
    for tid in selected_trajectories:
        states = trajectories[tid].get("states")
        require(isinstance(states, list) and states, "Missing states for trajectory " + tid)
        for state in states:
            require(isinstance(state, dict), "Invalid trajectory state")
            image = state.get("screenshot")
            if image is not None:
                require(isinstance(image, str) and image, "Invalid screenshot path")
                path = data_root / image
                require(path.is_file(), "Missing Web screenshot: " + str(path))
                screenshots.add(image)
    return {"domain": "web", "tier": "medium", "questions": 240,
            "abstention": 72, "ordinary": 168, "question_ids": sorted(ids),
            "abstention_ids": sorted(qid for qid, value in groups.items() if value),
            "metadata_sha256": {name: file_hash(data_root / name) for name in RAW_FILES},
            "web_trajectories": len(selected_trajectories), "screenshots_checked": len(screenshots),
            "question_images_checked": len(question_images),
            "image_validation": "all_referenced_paths_exist; actual_supplied_images_bound_in_saved_prompts"}


def source_argv(data_root, output_dir):
    """Explicit settings prevent shell defaults from selecting another method."""
    options = {
        "data-root": str(data_root), "output-dir": str(output_dir), "domain": "web", "tier": "medium",
        "method": "agentrunbook_c_v2", "c-v2-navigation-mode": "semantic_top10",
        "c-v2-prefilter-max-trajectory-chars": 16000, "c-v2-prefilter-batch-size": 8,
        "prompt-build-max-workers": 8, "memory-context-max-tokens": 200000,
        "reader-model": "userprofile_reader_2", "reader-base-url": GATEWAY,
        "reader-api-keys-env": "READER_API_KEYS", "reader-api-key-env": "READER_API_KEY",
        "reader-temperature": 0.6, "reader-top-p": 0.95, "reader-top-k": 20,
        "reader-max-concurrent-requests": 8, "reader-timeout-seconds": 450, "max-completion-tokens": 20000,
        "embedding-model": "userprofile_gotchas", "embedding-base-url": GATEWAY,
        "embedding-api-keys-env": "EMBEDDING_API_KEYS", "embedding-api-key-env": "EMBEDDING_API_KEY",
        "openai-sdk-model": "gpt-5.4-mini", "openai-sdk-base-url": GATEWAY,
        "openai-sdk-api-keys-env": "RETRIEVAL_AGENT_API_KEYS", "openai-sdk-api-key-env": "RETRIEVAL_AGENT_API_KEY",
        "openai-sdk-reasoning-effort": "xhigh", "openai-sdk-timeout-seconds": 3600,
        "openai-sdk-max-retries": 2, "openai-sdk-api-max-retries": 1, "openai-sdk-max-turns": "none",
        "openai-sdk-tool-timeout-seconds": 30, "openai-sdk-max-tool-output-chars": 24000,
        "openai-sdk-context-soft-chars": 500000, "openai-sdk-context-hard-chars": 750000,
        "openai-sdk-context-recent-tool-outputs": 4, "openai-sdk-context-receipt-chars": 1200,
        "evaluator-model": "gpt-5.2", "evaluator-base-url": GATEWAY,
        "evaluator-api-keys-env": "EVALUATOR_API_KEYS", "evaluator-api-key-env": "EVALUATOR_API_KEY",
        "evaluator-reasoning-effort": "medium", "evaluator-max-completion-tokens": 4096,
        "evaluator-timeout-seconds": 43200,
    }
    argv = [item for key, value in options.items() for item in ("--" + key, str(value))]
    return argv + ["--reader-enable-thinking", "--c-v2-focused-search", "--c-v2-memory-output-tool",
                   "--c-v2-query-image-input"]


def validate_source_options(argv):
    from evaluation import run_eval
    previous = sys.argv
    try:
        sys.argv = ["evaluation.run_eval", *argv]
        args = run_eval.parse_args()
        require(args.domain == "web" and args.method == "agentrunbook_c_v2",
                "Fresh source must use the Web AgentRunbook-C v2 method")
        require(args.tier == "medium", "Medium entry requires the medium haystack")
        config = run_eval.build_memory_config(args, Path(args.data_root))
        params = config["memory_params"]
        require(params["navigation_mode"] == "semantic_top10"
                and params["hybrid_prefilter_params"]["top_k"] == 10
                and not params["hybrid_prefilter_params"].get("label_aware")
                and all(params.get(key) for key in ("focused_search", "memory_output_tool", "query_image_input")),
                "Fresh retrieval configuration differs")
        require(not args.resume_prompt_build and not args.question_ids and args.limit is None,
                "Fresh source must select the whole domain without resume")
        return config
    finally:
        sys.argv = previous


def run_source(argv):
    from evaluation import fresh_enterprise_reader, run_eval
    restore = fresh_enterprise_reader.install()
    previous = sys.argv
    try:
        sys.argv = ["evaluation.run_eval", *argv]
        run_eval.main()
    finally:
        sys.argv = previous
        restore()


def verify_source(source, cohort):
    records, prompts = indexed(source / "per_question.jsonl"), indexed(source / "prompt_rows.jsonl")
    require(set(records) == set(prompts) == set(cohort["question_ids"]),
            "Fresh source coverage differs from 240 raw Web questions")
    saved_args = read_json(source / "run_args.json")
    require(isinstance(saved_args, dict) and saved_args.get("domain") == "web",
            "Fresh source did not run Web questions")
    provenance = read_json(source / "runtime_inputs" / "run_provenance.json")
    invocations = provenance.get("invocations") if isinstance(provenance, dict) else None
    require(isinstance(invocations, list) and len(invocations) == 1
            and isinstance(invocations[0], dict)
            and all(invocations[0].get(name) == value for name, value in
                    (("domain", "web"), ("tier", "medium"), ("method", "agentrunbook_c_v2"))),
            "Fresh source provenance differs from the full Web medium run")
    abs_ids = {qid for qid, row in prompts.items() if row.get("is_abstention_problem") is True}
    require(abs_ids == set(cohort["abstention_ids"]), "Fresh source question groups differ")
    require(all(type(row.get("score_bool")) is bool and type(row.get("is_unknown")) is bool
                for row in records.values()), "Fresh source scores are incomplete")
    return records, prompts


def verify_overlay(directory):
    manifest = read_json(directory / "v12_manifest.json")
    require(manifest.get("outcome") == "complete" and manifest["invocations"][-1].get("outcome") == "complete",
            "Incomplete correction stage")
    require(digest(manifest["identity"]) == manifest["fingerprint"], "Correction fingerprint differs")
    files = tree_hashes(directory)
    files.pop("v12_manifest.json")
    require(files == manifest["output_files"], "Correction stage artifact hashes differ")
    return manifest


def export_final(paths, cohort, fingerprint):
    from evaluation.prompt_checkpoints import atomic_write_jsonl
    records, prompts = verify_source(paths["source"], cohort)
    manifest = verify_overlay(paths["v21"])
    selected = manifest["identity"]["inputs"]["web"]["selected"]
    predictions = indexed(paths["v21"] / "predictions.jsonl")
    candidates = indexed(paths["v21"] / "candidate_results.jsonl")
    require(set(selected) == set(predictions) == set(candidates) == set(records),
            "Final Web coverage differs")
    abs_ids = set(cohort["abstention_ids"])
    for qid, row in predictions.items():
        candidate = candidates[qid]
        require(row.get("domain") == "web" and isinstance(row.get("answer"), str)
                and type(row.get("score_bool")) is bool, "Invalid final Web prediction")
        require((row["answer"], row["score_bool"]) == (candidate["applied_answer"], candidate["applied_score"]),
                "Prediction is not the applied candidate")
        prefix = "final" if qid in abs_ids else "baseline"
        require((row["answer"], row["score_bool"]) == (candidate[prefix + "_answer"], candidate[prefix + "_score"]),
                "Stratified application policy differs")
    def count(ids):
        ids = list(ids)
        correct = sum(predictions[qid]["score_bool"] for qid in ids)
        return {"count": len(ids), "correct": correct, "accuracy": correct / len(ids)}
    scores = {"web": count(predictions), "abstention": count(abs_ids),
              "ordinary": count(set(predictions) - abs_ids)}
    prior_metrics = read_json(paths["v21"] / "aggregated_metrics.json")["cohorts"]["web"]
    for group, original in (("web", "full"), ("abstention", "abstention")):
        require(all(scores[group][key] == prior_metrics[original]["final"][key] for key in ("count", "correct")),
                "Final score differs from verified stage metrics")
    metrics = {"method": METHOD, "tier": "medium", "run_fingerprint": fingerprint, **scores,
               "fresh_retrieval": True, "historical_predictions_reused": False,
               "application_uses_dataset_abstention_labels": True, "label_blind_end_to_end": False,
               "stage_paths": {key: str(value) for key, value in paths.items()},
               "notes": ["Fresh Web medium run of the stratified correction recipe; no medium historical target is established.",
                         "Later abstention corrections apply by dataset category; ordinary answers retain this run's v11 result.",
                         "All answers and evidence originate in this run. Identical answers may reuse this run's earlier Judge scores.",
                         "Incomplete first Reader streams produce empty answers, never partial reasoning.",
                         "Raw screenshot files are checked for presence; actual supplied pixels are captured in prompt artifacts."]}
    root = paths["source"].parent
    atomic_write_jsonl(root / "predictions.jsonl", [predictions[qid] for qid in sorted(predictions)])
    write_json(root / "aggregated_metrics.json", metrics)
    return metrics


def runtime_versions():
    versions = {"python": sys.version}
    for name in ("openai", "openai-agents", "httpx", "numpy", "transformers", "Pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run(data_root, output_dir, *, dry_run=False):
    from evaluation import fresh_enterprise_reader, fresh_enterprise_stages
    data_root, output_dir = Path(data_root).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    require(not output_dir.exists(), "Use a NEW output directory; this fresh entry does not resume or overwrite runs")
    require(not data_root.is_relative_to(output_dir) and not output_dir.is_relative_to(data_root),
            "Dataset and output directories must not overlap")
    cohort = preflight(data_root)
    paths = {stage: output_dir / name for stage, name in STAGES.items()}
    argv = source_argv(data_root, paths["source"])
    config = validate_source_options(argv)
    identity = {"method": METHOD, "data_root": str(data_root), "cohort": cohort,
                "code_sha256": code_hashes(), "runtime_versions": runtime_versions(),
                "source_argv": argv, "memory_config": config,
                "fresh_base_reader": fresh_enterprise_reader.runtime_policy(),
                "correction_reader": {"concurrency": 8, "thinking": True, "timeout_seconds": 450,
                    "v11_v5_max_tokens": 131072, "other_stage_max_tokens": 16384},
                "stage_paths": {key: str(path) for key, path in paths.items()},
                "historical_run_inputs": [], "dataset_labels_in_model_messages": False,
                "application_uses_dataset_abstention_labels": True, "label_blind_end_to_end": False}
    fingerprint = digest(identity)
    plan = {"method": METHOD, "output_dir": str(output_dir), "dry_run": dry_run,
            "cohort": {k: v for k, v in cohort.items() if not k.endswith("_ids")},
            "stage_paths": identity["stage_paths"], "fresh_base_reader": identity["fresh_base_reader"],
            "correction_reader": identity["correction_reader"], "retrieval_model": "gpt-5.4-mini",
            "retrieval_attempt_timeout_seconds": 3600,
            "historical_run_inputs": [], "application_uses_dataset_abstention_labels": True,
            "label_blind_end_to_end": False, "run_fingerprint": fingerprint}
    print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
    if dry_run:
        return plan
    for role in ("READER", "RETRIEVAL_AGENT", "EVALUATOR", "EMBEDDING"):
        require(os.environ.get(role + "_API_KEYS") or os.environ.get(role + "_API_KEY"),
                "Missing credentials for " + role)
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = output_dir / "fresh_manifest.json"
    manifest = {"identity": identity, "run_fingerprint": fingerprint, "outcome": "running", "stages": {},
                "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(manifest_path, manifest)
    started = time.monotonic()
    try:
        for stage in STAGES:
            manifest["active_stage"] = stage
            write_json(manifest_path, manifest)
            require(code_hashes() == identity["code_sha256"], "Implementation changed during the run")
            print("[fresh-web] Starting " + stage + ": " + str(paths[stage]), flush=True)
            if stage == "source":
                run_source(argv)
                verify_source(paths[stage], cohort)
            else:
                fresh_enterprise_stages.run_stage(stage, source=paths["source"], destination=paths[stage],
                    **{name: paths[name] for name in ("v11", "v13", "v17")})
                if stage != "v11":
                    verify_overlay(paths[stage])
            manifest["stages"][stage] = {"outcome": "complete", "files": tree_hashes(paths[stage], allow_symlinks=stage == "source")}
            write_json(manifest_path, manifest)
        require({name: file_hash(data_root / name) for name in RAW_FILES} == cohort["metadata_sha256"],
                "Raw dataset metadata changed during the run")
        require(code_hashes() == identity["code_sha256"], "Implementation changed during the run")
        for stage, receipt in manifest["stages"].items():
            require(tree_hashes(paths[stage], allow_symlinks=stage == "source") == receipt["files"],
                    "Finished ancestor changed: " + stage)
        metrics = export_final(paths, cohort, fingerprint)
        manifest.update(outcome="complete", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        wall_seconds=time.monotonic() - started,
                        final_files={name: file_hash(output_dir / name)
                                     for name in ("predictions.jsonl", "aggregated_metrics.json")})
        write_json(manifest_path, manifest)
        print(json.dumps({key: metrics[key] for key in ("tier", "web", "abstention", "ordinary")},
                         indent=2), flush=True)
        print("Fresh Web metrics: " + str(output_dir / "aggregated_metrics.json"), flush=True)
        return metrics
    except BaseException as exc:
        manifest.update(outcome="interrupted", error_type=type(exc).__name__, wall_seconds=time.monotonic() - started)
        write_json(manifest_path, manifest)
        raise


def bootstrap(argv):
    keys = Path(os.environ.get("KEYS_FILE", ROOT / "keys_pool/set_keys.sh")).expanduser().resolve()
    require(keys.is_file(), "Set KEYS_FILE to the existing credential script")
    command = r'''
set +x
set -eo pipefail
source "$1" >/dev/null 2>&1
set +x
set +u
for role in READER RETRIEVAL_AGENT EVALUATOR EMBEDDING; do
  plural="${role}_API_KEYS"; singular="${role}_API_KEY"
  export "$plural=${!plural:-${OPENAI_API_KEYS:-}}"
  export "$singular=${!singular:-${OPENAI_API_KEY:-}}"
done
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LME_EMBEDDING_MODEL=userprofile_gotchas
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy LME_EMBEDDING_TOKENIZER
exec "$2" -u "$3" --bootstrapped "${@:4}"
'''
    raise SystemExit(subprocess.run(["bash", "-c", command, "fresh-web", str(keys), sys.executable,
                                    str(Path(__file__).resolve()), *argv], cwd=ROOT).returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/longmemeval-v2")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate raw data and configuration without model calls")
    parser.add_argument("--bootstrapped", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    # Resolve against caller's CWD before bootstrap switches to the code root.
    data_root, output_dir = args.data_root.expanduser().resolve(), args.output_dir.expanduser().resolve()
    if not args.dry_run and not args.bootstrapped:
        bootstrap(["--data-root", str(data_root), "--output-dir", str(output_dir)])
    run(data_root, output_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
