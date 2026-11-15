#!/usr/bin/env python3
"""Execute the adaptively selected VAR-free, direct-edit chain by exact replay.

Generation has no network client: the executable policy must reproduce every
retained historical prompt and use no unavailable response. Only scoring can
issue new API requests. Prior campaigns and their frozen runtimes stay read-only.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_evimem_mechanisms as base  # noqa: E402

from agents_memory.checkpoint import content_hash  # noqa: E402

ARMS = ["FULL", "NO_VAR", "NO_VAR_DIRECT"]
SCORE_FIELDS = ("metrics", "reference_abstains", "explanation", "protocol")


def prepare(args):
    source, directory = args.source.resolve(), args.directory.resolve()
    parent = base.read(source / "manifest.json")
    if base.read(source / "status.json")["status"] != "complete":
        raise ValueError("The source mechanism campaign must be complete")
    old = parent["identity"]
    if parent["identity_sha256"] != content_hash(old):
        raise ValueError("Source identity changed")
    cfg = base.read(source / "campaign.json")
    checks = dict(old["source_files_sha256"])
    for name in ("manifest.json", "results.jsonl", "scores.jsonl", "report.json"):
        checks[str(source / name)] = base.sha(source / name)
    for name in ("results", "scores"):
        if base.sha(source / f"{name}.jsonl") != parent[f"{name}_sha256"]:
            raise ValueError("Source results or scores changed")
    for path, digest in checks.items():
        if base.sha(path) != digest:
            raise ValueError("Frozen source artifact changed")
    old_runtime = Path(cfg["runtime"])
    for name, digest in old["code_sha256"].items():
        if base.sha(old_runtime / name) != digest:
            raise ValueError("Source runtime changed")
    directory.mkdir(parents=True, exist_ok=False)
    runtime = directory / "runtime"
    shutil.copytree(old_runtime, runtime, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in (
        "scripts/run_evimem_joint.py",
        "src/agents_memory/propmem_quality.py",
        "src/agents_memory/sol_improvement.py",
        "src/agents_memory/evimem_mechanism_controls.py",
        "src/agents_memory/evimem_joint_analysis.py",
    ):
        shutil.copyfile(ROOT / name, runtime / name)
    hashes = {str(p.relative_to(runtime)): base.sha(p) for p in sorted(runtime.rglob("*.py"))}
    base.save(runtime / "source_hashes.json", hashes)
    identity = {
        "schema_version": 1,
        "arms": ARMS,
        "case_ids": old["case_ids"],
        "group_ids": old["group_ids"],
        "budget_calls": 3,
        "model": old["model"],
        "judge_model": old["judge_model"],
        "protocol": {
            **{
                key: old["protocol"][key]
                for key in (
                    "reader_model",
                    "reader_response_model",
                    "reasoning_effort",
                    "max_output_tokens",
                    "judge_model",
                    "judge_response_model",
                    "judge_reasoning_effort",
                    "judge_max_output_tokens",
                )
            },
            "name": "evimem_adaptive_joint_confirmation_20261109_v1",
            "arms": ARMS,
            "budget_calls": 3,
            "primary_comparisons": ["NO_VAR_DIRECT-FULL", "NO_VAR_DIRECT-NO_VAR"],
            "selection": "Adaptive development candidate chosen after four-arm results",
            "reader_execution": "Exact historical response replay through executable direct policy",
        },
        "source_identity_sha256": parent["identity_sha256"],
        "source_directory": str(source),
        "source_inference_identity": old,
        "source_files_sha256": checks,
        "code_sha256": hashes,
        "dataset_mode": "development",
        "kind": "adaptive_joint_confirmation",
        "selection": "Chosen after the four-arm development mechanism experiment",
        "policy": "PG -> AR -> source/format-valid VCR EDIT; no VAR or VCR semantic verifier",
        "execution": "Executable policy, exact historical AR/proposal replay; no new Reader calls",
        "budget": "Same cap of three additional calls; actual usage reported separately",
    }
    base.save(
        directory / "manifest.json",
        {
            "identity": identity,
            "identity_sha256": content_hash(identity),
            "expected_result_rows": len(old["case_ids"]) * len(ARMS),
            "status": "prepared",
        },
    )
    base.save(
        directory / "campaign.json",
        {
            "runtime": str(runtime),
            "workers": cfg["workers"],
            "rpm": cfg["rpm"],
            "bootstrap_draws": 50000,
            "created_at": base.now(),
        },
    )
    print(json.dumps({"status": "prepared", "cases": len(old["case_ids"])}), flush=True)
    return 0


def load(directory):
    directory = Path(directory).resolve()
    manifest = base.read(directory / "manifest.json")
    identity = manifest["identity"]
    config = base.read(directory / "campaign.json")
    if ROOT != Path(config["runtime"]) or content_hash(identity) != manifest["identity_sha256"]:
        raise ValueError("Execution runtime or identity mismatch")
    for name, digest in identity["code_sha256"].items():
        if base.sha(ROOT / name) != digest:
            raise ValueError("Frozen joint code changed")
    for name, digest in identity["source_files_sha256"].items():
        if base.sha(name) != digest:
            raise ValueError("Frozen input artifact changed")
    return directory, config, manifest


def generate(args):
    from agents_memory import evimem_validation_transport as transport
    from agents_memory.evimem_mechanism_controls import _HistoricalReplay, run_without_var

    directory, _, manifest = load(args.directory)
    identity = manifest["identity"]
    old = identity["source_inference_identity"]
    wanted = set(identity["case_ids"])
    inputs = {
        r["case_id"]: r
        for r in base.read_rows(Path(old["source_data"]) / "inputs.jsonl")
        if r["case_id"] in wanted
    }
    original = {}
    for r in base.read_rows(Path(old["source_output"]) / "results.jsonl"):
        if (
            r["case_id"] in wanted
            and r["budget_calls"] == 3
            and r["arm"]
            in {
                "VAR_AR_VCR",
                "VAR_AR",
                "SC",
                "PG",
            }
        ):
            original.setdefault(r["case_id"], {})[r["arm"]] = r
    source = {
        (r["case_id"], r["arm"]): r
        for r in base.read_rows(Path(identity["source_directory"]) / "results.jsonl")
    }
    output, ledger = [], []
    for index, cid in enumerate(identity["case_ids"], 1):
        historical = source[cid, "NO_VAR"]
        stages = historical["diagnostics"]["stage_diagnostics"]
        system, question, behavior = base.context(old, inputs[cid], original[cid])
        clients = {name: _HistoricalReplay(diag["calls"]) for name, diag in stages.items()}

        def replay_client(call_name):
            stage_name, marker, call_index = call_name.rpartition("/call_")
            if (
                not marker
                or stage_name not in clients
                or int(call_index) != len(clients[stage_name].prompts) + 1
            ):
                raise ValueError("Historical replay call sequence changed")
            return clients[stage_name]

        value = run_without_var(
            system,
            question,
            original[cid]["SC"]["answer"],
            original[cid]["PG"]["answer"],
            replay_client,
            identity["model"],
            behavior,
            max_calls_per_arm=3,
            max_output_tokens=2400,
            verify_vcr_edit=False,
        )
        diag = value["diagnostics"]
        if diag["status"] not in base.COMPLETE:
            raise ValueError("Joint replay is not complete")
        removed = 0
        for name, replay in clients.items():
            if replay.mismatch or replay.exhausted:
                raise ValueError("Joint chain needs a changed or unavailable model response")
            remaining = stages[name]["calls"][len(replay.prompts) :]
            if remaining:
                if (
                    name != "VCR_AFTER_AR_NO_VAR"
                    or len(remaining) != 1
                    or remaining[0]["stage"] != "semantic_verification"
                    or diag["stage_diagnostics"][name]["status"] != "accepted_direct"
                ):
                    raise ValueError("Replay omitted a non-verifier call")
                removed = 1
        expected_removed = sum(
            call["stage"] == "semantic_verification"
            for call in stages["VCR_AFTER_AR_NO_VAR"]["calls"]
        )
        if removed != expected_removed:
            raise ValueError("Joint executable policy failed to remove the VCR verifier")
        zero = {**dict.fromkeys(base.USAGE_KEYS, 0), "usage_complete": True}
        if removed:
            number = len(stages["VCR_AFTER_AR_NO_VAR"]["calls"])
            zero = base.usage(
                transport.usage_for_stages(
                    identity["source_directory"],
                    cid,
                    [f"NO_VAR/VCR_AFTER_AR_NO_VAR/call_{number}"],
                )
            )
            if zero["calls"] != 1:
                raise ValueError("Removed verifier cost cannot be identified")
        cost = base.replace_usage(historical["reader_usage"], zero)
        if cost["calls"] != diag["logical_calls"]:
            raise ValueError("Joint executable call count differs from reconstructed cost")
        for arm in ("FULL", "NO_VAR"):
            output.append(source[cid, arm])
        output.append(
            {
                **historical,
                "arm": "NO_VAR_DIRECT",
                "answer": value["answer"],
                "answer_sha256": content_hash(value["answer"]),
                "reader_usage": cost,
                "status": "ok",
                "diagnostics": {
                    **diag,
                    "reader_physical_calls": 0,
                    "omitted_verifier_calls": removed,
                    "joint_eligible": bool(removed),
                    "replay_source_record_sha256": content_hash(historical),
                },
            }
        )
        ledger.append(
            {
                "case_id": cid,
                "omitted_verifier_calls": removed,
                "replayed_calls": cost["calls"],
                "prompt_identity_verified": True,
            }
        )
        if index % 200 == 0:
            print(json.dumps({"replayed_cases": index}), flush=True)
    base.write_rows(directory / "results.jsonl", output)
    base.save(
        directory / "replay_audit.json",
        {
            "identity_sha256": manifest["identity_sha256"],
            "cases": ledger,
            "reader_physical_calls": 0,
            "omitted_verifier_calls": sum(row["omitted_verifier_calls"] for row in ledger),
        },
    )
    manifest.update(
        status="generated",
        completed_result_rows=len(output),
        results_sha256=base.sha(directory / "results.jsonl"),
        replay_audit_sha256=base.sha(directory / "replay_audit.json"),
    )
    base.save(directory / "manifest.json", manifest)
    print(json.dumps({"generated_rows": len(output), "reader_physical_calls": 0}), flush=True)
    return 0


def score(args):
    from run_evimem_validation import infer_question

    from agents_memory import evimem_validation_transport as transport
    from agents_memory.evaluation import JUDGE_PROMPT
    from agents_memory.evimem_validation_scoring import score_answer

    directory, config, manifest = load(args.directory)
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    old, protocol = identity["source_inference_identity"], identity["protocol"]
    if base.sha(directory / "results.jsonl") != manifest["results_sha256"]:
        raise ValueError("Joint answers changed")
    rows = list(base.read_rows(directory / "results.jsonl"))
    if len(rows) != manifest["expected_result_rows"]:
        raise ValueError("Joint result coverage incomplete")
    inputs = {r["case_id"]: r for r in base.read_rows(Path(old["source_data"]) / "inputs.jsonl")}
    targets = {r["case_id"]: r for r in base.read_rows(Path(old["source_data"]) / "targets.jsonl")}
    frozen = {}
    for folder in (old["source_output"], identity["source_directory"]):
        path = Path(folder) / "scores.jsonl"
        for row in base.read_rows(path):
            pair = row["case_id"], row["answer_sha256"]
            value = {name: row[name] for name in SCORE_FIELDS}
            if pair in frozen and frozen[pair][0] != value:
                raise ValueError("Source campaigns disagree on an identical answer")
            frozen[pair] = (
                value,
                {
                    "kind": "frozen_same_answer",
                    "source": str(path),
                    "sha256": identity["source_files_sha256"][str(path)],
                },
            )
    jobs, keys = {}, {}
    for row in rows:
        cid = row["case_id"]
        key = content_hash(
            [
                cid,
                infer_question(inputs[cid]),
                targets[cid],
                row["answer"],
                protocol["judge_model"],
                "locomo",
            ]
        )
        keys[cid, row["arm"]] = key
        jobs[key] = cid, row["answer"]
    checkpoints = directory / "score_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    client = transport.make_client("evaluator", protocol["judge_model"], config["rpm"])

    def work(key, item):
        cid, answer = item
        path = checkpoints / f"{key}.json"
        known = frozen.get((cid, content_hash(answer)))
        if path.exists():
            cached = base.read(path)
            if (
                cached["run_sha256"] != run_sha
                or cached["key"] != key
                or content_hash(cached["value"]) != cached["value_sha256"]
                or (known is not None and cached["value"] != known[0])
            ):
                raise ValueError("Joint score checkpoint identity mismatch")
            return cached
        if known is not None:
            value, provenance = known
        else:
            question, target = infer_question(inputs[cid]), targets[cid]
            reference = target["reference"]
            if type(reference) in (int, float) and math.isfinite(reference):
                if JUDGE_PROMPT.format(
                    query=question, expected=reference, retrieved=answer
                ) != JUDGE_PROMPT.format(query=question, expected=str(reference), retrieved=answer):
                    raise ValueError("Reference normalization changed the Judge prompt")
                reference = str(reference)
            bound = transport.bound_client(
                client,
                directory,
                run_sha,
                cid,
                "JUDGE/" + key,
                protocol["judge_model"],
                protocol["judge_reasoning_effort"],
                protocol["judge_max_output_tokens"],
                response_model=protocol["judge_response_model"],
            )
            value = score_answer(
                question,
                reference,
                answer,
                benchmark="locomo",
                category=target["category"],
                native_id=target["native_id"],
                client=bound,
                model=protocol["judge_model"],
                max_output_tokens=protocol["judge_max_output_tokens"],
            )
            provenance = {"kind": "new_judge_request"}
        record = {
            "run_sha256": run_sha,
            "key": key,
            "value": value,
            "value_sha256": content_hash(value),
            "provenance": provenance,
        }
        base.save(path, record)
        return record

    values, errors = {}, []
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(work, key, item): key for key, item in jobs.items()}
        for count, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            try:
                values[key] = future.result()
            except Exception as exc:
                errors.append({"key": key, "error_type": type(exc).__name__})
            if count % 200 == 0 or count == len(futures):
                print(
                    json.dumps(
                        {"scored_unique": count, "total_unique": len(jobs), "errors": len(errors)}
                    ),
                    flush=True,
                )
    scored = []
    for row in rows:
        key = keys[row["case_id"], row["arm"]]
        if key not in values:
            continue
        entry = values[key]
        scored.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "case_id",
                        "group_id",
                        "arm",
                        "budget_calls",
                        "answer_sha256",
                        "vcr_eligible",
                    )
                },
                **entry["value"],
                "status": "ok",
                "score_key": key,
                "score_provenance": entry["provenance"],
            }
        )
    base.write_rows(directory / "scores.jsonl", scored)
    complete = not errors and len(scored) == manifest["expected_result_rows"]
    transport.write_physical_usage(directory)
    manifest.update(
        status="judged" if complete else "partial",
        scoring_errors=errors,
        completed_score_rows=len(scored),
        scores_sha256=base.sha(directory / "scores.jsonl"),
        score_provenance_counts=dict(Counter(v["provenance"]["kind"] for v in values.values())),
    )
    base.save(directory / "manifest.json", manifest)
    if not complete:
        raise RuntimeError("Incomplete scoring: failed requests are not assigned zero")
    return 0


def analyze(args):
    from agents_memory.evimem_joint_analysis import analyze as run_analysis

    directory, config, _ = load(args.directory)
    report = run_analysis(directory, bootstrap_draws=config["bootstrap_draws"], seed=20261109)
    if report["status"] != "complete":
        raise ValueError("Joint analysis incomplete")
    base.save(directory / "status.json", {"status": "complete", "finished_at": base.now()})
    print(json.dumps({"status": "complete", "report": str(directory / "RESULTS.md")}), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "generate", "score", "analyze"):
        sub = commands.add_parser(name)
        sub.add_argument("--directory", type=Path, required=True)
        if name == "prepare":
            sub.add_argument("--source", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command != "prepare":
        config = base.read(args.directory / "campaign.json")
        runtime = Path(config["runtime"])
        if ROOT != runtime:
            return subprocess.call(
                [
                    sys.executable,
                    str(runtime / "scripts/run_evimem_joint.py"),
                    args.command,
                    "--directory",
                    str(args.directory.resolve()),
                ]
            )
        with (args.directory / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return globals()[args.command](args)
    return prepare(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), flush=True)
        raise SystemExit(1) from None
