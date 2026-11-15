#!/usr/bin/env python3
"""Frozen LoCoMo VAR deletion and fixed-proposal VCR verifier experiments.

Inference reads only questions, source records and historical inference outputs.
Targets and prior grades are opened only by the separate scoring action.
The completed source campaign is read-only throughout.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ARMS = ["FULL", "NO_VAR", "VCR_DIRECT", "VCR_GENERIC"]
COMPLETE = {"ok", "complete", "budget_exhausted"}
USAGE_KEYS = ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "elapsed_seconds")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    from agents_memory.checkpoint import atomic_write_json

    atomic_write_json(Path(path), value)


def read_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def write_rows(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def source_details(source):
    source = Path(source).resolve()
    config = read(source / "campaign.json")
    job = next(j for j in config["jobs"] if j["name"] == "locomo_development")
    output, data = Path(job["output"]), Path(job["data"])
    manifest = read(output / "manifest.json")
    if manifest["status"] != "judged" or manifest.get("errors") or manifest.get("scoring_errors"):
        raise ValueError("Source campaign must be completely generated and judged")
    return config, output, data, manifest


def prepare(args):
    """Freeze code and all input identities before any new model call."""
    from agents_memory.checkpoint import content_hash

    if args.workers < 1 or not math.isfinite(args.rpm) or args.rpm <= 0:
        raise ValueError("Workers and RPM must be positive")
    directory = args.directory.resolve()
    source = args.source.resolve()
    config, output, data, parent = source_details(source)
    identity = parent["identity"]
    if identity.get("benchmark") != "locomo" or content_hash(identity) != parent["identity_sha256"]:
        raise ValueError("Unexpected source benchmark or identity")
    checks = {
        str(output / "manifest.json"): sha(output / "manifest.json"),
        str(output / "results.jsonl"): parent["results_sha256"],
        str(output / "scores.jsonl"): parent["scores_sha256"],
        str(data / "inputs.jsonl"): identity["inputs_sha256"],
        str(data / "targets.jsonl"): identity["targets_sha256"],
    }
    for name, expected in checks.items():
        if sha(name) != expected:
            raise ValueError("Source data or results changed")
    old_runtime = Path(config["runtime"])
    for name, expected in read(old_runtime / "source_hashes.json").items():
        if sha(old_runtime / name) != expected:
            raise ValueError("Original frozen source changed")
    full = {
        r["case_id"]: r
        for r in read_rows(output / "results.jsonl")
        if r["budget_calls"] == 3 and r["arm"] == "VAR_AR_VCR"
    }
    case_ids = identity["case_ids"]
    if set(full) != set(case_ids):
        raise ValueError("Parent budget-three coverage is incomplete")
    if args.kind == "smoke":
        selected = []
        # Exercise structural paths, without inspecting answers' grades.
        for state in ("accepted", "vetoed", "budget_exhausted", "unrouted"):
            candidates = [
                c
                for c in case_ids
                if full[c]["diagnostics"]["stage_diagnostics"].get("VCR_AFTER_AR", {}).get("status")
                == state
            ]
            if candidates:
                selected.append(candidates[0])
        case_ids = list(dict.fromkeys(selected))
        if len(case_ids) < 3:
            raise ValueError("Insufficient smoke path coverage")
    protocol = {
        "name": "evimem_var_deletion_fixed_vcr_sol_20261109_v1",
        "reader_model": "gpt-5.6-sol",
        "reader_response_model": "gpt-5.6-sol-2026-07-09",
        "reasoning_effort": "low",
        "max_output_tokens": 2400,
        "judge_model": "gpt-5.2",
        "judge_response_model": "gpt-5.2-2025-12-11",
        "judge_reasoning_effort": "none",
        "judge_max_output_tokens": 512,
        "budget_calls": 3,
        "arms": ARMS,
        "scope": "LoCoMo development; mechanism selection, not new held-out validation",
        "primary_comparisons": ["NO_VAR-FULL", "VCR_DIRECT-FULL", "VCR_GENERIC-FULL"],
        "no_var": "Regenerate AR then VCR from the exact same SC/PG and source pool",
        "budget_reallocation": "Removing VAR releases its calls for downstream AR/VCR",
        "fixed_vcr": (
            "Original valid EDIT proposals that reached semantic verification within cap; "
            "include original accept, reject and invalid verifier results. "
            "All other answers frozen."
        ),
        "direct": "Retain proposal format/source guards; omit the entire verifier block",
        "generic": "Same original evidence/focus/change payload, support-only verifier",
        "invalid_model_output": "Keep prior answer and report invalidity; request errors retry",
        "score_reuse": (
            "Same-case same-answer same-rubric/model historical grades reused with hashes"
        ),
        "numeric_reference": "str(finite numeric reference), identical to original prompt.format",
        "analysis": "All questions primary; verifier-reached cohort conditional diagnostic",
        "cost": "Standalone logical replay costs and new physical calls reported separately",
        "selection": "Report paired quality/cost tradeoffs; no automatic best-score promotion",
    }
    for key in (
        "reader_model",
        "reader_response_model",
        "reasoning_effort",
        "max_output_tokens",
        "judge_model",
        "judge_response_model",
        "judge_reasoning_effort",
        "judge_max_output_tokens",
    ):
        parent_key = "locomo_judge_model" if key == "judge_model" else key
        if identity["protocol"][parent_key] != protocol[key]:
            raise ValueError("Source Reader/Judge settings do not match planned controls")
    directory.mkdir(parents=True, exist_ok=False)
    runtime = directory / "runtime"
    shutil.copytree(old_runtime, runtime, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    overlays = [
        "scripts/run_evimem_mechanisms.py",
        "src/agents_memory/evimem_mechanism_controls.py",
        "src/agents_memory/evimem_mechanism_analysis.py",
    ]
    for name in overlays:
        shutil.copyfile(ROOT / name, runtime / name)
    hashes = {str(p.relative_to(runtime)): sha(p) for p in sorted(runtime.rglob("*.py"))}
    save(runtime / "source_hashes.json", hashes)
    save(runtime / "mechanism_protocol.json", protocol)
    run_identity = {
        "schema_version": 1,
        "case_ids": case_ids,
        "arms": ARMS,
        "budget_calls": 3,
        "group_ids": {cid: full[cid]["group_id"] for cid in case_ids},
        "model": protocol["reader_model"],
        "judge_model": protocol["judge_model"],
        "protocol": protocol,
        "code_sha256": hashes,
        "source_identity_sha256": parent["identity_sha256"],
        "source_files_sha256": checks,
        "source_campaign": str(source),
        "source_output": str(output),
        "source_data": str(data),
        "dataset_mode": "development",
        "kind": args.kind,
    }
    save(
        directory / "manifest.json",
        {
            "identity": run_identity,
            "identity_sha256": content_hash(run_identity),
            "status": "prepared",
            "expected_result_rows": len(case_ids) * len(ARMS),
        },
    )
    save(
        directory / "campaign.json",
        {
            "runtime": str(runtime),
            "python": sys.executable,
            "workers": args.workers,
            "rpm": args.rpm,
            "max_attempts": 3,
            "minimum_free_bytes": 1024**3,
            "bootstrap_draws": 2000 if args.kind == "smoke" else 50000,
            "created_at": now(),
            "kind": args.kind,
        },
    )
    save(directory / "status.json", {"status": "prepared", "updated_at": now()})
    print(
        json.dumps(
            {
                "status": "prepared",
                "directory": str(directory),
                "cases": len(case_ids),
                "result_cells": len(case_ids) * len(ARMS),
            }
        )
    )
    return 0


def load_run(directory):
    from agents_memory.checkpoint import content_hash

    directory = Path(directory).resolve()
    manifest = read(directory / "manifest.json")
    identity = manifest["identity"]
    if content_hash(identity) != manifest["identity_sha256"]:
        raise ValueError("Experiment identity changed")
    config = read(directory / "campaign.json")
    runtime = Path(config["runtime"])
    if ROOT != runtime:
        raise ValueError("Execution must use the campaign's frozen runtime")
    for name, expected in identity["code_sha256"].items():
        if sha(runtime / name) != expected:
            raise ValueError("Frozen experiment code changed")
    for name, expected in identity["source_files_sha256"].items():
        if sha(name) != expected:
            raise ValueError("Source input, answer or grade artifact changed")
    wanted = set(identity["case_ids"])
    inputs = {
        r["case_id"]: r
        for r in read_rows(Path(identity["source_data"]) / "inputs.jsonl")
        if r["case_id"] in wanted
    }
    historical = {}
    for row in read_rows(Path(identity["source_output"]) / "results.jsonl"):
        if (
            row["case_id"] in wanted
            and row["budget_calls"] == 3
            and row["arm"] in {"VAR_AR_VCR", "VAR_AR", "SC", "PG"}
        ):
            historical.setdefault(row["case_id"], {})[row["arm"]] = row
    if set(inputs) != wanted or set(historical) != wanted:
        raise ValueError("Parent cohort changed")
    for cid in wanted:
        if set(historical[cid]) != {"VAR_AR_VCR", "VAR_AR", "SC", "PG"}:
            raise ValueError("Missing paired source answer")
        for row in historical[cid].values():
            if row["status"] not in COMPLETE or row["answer_sha256"] != content_hash(row["answer"]):
                raise ValueError("Invalid historical answer")
    return directory, config, manifest, inputs, historical


def context(identity, row, historical):
    from run_evimem_validation import infer_question

    from agents_memory.checkpoint import content_hash
    from agents_memory.evimem_validation_upstream import build_system
    from agents_memory.propmem_profiles import CompletionBehavior

    protocol = identity["protocol"]
    behavior = CompletionBehavior(
        protocol["max_output_tokens"], True, None, retry_delays=(0,), require_json_answer=True
    )
    system = build_system(row["conversation"], behavior)
    cid = row["case_id"]
    upstream_path = Path(identity["source_output"]) / "upstream" / f"{cid}.json"
    upstream = read(upstream_path)
    if upstream["value_sha256"] != content_hash(upstream["value"]) or upstream[
        "identity_sha256"
    ] != content_hash([identity["source_identity_sha256"], row]):
        raise ValueError("Shared upstream identity or content changed")
    upstream = upstream["value"]
    system.raw_sessions = {sid: system.raw_sessions[sid] for sid in upstream["review_session_ids"]}
    sessions = sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    expected_evidence = historical["VAR_AR_VCR"]["diagnostics"]["input_identity"]["evidence_sha256"]
    if content_hash(system._serialize_raw_sessions(sessions)) != expected_evidence:
        raise ValueError("Shared evidence does not match the historical full chain")
    if upstream["SC"] != historical["SC"]["answer"] or upstream["PG"] != historical["PG"]["answer"]:
        raise ValueError("Shared SC/PG do not match historical results")
    return system, infer_question(row), behavior


def make_fixture(identity, row, historical):
    from agents_memory.evimem_mechanism_controls import extract_fixed_vcr

    system, question, behavior = context(identity, row, historical)
    full = historical["VAR_AR_VCR"]
    diag = full["diagnostics"]["stage_diagnostics"].get("VCR_AFTER_AR")
    before = full["reader_usage"]["calls"] - (diag or {}).get("logical_calls", 0)
    fixture = extract_fixed_vcr(
        system,
        question,
        historical["SC"]["answer"],
        historical["VAR_AR"]["answer"],
        full["answer"],
        diag,
        calls_before_vcr=before,
        budget_calls=3,
    )
    return system, question, behavior, fixture


def preflight(args):
    directory, config, manifest, inputs, historical = load_run(args.directory)
    identity = manifest["identity"]
    fixtures = directory / "fixed_vcr"
    fixtures.mkdir(exist_ok=True)
    counts, hashes, eligible = Counter(), {}, []
    for index, cid in enumerate(identity["case_ids"], 1):
        _, _, _, fixture = make_fixture(identity, inputs[cid], historical[cid])
        path = fixtures / f"{cid}.json"
        if path.exists() and read(path) != fixture:
            raise ValueError("Previously frozen proposal fixture changed")
        save(path, fixture)
        hashes[cid] = sha(path)
        counts[fixture["eligibility_reason"]] += 1
        if fixture["eligible"]:
            eligible.append(cid)
        if index % 100 == 0:
            print(json.dumps({"preflight_cases": index, "total_cases": len(inputs)}), flush=True)
    record = {
        "status": "complete",
        "identity_sha256": manifest["identity_sha256"],
        "cases": len(inputs),
        "eligible_cases": eligible,
        "eligibility_counts": dict(counts),
        "fixture_file_hashes": hashes,
        "checked_at": now(),
    }
    save(directory / "preflight.json", record)
    manifest.update(status="preflight_complete", preflight_sha256=sha(directory / "preflight.json"))
    save(directory / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "preflight": "complete",
                "cases": len(inputs),
                "eligible_cases": len(eligible),
                "funnel": dict(counts),
            }
        ),
        flush=True,
    )
    return 0


def usage(value):
    return {**{key: value[key] for key in USAGE_KEYS}, "usage_complete": value["usage_complete"]}


def replace_usage(original, removed, added=None):
    result = usage(original)
    for key in USAGE_KEYS:
        result[key] -= removed[key]
        if added:
            result[key] += added[key]
        if result[key] < -0.000001:
            raise ValueError("Counterfactual cost subtraction became negative")
        result[key] = max(0, result[key])
    result["usage_complete"] = (
        result["usage_complete"]
        and removed["usage_complete"]
        and (added is None or added["usage_complete"])
    )
    return result


def generate(args):
    from run_evimem_validation import checked_stage

    from agents_memory import evimem_validation_transport as transport
    from agents_memory.checkpoint import content_hash
    from agents_memory.evimem_mechanism_controls import (
        GENERIC_SUPPORT,
        NO_SEMANTIC_VERIFIER,
        SPECIALIST_REPLAY,
        run_fixed_vcr_controls,
        run_without_var,
    )

    directory, config, manifest, inputs, historical = load_run(args.directory)
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    pre = read(directory / "preflight.json")
    if (
        sha(directory / "preflight.json") != manifest["preflight_sha256"]
        or pre["identity_sha256"] != run_sha
    ):
        raise ValueError("Preflight identity changed")
    protocol = identity["protocol"]
    checkpoints = directory / "result_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    client = transport.make_client("reader", protocol["reader_model"], config["rpm"])

    def path_for(cid, arm):
        return checkpoints / f"{content_hash([cid, arm, 3])}.json"

    def cached(cid, arm):
        path = path_for(cid, arm)
        if not path.exists():
            return None
        value = read(path)
        if (
            value["run_sha256"] != run_sha
            or value["record_sha256"] != content_hash(value["record"])
            or value["record"]["case_id"] != cid
            or value["record"]["arm"] != arm
        ):
            raise ValueError("Result checkpoint mismatch")
        return value["record"]

    def work(cid):
        if all(cached(cid, arm) is not None for arm in ARMS):
            return
        fixture_path = directory / "fixed_vcr" / f"{cid}.json"
        if sha(fixture_path) != pre["fixture_file_hashes"][cid]:
            raise ValueError("Frozen VCR fixture changed")
        fixture = read(fixture_path)
        old = historical[cid]
        full = old["VAR_AR_VCR"]
        system, question, behavior = context(identity, inputs[cid], old)

        def bound(stage):
            return transport.bound_client(
                client,
                directory,
                run_sha,
                cid,
                stage,
                protocol["reader_model"],
                protocol["reasoning_effort"],
                protocol["max_output_tokens"],
                response_model=protocol["reader_response_model"],
            )

        def store(arm, answer, cost, diagnostics, status="ok"):
            if status not in COMPLETE or not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("Incomplete Reader result must be retried")
            record = {
                "case_id": cid,
                "group_id": identity["group_ids"][cid],
                "arm": arm,
                "budget_calls": 3,
                "answer": answer,
                "answer_sha256": content_hash(answer),
                "status": status,
                "reader_usage": cost,
                "vcr_eligible": fixture["eligible"],
                "diagnostics": diagnostics,
            }
            save(
                path_for(cid, arm),
                {"run_sha256": run_sha, "record": record, "record_sha256": content_hash(record)},
            )

        if cached(cid, "FULL") is None:
            store(
                "FULL",
                full["answer"],
                usage(full["reader_usage"]),
                {
                    "source": "exact historical budget-three complete chain",
                    "fixture_sha256": fixture["fixture_sha256"],
                    "historical_vcr_status": fixture["historical_status"],
                },
                full["status"],
            )
        if cached(cid, "NO_VAR") is None:
            value = run_without_var(
                system,
                question,
                old["SC"]["answer"],
                old["PG"]["answer"],
                lambda stage: bound("NO_VAR/" + stage),
                protocol["reader_model"],
                behavior,
                max_calls_per_arm=3,
                max_output_tokens=protocol["max_output_tokens"],
                stage_store=checked_stage(directory / "no_var_stages", run_sha, cid),
            )
            diag = value["diagnostics"]
            if diag["status"] not in COMPLETE:
                raise RuntimeError("NO_VAR transport failure; retry from checkpoints")
            cost = usage(transport.usage_for_stages(directory, cid, ["NO_VAR/"]))
            if cost["calls"] != diag["logical_calls"]:
                raise ValueError("Deletion logical cost does not match completed request traces")
            store(
                "NO_VAR",
                value["answer"],
                cost,
                diag,
                "budget_exhausted" if diag["status"] == "budget_exhausted" else "ok",
            )
        if cached(cid, "VCR_DIRECT") is None or cached(cid, "VCR_GENERIC") is None:
            values = run_fixed_vcr_controls(
                system,
                question,
                old["SC"]["answer"],
                old["VAR_AR"]["answer"],
                fixture,
                lambda stage: bound("FIXED_VCR/" + stage),
                protocol["reader_model"],
                behavior,
                max_output_tokens=protocol["max_output_tokens"],
            )
            if values[SPECIALIST_REPLAY]["answer"] != full["answer"]:
                raise ValueError("Specialist control differs from frozen baseline")
            removed = {**dict.fromkeys(USAGE_KEYS, 0), "usage_complete": True}
            if fixture["eligible"]:
                prefix = "budget_3/VCR_AFTER_AR/call_" + str(
                    fixture["original_semantic_call_index"]
                )
                removed = usage(
                    transport.usage_for_stages(identity["source_output"], cid, [prefix])
                )
                if removed["calls"] != 1:
                    raise ValueError("Original semantic request cost is not identifiable")
            for arm, name in (
                ("VCR_DIRECT", NO_SEMANTIC_VERIFIER),
                ("VCR_GENERIC", GENERIC_SUPPORT),
            ):
                value = values[name]
                if value["diagnostics"]["status"] not in COMPLETE:
                    raise RuntimeError("Generic verifier request failed; retry from checkpoints")
                added = (
                    usage(transport.usage_for_stages(directory, cid, ["FIXED_VCR/"]))
                    if arm == "VCR_GENERIC" and fixture["eligible"]
                    else None
                )
                cost = replace_usage(full["reader_usage"], removed, added)
                store(arm, value["answer"], cost, value["diagnostics"])

    errors = []
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(work, cid): cid for cid in identity["case_ids"]}
        done = 0
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append({"case_id": futures[future], "error_type": type(exc).__name__})
            done += 1
            if done % 10 == 0 or done == len(futures):
                print(
                    json.dumps(
                        {
                            "processed_cases": done,
                            "total_cases": len(futures),
                            "failed_cases": len(errors),
                        }
                    ),
                    flush=True,
                )
    results = [
        row for cid in identity["case_ids"] for arm in ARMS if (row := cached(cid, arm)) is not None
    ]
    write_rows(directory / "results.jsonl", results)
    complete = len(results) == manifest["expected_result_rows"] and not errors
    manifest.update(
        status="generated" if complete else "partial",
        errors=errors,
        completed_result_rows=len(results),
        results_sha256=sha(directory / "results.jsonl"),
    )
    save(directory / "manifest.json", manifest)
    transport.write_physical_usage(directory)
    if not complete:
        raise RuntimeError("Incomplete generation; valid checkpoints preserved")
    return 0


def score(args):
    from run_evimem_validation import infer_question

    from agents_memory import evimem_validation_transport as transport
    from agents_memory.checkpoint import content_hash
    from agents_memory.evaluation import JUDGE_PROMPT
    from agents_memory.evimem_validation_scoring import score_answer

    directory, config, manifest, inputs, _ = load_run(args.directory)
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    if sha(directory / "results.jsonl") != manifest["results_sha256"]:
        raise ValueError("Generated answers changed")
    results = list(read_rows(directory / "results.jsonl"))
    if len(results) != manifest["expected_result_rows"]:
        raise ValueError("Cannot judge partial generated results")
    targets = {r["case_id"]: r for r in read_rows(Path(identity["source_data"]) / "targets.jsonl")}
    historical_scores = {}
    for row in read_rows(Path(identity["source_output"]) / "scores.jsonl"):
        pair = row["case_id"], row["answer_sha256"]
        value = {
            name: row[name] for name in ("metrics", "reference_abstains", "explanation", "protocol")
        }
        if pair in historical_scores and historical_scores[pair] != value:
            raise ValueError("Frozen historical scores disagree on the same answer")
        historical_scores[pair] = value
    protocol = identity["protocol"]
    keys, jobs = {}, {}
    for row in results:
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
        jobs[key] = (cid, row["answer"])
    checkpoints = directory / "score_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    client = transport.make_client("evaluator", protocol["judge_model"], config["rpm"])

    def work(key, item):
        cid, answer = item
        frozen_score = historical_scores.get((cid, content_hash(answer)))
        path = checkpoints / f"{key}.json"
        if path.exists():
            cached = read(path)
            if (
                cached["run_sha256"] != run_sha
                or cached["key"] != key
                or cached["value_sha256"] != content_hash(cached["value"])
            ):
                raise ValueError("Score checkpoint identity mismatch")
            if frozen_score is not None and cached["value"] != frozen_score:
                raise ValueError("Local score differs from the frozen historical score")
            return cached
        parent_path = Path(identity["source_output"]) / "score_checkpoints" / f"{key}.json"
        if frozen_score is not None:
            if not parent_path.exists():
                raise ValueError("Frozen historical score has no source checkpoint")
            saved = read(parent_path)
            if (
                saved["run_sha256"] != identity["source_identity_sha256"]
                or saved["key"] != key
                or saved["value_sha256"] != content_hash(saved["value"])
            ):
                raise ValueError("Historical score cache identity mismatch")
            if saved["value"] != frozen_score:
                raise ValueError("Historical checkpoint differs from frozen source scores")
            value = saved["value"]
            provenance = {
                "kind": "historical_same_answer",
                "source": str(parent_path),
                "sha256": sha(parent_path),
            }
        else:
            target, question = targets[cid], infer_question(inputs[cid])
            reference = target["reference"]
            if type(reference) in (int, float) and math.isfinite(reference):
                if JUDGE_PROMPT.format(
                    query=question, expected=reference, retrieved=answer
                ) != JUDGE_PROMPT.format(query=question, expected=str(reference), retrieved=answer):
                    raise ValueError("Numeric normalization changed Judge prompt")
                reference = str(reference)
            bound = transport.bound_client(
                client,
                directory,
                run_sha,
                cid,
                "JUDGE/" + key,
                protocol["judge_model"],
                "none",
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
            provenance = {
                "kind": "new_judge_request",
                "reference_normalization": (
                    "finite numeric scalar to text, if needed; prompt identical"
                ),
            }
        record = {
            "run_sha256": run_sha,
            "key": key,
            "value": value,
            "value_sha256": content_hash(value),
            "provenance": provenance,
        }
        save(path, record)
        return record

    values, errors = {}, []
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(work, key, job): key for key, job in jobs.items()}
        for count, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            try:
                values[key] = future.result()
            except Exception as exc:
                errors.append({"score_key": key, "error_type": type(exc).__name__})
            if count % 25 == 0 or count == len(futures):
                print(
                    json.dumps(
                        {
                            "processed_unique_scores": count,
                            "total_unique_scores": len(jobs),
                            "failed_unique_scores": len(errors),
                        }
                    ),
                    flush=True,
                )
    scored = []
    for row in results:
        key = keys[row["case_id"], row["arm"]]
        if key not in values:
            continue
        record = values[key]
        scored.append(
            {
                **{
                    name: row[name]
                    for name in (
                        "case_id",
                        "group_id",
                        "arm",
                        "budget_calls",
                        "answer_sha256",
                        "vcr_eligible",
                    )
                },
                **record["value"],
                "status": "ok",
                "score_key": key,
                "score_provenance": record["provenance"],
            }
        )
    write_rows(directory / "scores.jsonl", scored)
    complete = len(scored) == manifest["expected_result_rows"] and not errors
    manifest.update(
        status="judged" if complete else "partial",
        scoring_errors=errors,
        completed_score_rows=len(scored),
        scores_sha256=sha(directory / "scores.jsonl"),
        unique_judgements=len(jobs),
        score_provenance_counts=dict(
            Counter(value["provenance"]["kind"] for value in values.values())
        ),
    )
    save(directory / "manifest.json", manifest)
    transport.write_physical_usage(directory)
    if not complete:
        raise RuntimeError("Incomplete scoring; failed requests are not assigned zero")
    return 0


def analyze(args):
    from agents_memory.evimem_mechanism_analysis import analyze as run_analysis

    directory, config, _, _, _ = load_run(args.directory)
    report = run_analysis(directory, bootstrap_draws=config["bootstrap_draws"], seed=20261109)
    if report["status"] != "complete":
        raise ValueError("Analysis is not complete")
    print(json.dumps({"analysis": "complete", "report": str(directory / "RESULTS.md")}), flush=True)
    return 0


def notify(directory, completed, error=None):
    config = read(directory / "campaign.json")
    if config["kind"] == "smoke":
        return
    title = "EviMem 机制消融已完成" if completed else "EviMem 机制消融需要检查"
    message = (
        "VAR 删除和 VCR 核验对照已完成生成、评分与汇总。"
        if completed
        else "实验阶段重试后仍失败，成功结果已保存。"
    )
    script = "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv) "
    script += 'sound name "Glass"\nend run'
    try:
        result = subprocess.run(
            ["osascript", "-e", script, title, message],
            capture_output=True,
            timeout=20,
            check=False,
        )
        state = "notification_submitted" if result.returncode == 0 else "notification_failed"
    except (OSError, subprocess.TimeoutExpired):
        state = "notification_failed"
    save(
        directory / "notification.json",
        {"status": state, "completed": completed, "error": error, "updated_at": now()},
    )


def supervise(args):
    directory = args.directory.resolve()
    config = read(directory / "campaign.json")
    with (directory / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"status": "running", "pid": os.getpid(), "started_at": now(), "stages": {}}
        save(directory / "status.json", state)
        for stage in ("preflight", "generate", "score", "analyze"):
            state.update(stage=stage, progress={}, updated_at=now())
            state["stages"][stage] = {"status": "running"}
            save(directory / "status.json", state)
            succeeded = False
            for attempt in range(1, config["max_attempts"] + 1):
                if shutil.disk_usage(directory).free < config["minimum_free_bytes"]:
                    state["failure_reason"] = "insufficient_disk_space"
                    break
                state["attempt"] = attempt
                command = [
                    config["python"],
                    str(Path(config["runtime"]) / "scripts" / "run_evimem_mechanisms.py"),
                    stage,
                    "--directory",
                    str(directory),
                ]
                with (directory / f"{stage}.log").open("a") as log:
                    log.write(json.dumps({"attempt": attempt, "started_at": now()}) + "\n")
                    process = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                    state["child_pid"] = process.pid
                    save(directory / "status.json", state)
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        try:
                            progress = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(progress, dict):
                            state.update(progress=progress, updated_at=now())
                            save(directory / "status.json", state)
                    code = process.wait()
                if code == 0:
                    succeeded = True
                    break
                if attempt < config["max_attempts"]:
                    time.sleep(30)
            if not succeeded:
                state["stages"][stage].update(status="failed")
                state.update(status="failed", finished_at=now())
                save(directory / "status.json", state)
                notify(directory, False, stage)
                return 1
            state["stages"][stage].update(status="complete", finished_at=now())
            save(directory / "status.json", state)
        state.update(status="complete", finished_at=now())
        save(directory / "status.json", state)
        notify(directory, True)
    return 0


def launch(args):
    directory = args.directory.resolve()
    config = read(directory / "campaign.json")
    with (directory / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (directory / "supervisor.log").open("a") as log:
        process = subprocess.Popen(
            [
                config["python"],
                str(Path(config["runtime"]) / "scripts/run_evimem_mechanisms.py"),
                "supervise",
                "--directory",
                str(directory),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if shutil.which("caffeinate"):
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    save(directory / "launch.json", {"pid": process.pid, "launched_at": now()})
    print(json.dumps({"status": "launched", "pid": process.pid, "directory": str(directory)}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "launch", "supervise", "preflight", "generate", "score", "analyze"):
        sub = commands.add_parser(name)
        sub.add_argument("--directory", type=Path, required=True)
        if name == "prepare":
            sub.add_argument("--source", type=Path, required=True)
            sub.add_argument("--kind", choices=("smoke", "full"), default="full")
            sub.add_argument("--workers", type=int, default=12)
            sub.add_argument("--rpm", type=float, default=100)
    args = parser.parse_args(argv)
    if args.command in {"generate", "score", "preflight", "analyze"}:
        with (args.directory / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return globals()[args.command](args)
    return globals()[args.command](args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Never expose API exception bodies or credentials through terminal output.
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), flush=True)
        raise SystemExit(1) from None
