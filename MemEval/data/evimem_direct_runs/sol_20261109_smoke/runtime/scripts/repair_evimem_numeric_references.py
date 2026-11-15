#!/usr/bin/env python3
"""Auditable label-side repair using unchanged frozen inference and Judge code.

Native numeric reference values are rendered exactly as Python's original
prompt.format(a=reference) would render them. No targets or answers are edited.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


def repair(args):
    campaign = args.directory.resolve()
    config = json.loads((campaign / "campaign.json").read_text())
    runtime = Path(config["runtime"])
    hashes = json.loads((runtime / "source_hashes.json").read_text())
    for name, digest in hashes.items():
        if hashlib.sha256((runtime / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen runtime changed")
    sys.path[:0] = [str(runtime / "scripts"), str(runtime / "src")]
    import run_evimem_validation as frozen

    from agents_memory.checkpoint import atomic_write_json, content_hash
    from agents_memory.evaluation import JUDGE_PROMPT
    from agents_memory.evimem_validation_scoring import (
        _legacy_native_templates,
        _native_rubric,
        score_answer,
    )
    from agents_memory.evimem_validation_transport import bound_client, make_client

    job = next(j for j in config["jobs"] if j["name"] == args.dataset)
    output, data = Path(job["output"]), Path(job["data"])
    manifest = json.loads((output / "manifest.json").read_text())
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    if frozen.code_identity() != identity["code_sha256"] or content_hash(identity) != run_sha:
        raise ValueError("Frozen code or run identity mismatch")
    for name in ("targets",):
        if frozen.file_sha(data / f"{name}.jsonl") != identity[f"{name}_sha256"]:
            raise ValueError("Frozen scoring targets changed")
    if frozen.file_sha(output / "results.jsonl") != manifest["results_sha256"]:
        raise ValueError("Generated answers changed")
    targets = {r["case_id"]: r for r in frozen.read_jsonl(data / "targets.jsonl")}
    if frozen.file_sha(data / "inputs.jsonl") != identity["inputs_sha256"]:
        raise ValueError("Frozen inference inputs changed")
    inputs = {r["case_id"]: r for r in frozen.read_jsonl(data / "inputs.jsonl")}
    protocol = identity["protocol"]
    model = identity["judge_model"]
    jobs = {}
    for row in frozen.read_jsonl(output / "results.jsonl"):
        cid, answer = row["case_id"], row["answer"]
        target = targets[cid]
        question = frozen.infer_question(inputs[cid])
        key = content_hash([cid, question, target, answer, model, identity["benchmark"]])
        if (output / "score_checkpoints" / f"{key}.json").exists():
            continue
        reference = target["reference"]
        if type(reference) not in (int, float) or not math.isfinite(reference):
            raise ValueError("Unscored entry is not a finite numeric-reference case")
        if identity["benchmark"] == "longmemeval":
            template = _legacy_native_templates()[
                _native_rubric(target["category"], target["native_id"])[0]
            ]
            before = template.format(q=question, a=reference, r=answer)
            after = template.format(q=question, a=str(reference), r=answer)
        else:
            before = JUDGE_PROMPT.format(query=question, expected=reference, retrieved=answer)
            after = JUDGE_PROMPT.format(query=question, expected=str(reference), retrieved=answer)
        if before != after:
            raise ValueError("Reference conversion changed the native prompt")
        jobs[key] = (cid, question, target, answer)
    print(
        json.dumps(
            {
                "missing_unique_scores": len(jobs),
                "affected_cases": len({v[0] for v in jobs.values()}),
                "rpm": job["rpm"],
                "native_prompt_text_unchanged": True,
            }
        ),
        flush=True,
    )
    if args.dry_run:
        return 0
    repair_dir = campaign / "operational_repairs" / "numeric_references_v2" / job["name"]
    repair_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__)
    saved_source = repair_dir / source.name
    if saved_source.exists() and saved_source.read_bytes() != source.read_bytes():
        raise ValueError("Repair script differs from its saved provenance")
    shutil.copyfile(source, saved_source)
    record = {
        "kind": "native_numeric_reference_compatibility",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "adapter_sha256": frozen.file_sha(source),
        "adapter_path": str(saved_source),
        "run_identity_sha256": run_sha,
        "targets_sha256": identity["targets_sha256"],
        "results_sha256": manifest["results_sha256"],
        "score_keys": sorted(jobs),
        "normalization": "str(native numeric reference), equal to original template.format",
        "status": "running",
    }
    atomic_write_json(repair_dir / "manifest.json", record)
    with (campaign / ".supervisor.lock").open("a") as supervisor_lock:
        fcntl.flock(supervisor_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (output / ".run.lock").open("a") as run_lock:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            client = make_client("evaluator", model, requests_per_minute=job["rpm"])

            def score_one(key, item):
                cid, question, target, answer = item
                client_for_case = bound_client(
                    client,
                    output,
                    run_sha,
                    cid,
                    "JUDGE/" + key,
                    model,
                    protocol.get("judge_reasoning_effort", "none"),
                    protocol["judge_max_output_tokens"],
                    response_model=identity["judge_response_model"],
                )
                value = score_answer(
                    question,
                    str(target["reference"]),
                    answer,
                    benchmark=identity["benchmark"],
                    category=target["category"],
                    native_id=target["native_id"],
                    client=client_for_case,
                    model=model,
                    max_output_tokens=protocol["judge_max_output_tokens"],
                )
                value["protocol"]["reference_normalization"] = "native numeric scalar to str"
                value["protocol"]["reference_original_type"] = type(target["reference"]).__name__
                value["protocol"]["normalization_adapter_sha256"] = record["adapter_sha256"]
                atomic_write_json(
                    output / "score_checkpoints" / f"{key}.json",
                    {
                        "run_sha256": run_sha,
                        "key": key,
                        "value": value,
                        "value_sha256": content_hash(value),
                    },
                )

            failures = []
            with ThreadPoolExecutor(max_workers=job["workers"]) as pool:
                futures = {pool.submit(score_one, key, item): key for key, item in jobs.items()}
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:
                        failures.append({"key": futures[future], "error_type": type(exc).__name__})
            record.update(status="partial" if failures else "scored", failures=failures)
            atomic_write_json(repair_dir / "manifest.json", record)
            if failures:
                return 1
        # Unmodified frozen scorer now checks and aggregates every checkpoint.
        frozen.score(
            SimpleNamespace(
                output=output,
                data=data,
                protocol=runtime / "protocol.json",
                rpm=job["rpm"],
                workers=job["workers"],
            )
        )
        manifest = json.loads((output / "manifest.json").read_text())
        manifest["scoring_repairs"] = [
            {
                "kind": record["kind"],
                "adapter_sha256": record["adapter_sha256"],
                "repair_manifest": str(repair_dir / "manifest.json"),
                "normalization": record["normalization"],
            }
        ]
        atomic_write_json(output / "manifest.json", manifest)
    record.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
    atomic_write_json(repair_dir / "manifest.json", record)
    print(
        json.dumps(
            {
                "status": "complete",
                "new_unique_scores": len(jobs),
                "complete_score_rows": manifest["completed_score_rows"],
            }
        ),
        flush=True,
    )
    return 0
