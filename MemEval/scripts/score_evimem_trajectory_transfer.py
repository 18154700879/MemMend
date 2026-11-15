#!/usr/bin/env python3
"""Score frozen trajectory-transfer answers with the native LongMemEval-V2 rules."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_evimem_trajectory_transfer as generation  # noqa: E402

from agents_memory import evimem_trajectory_scoring as scoring  # noqa: E402
from agents_memory.checkpoint import atomic_write_json, content_hash  # noqa: E402
from agents_memory.evimem_validation_transport import (  # noqa: E402
    make_client,
    write_physical_usage,
)

CODE_FILES = (
    *generation.CODE_FILES,
    "scripts/score_evimem_trajectory_transfer.py",
    "src/agents_memory/evimem_trajectory_scoring.py",
)


def inputs(run):
    """Verify all generation checkpoints and separated targets before evaluation."""
    run = Path(run)
    gm, packets, protocol = generation.load_run(run)
    with (run / ".run.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = generation.export_results(run, gm, packets, protocol)
    if progress["status"] != "complete":
        raise ValueError("generation_is_incomplete")
    rows = generation.read_jsonl(run / "results.jsonl")
    expected = {(p["case_id"], arm) for p in packets for arm in generation.method.ARMS}
    if len(rows) != len(expected) or {(r["case_id"], r["arm"]) for r in rows} != expected:
        raise ValueError("generation_cell_coverage_changed")
    data = Path(gm["data"])
    dm = json.loads((data / "manifest.json").read_text())
    targets_sha = generation.file_sha(data / "targets.jsonl")
    if targets_sha != dm["targets_sha256"]:
        raise ValueError("targets_changed")
    targets = generation.read_jsonl(data / "targets.jsonl")
    if len(targets) != dm["target_count"] or len({t["case_id"] for t in targets}) != len(targets):
        raise ValueError("target_coverage_changed")
    target_map = {t["case_id"]: t for t in targets}
    for packet in packets:
        target = target_map[packet["case_id"]]
        if target["question"] != packet["question"] or target["domain"] != packet["domain"]:
            raise ValueError("target_input_pairing_changed")
    return gm, protocol, rows, target_map, targets_sha


def make_identity(gm, protocol, run, targets_sha):
    scoring.native_module()
    return {
        "study": "native_lmev2_trajectory_transfer_scoring_v1",
        "generation_identity_sha256": gm["identity_sha256"],
        "generation_results_sha256": generation.file_sha(Path(run) / "results.jsonl"),
        "targets_sha256": targets_sha,
        "protocol": protocol["judge"],
        "source_sha256": {name: generation.file_sha(ROOT / name) for name in CODE_FILES},
        "native_grader_sha256": scoring.NATIVE_SHA256,
        "transport": "Native request timeout is transport-only; same prompt/body/settings. "
        "Transport-invalid replies remain pending, never incorrect.",
    }


def prepare(run):
    run = Path(run).resolve()
    gm, protocol, rows, targets, targets_sha = inputs(run)
    identity = make_identity(gm, protocol, run, targets_sha)
    manifest = {
        "schema_version": 1,
        "identity": identity,
        "identity_sha256": content_hash(identity),
        "generation_identity_sha256": gm["identity_sha256"],
        "run": str(run),
    }
    output = run / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError("different_existing_scoring_identity")
        else:
            if any(p.name != ".score.lock" for p in output.iterdir()):
                raise ValueError("scoring_output_must_start_empty")
            atomic_write_json(path, manifest)
    return {
        "status": "prepared",
        "identity_sha256": manifest["identity_sha256"],
        "expected_rows": len(rows),
        "unique_answers": len(jobs(rows, targets, manifest)),
    }


def load(run):
    run = Path(run).resolve()
    manifest = json.loads((run / "evaluation/manifest.json").read_text())
    gm, protocol, rows, targets, targets_sha = inputs(run)
    identity = make_identity(gm, protocol, run, targets_sha)
    if (
        manifest["identity"] != identity
        or manifest["identity_sha256"] != content_hash(identity)
        or manifest["generation_identity_sha256"] != gm["identity_sha256"]
        or manifest["run"] != str(run)
    ):
        raise ValueError("scoring_identity_changed")
    return manifest, rows, targets


def score_key(row, target, manifest):
    return content_hash([manifest["identity_sha256"], row["case_id"], row["answer"], target])


def jobs(rows, targets, manifest):
    out = {}
    for row in rows:
        target = targets[row["case_id"]]
        key = score_key(row, target, manifest)
        out.setdefault(key, (row, target))
    return out


def judge_protocol(manifest):
    judge = manifest["identity"]["protocol"]
    return {
        "reader_model": judge["model"],
        "reader_response_model": judge["expected_response_model"],
        "reasoning_effort": judge["reasoning_effort"],
        "max_output_tokens": judge["max_output_tokens"],
    }


def compute(output, manifest, key, row, target, base):
    jp = judge_protocol(manifest)
    execute = generation.executor(output, manifest, {"case_id": row["case_id"]}, jp, base)

    def factory(attempt):
        def create(**request):
            # Native grader specifies a transport timeout. Our recorded client
            # already owns timeout/pacing and allows only actual request-body fields.
            request.pop("timeout", None)
            completion = execute(f"NATIVE_SCORE/{key}/attempt_{attempt}", request)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=completion["finish_reason"],
                        message=SimpleNamespace(
                            content=completion["text"], refusal=completion["refusal"]
                        ),
                    )
                ]
            )

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return scoring.score_answer(
        target["question"],
        row["answer"],
        target["answer_gold"],
        target["eval_function"],
        factory,
        model=jp["reader_model"],
        reasoning_effort=jp["reasoning_effort"],
        max_output_tokens=jp["max_output_tokens"],
    )


def checkpoint_path(output, key):
    return Path(output) / "score_checkpoints" / f"{key}.json"


def checked_score(output, manifest, key, row, target):
    saved = json.loads(checkpoint_path(output, key).read_text())
    if (
        saved.get("status") != "complete"
        or saved.get("score_key") != key
        or saved.get("identity_sha256") != manifest["identity_sha256"]
        or saved.get("case_id") != row["case_id"]
        or saved.get("answer_sha256") != content_hash(row["answer"])
        or saved.get("target_sha256") != content_hash(target)
        or saved.get("result_sha256") != content_hash(saved.get("result"))
    ):
        raise ValueError("native_score_checkpoint_changed")
    if compute(output, manifest, key, row, target, None) != saved["result"]:
        raise ValueError("native_score_differs_from_recorded_judgments")
    return saved["result"]


def run_job(output, manifest, key, row, target, base):
    if checkpoint_path(output, key).exists():
        return checked_score(output, manifest, key, row, target)
    result = compute(output, manifest, key, row, target, base)
    atomic_write_json(
        checkpoint_path(output, key),
        {
            "schema_version": 1,
            "status": "complete",
            "score_key": key,
            "identity_sha256": manifest["identity_sha256"],
            "case_id": row["case_id"],
            "answer_sha256": content_hash(row["answer"]),
            "target_sha256": content_hash(target),
            "result": result,
            "result_sha256": content_hash(result),
        },
    )
    return result


def export(run, manifest, rows, targets):
    output = Path(run) / "evaluation"
    scores = {}
    for key, (row, target) in jobs(rows, targets, manifest).items():
        if checkpoint_path(output, key).exists():
            scores[key] = checked_score(output, manifest, key, row, target)
    scored = []
    for row in rows:
        target = targets[row["case_id"]]
        key = score_key(row, target, manifest)
        if key in scores:
            scored.append(
                {
                    **row,
                    "correct": scores[key]["correct"],
                    "score_key": key,
                    "category": target["category"],
                    "eval_name": scores[key]["eval_name"],
                    "is_abstention_problem": target["is_abstention_problem"],
                    "scoring_identity_sha256": manifest["identity_sha256"],
                }
            )
    path = output / "results_scored.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as stream:
        for row in scored:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)
    complete = len(scored) == len(rows)
    progress = {
        "schema_version": 1,
        "status": "complete" if complete else "pending",
        "complete": complete,
        "generation_identity_sha256": manifest["generation_identity_sha256"],
        "identity_sha256": manifest["identity_sha256"],
        "expected_rows": len(rows),
        "scored_rows": len(scored),
        "unique_scores": len(scores),
        "unique_answers": len(jobs(rows, targets, manifest)),
        "results_scored_sha256": generation.file_sha(path),
        "physical_usage": generation._nullable_usage(write_physical_usage(output)),
    }
    atomic_write_json(output / "progress.json", progress)
    return progress


def run_scores(run, workers=4, rpm=30, bootstrap_gateway=False):
    if (
        type(workers) is not int
        or not 1 <= workers <= 16
        or not math.isfinite(rpm)
        or not 0 < rpm <= 100
    ):
        raise ValueError("invalid_worker_or_rpm_settings")
    manifest, rows, targets = load(run)
    output = Path(run) / "evaluation"
    with (output / ".score.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for key, (row, target) in jobs(rows, targets, manifest).items():
            if checkpoint_path(output, key).exists():
                checked_score(output, manifest, key, row, target)
            else:
                pending.append((key, row, target))
        needs_api = any(t["eval_name"] in scoring.LLM_NAMES for _, _, t in pending)
        if needs_api and bootstrap_gateway:
            from evimem_gateway_runtime import bootstrap

            bootstrap()
        model = manifest["identity"]["protocol"]["model"]
        base = make_client("evaluator", model, rpm) if needs_api else None
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_job, output, manifest, key, row, target, base): key
                for key, row, target in pending
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    failures.append(
                        {"score_key": futures[future], "error_type": type(exc).__name__}
                    )
        progress = export(run, manifest, rows, targets)
        progress["failures"] = failures
        atomic_write_json(output / "progress.json", progress)
        return progress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "export", "status"):
        command = sub.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        if name == "run":
            command.add_argument("--workers", type=int, default=4)
            command.add_argument("--rpm", type=float, default=30)
            command.add_argument("--bootstrap-gateway", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.run)
    elif args.command == "run":
        result = run_scores(args.run, args.workers, args.rpm, args.bootstrap_gateway)
    elif args.command == "export":
        manifest, rows, targets = load(args.run)
        with (args.run / "evaluation/.score.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = export(args.run, manifest, rows, targets)
    else:
        path = args.run / "evaluation/progress.json"
        result = json.loads(path.read_text()) if path.exists() else {"status": "prepared"}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 2 if result["status"] == "pending" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), flush=True)
        raise SystemExit(1) from None
