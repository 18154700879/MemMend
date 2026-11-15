#!/usr/bin/env python3
"""Run P1 (abstain only) and P2 (restore only) on the same frozen A19/A18 inputs."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import run_propmem_a20_reuse as a20
from dotenv import load_dotenv

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials
from agents_memory.propmem_premise_paths import (
    P1,
    P2,
    POLICIES,
    allowed_operations,
    policy_manifest,
    review_path,
)
from agents_memory.propmem_profiles import validate_profile_model_environment

ROOT = a20.ROOT
DEPENDENCIES = (
    *a20.DEPENDENCIES,
    "src/agents_memory/propmem_premise_paths.py",
    "scripts/run_propmem_premise_paths.py",
    "scripts/audit_propmem_a20_run.py",
)


def run_question(anchor, previous, system, client, profile, policy, output, identity_sha, grades):
    """Keep the original A20 checkpoint/score protocol, with operation gating before review."""
    qid = anchor["question_id"]
    stem = hashlib.sha256(qid.encode()).hexdigest()
    calls_path = output / "review_calls" / f"{stem}.json"
    answer_path = output / "answer_checkpoints" / f"{stem}.json"
    result_path = output / "result_checkpoints" / f"{stem}.json"
    saved = a20.a19.checked_checkpoint(result_path, identity_sha, qid)
    if saved is not None and not a20.needs_retry(saved):
        return saved
    result = a20.a19.checked_checkpoint(answer_path, identity_sha, qid)
    if result is None:
        calls = a20.a19.checked_checkpoint(calls_path, identity_sha, qid) or []

        def save_call(record):
            calls.append(record)
            a20.a19.checkpoint(calls_path, identity_sha, qid, calls)

        captured = a20.a19.paired.capture_reader_client(
            client,
            output / "reader_traces",
            {
                "variant": policy.name,
                "sample_id": anchor["sample_id"],
                "question_id": qid,
                "phase": "premise_path_review",
            },
        )
        start = time.monotonic()
        answer, diagnostics = review_path(
            system,
            anchor["question"],
            anchor["predicted"],
            previous["predicted"],
            captured,
            profile.reader_model,
            profile.answer,
            policy,
            prior_calls=tuple(calls),
            on_call=save_call,
        )
        diagnostics["elapsed_seconds_this_attempt"] = time.monotonic() - start
        result = {"answer": answer, "diagnostics": diagnostics}
        if diagnostics["status"] != "request_error":
            a20.a19.checkpoint(answer_path, identity_sha, qid, result)
    row = a20.score_result(anchor, previous, result["answer"], result["diagnostics"], grades)
    a20.a19.checkpoint(result_path, identity_sha, qid, row)
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=a20.DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260915)
    parser.add_argument("--variants", nargs="+", choices=list(POLICIES), default=[P1, P2])
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--judge-target", type=float, default=82.0)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1 or args.request_rpm <= 0 or args.checkpoint_every < 1:
        raise ValueError("Concurrency, request rate and checkpoint interval must be positive")
    if not 0 < args.judge_target <= 100:
        raise ValueError("Judge target is a percentage in (0, 100]")
    if len(args.variants) != len(set(args.variants)):
        raise ValueError("Ablation variants must be unique")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = args.output_dir.resolve()
    anchors, previous, expected, systems, profile, provenance = a20.prepare(args)
    for source in (Path(provenance["source_dir"]), Path(provenance["ancestor"]["source_dir"])):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Output must be separate from both frozen source runs")
    previous_by_id = {row["question_id"]: row for row in previous}
    full_benchmark = len(anchors) == len(expected)
    routes = {
        name: dict(
            Counter(
                "+".join(
                    allowed_operations(
                        row["question"],
                        row["predicted"],
                        previous_by_id[row["question_id"]]["predicted"],
                        POLICIES[name],
                    )
                )
                or "keep_without_review"
                for row in anchors
            )
        )
        for name in args.variants
    }
    print(
        json.dumps(
            {
                "status": "A19_A18_anchors_and_original_sources_verified",
                "n_selected": len(anchors),
                "full_benchmark": full_benchmark,
                "routes": routes,
                "reader_model": profile.reader_model,
                "judge_model": profile.judge_model,
                "new_a3_a16_a18_a19_calls": 0,
                "tokens_in_selection": False,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.dry_run:
        return
    load_dotenv(ROOT / ".env")
    validate_profile_model_environment(profile)
    for role in ("READER", "EVALUATOR"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    roles = a20.a19.configure_review_roles(profile)
    identity = json.loads(
        json.dumps(
            {
                "experiment": "a20_premise_path_ablation",
                "source": provenance,
                "profile": profile.public_dict(),
                "roles": {key: value.public_dict() for key, value in roles.items()},
                "selection": [row["question_id"] for row in anchors],
                "selection_kind": (
                    "full"
                    if full_benchmark
                    else "selected_diagnostic"
                    if args.question_ids_file
                    else "deterministic_hash_sample"
                ),
                "sample_seed": args.sample_seed,
                "policies": {name: policy_manifest(POLICIES[name]) for name in args.variants},
                "judge": {
                    "prompt_sha256": content_hash(a20.evaluation.JUDGE_PROMPT),
                    "max_output_tokens": a20.JUDGE_TOKENS,
                    "json_mode": True,
                    "refusal_rule": "unchanged evaluation._is_refusal with empty reference",
                    "reuse": "exact A19, then exact A18, then shared successful answer grade",
                },
                "selection_policy": {
                    "F1_primary": True,
                    "tokens_in_selection": False,
                    "judge_target": args.judge_target / 100,
                    "public_reference": a20.PUBLIC_REFERENCE,
                },
                "code_sha256": {
                    relative: a20.a19.sha(ROOT / relative) for relative in DEPENDENCIES
                },
            }
        )
    )
    identity_sha = content_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            saved_manifest = a20.a19.read(manifest_path)
            if not args.resume or saved_manifest["identity"] != identity:
                raise ValueError("Existing output requires --resume with identical frozen identity")
            started_at = saved_manifest["started_at"]
        elif args.resume:
            raise ValueError("Cannot resume without a manifest")
        else:
            started_at = datetime.now(timezone.utc).isoformat()
            if any(path.name != ".run.lock" for path in output.iterdir()):
                raise ValueError("A new ablation requires an empty output directory")

        def save_manifest(status, **extra):
            atomic_write_json(
                manifest_path,
                {"status": status, "identity": identity, "started_at": started_at, **extra},
            )

        for relative in DEPENDENCIES:
            destination = output / "runtime_code" / relative
            if (
                destination.exists()
                and a20.a19.sha(destination) != identity["code_sha256"][relative]
            ):
                raise ValueError(f"Frozen ablation code was modified: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / relative).read_bytes())
        save_manifest("running")
        rows = {name: {} for name in args.variants}
        pending = []
        for anchor in anchors:
            qid = anchor["question_id"]
            stem = hashlib.sha256(qid.encode()).hexdigest()
            for name in args.variants:
                saved = a20.a19.checked_checkpoint(
                    output / name / "result_checkpoints" / f"{stem}.json", identity_sha, qid
                )
                if saved is not None and not a20.needs_retry(saved):
                    rows[name][qid] = saved
                else:
                    pending.append((name, anchor))

        def persist():
            reports = {}
            for name in args.variants:
                ordered = [
                    rows[name][r["question_id"]] for r in anchors if r["question_id"] in rows[name]
                ]
                report = a20.summarize(anchors, ordered, expected)
                reports[name] = report
                atomic_write_json(
                    output / name / f"{name}_results.json",
                    {
                        "system": "PropMem",
                        "variant": name,
                        "gateway_configuration": identity,
                        "summary": report["candidate"],
                        "results": ordered,
                    },
                )
                atomic_write_json(output / name / "comparison_summary.json", report)
                atomic_write_json(
                    output / name / "changed_cases.json", a20.changes(anchors, ordered)
                )
            baseline = next(iter(reports.values()))["baseline"]
            report = {
                "baseline": baseline,
                "variants": reports,
                "selection": a20.select_variant(
                    baseline, reports, target=args.judge_target / 100, full_benchmark=full_benchmark
                ),
            }
            atomic_write_json(output / "ablation_summary.json", report)
            return report

        client = judge_client = None
        try:
            client = create_openai_client(roles["reader"])
            judge_client = create_openai_client(roles["evaluator"])

            def grade(qid, question, expected_answer, answer):
                captured = a20.a19.paired.capture_reader_client(
                    judge_client,
                    output / "judge_traces",
                    {
                        "phase": "a20_judge",
                        "question_id": qid,
                        "answer_sha256": content_hash(answer),
                    },
                )
                return a20.fixed_judge(
                    question, expected_answer, answer, captured, profile.judge_model
                )

            grades = a20.GradeCache(output, identity_sha, grade)
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {
                    executor.submit(
                        run_question,
                        anchor,
                        previous_by_id[anchor["question_id"]],
                        systems[anchor["sample_id"]],
                        client,
                        profile,
                        POLICIES[name],
                        output / name,
                        identity_sha,
                        grades,
                    ): name
                    for name, anchor in pending
                }
                for completed, future in enumerate(as_completed(futures), 1):
                    name = futures[future]
                    row = future.result()
                    rows[name][row["question_id"]] = row
                    if completed % args.checkpoint_every == 0:
                        persist()
                    diag = row["answer_diagnostics"]["quality_review"]
                    short_id = ":".join(row["question_id"].split(":")[:2])
                    print(
                        f"{completed}/{len(pending)} {name} {short_id} "
                        f"{diag['status']} {diag['decision']} judge={row['judge_status']}",
                        flush=True,
                    )
            report = persist()
            errors = sum(value["retryable_rows"] for value in report["variants"].values())
            save_manifest(
                "complete" if not errors else "completed_with_errors",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            print(json.dumps(report["selection"], ensure_ascii=False, indent=2), flush=True)
        except BaseException as exc:
            persist()
            save_manifest("interrupted", error=redact_credentials(str(exc)))
            raise
        finally:
            if client is not None:
                client.close()
            if judge_client is not None:
                judge_client.close()


if __name__ == "__main__":
    main()
