#!/usr/bin/env python3
"""Run P1 with retrieved records, full records, or full records plus focus."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import run_propmem_a20_reuse as a20

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials
from agents_memory.propmem_premise_paths import P1
from agents_memory.propmem_profiles import validate_profile_model_environment
from agents_memory.propmem_scope_ablation import (
    FOCUS,
    VARIANTS,
    review_scope,
    scope_manifest,
)

ROOT = a20.ROOT
DEFAULT_P1 = ROOT / "data/a20_path_ablation_20260915/full1986_p1_p2"
DEFAULT_A3 = ROOT / "data/a16_full_20260912/full1986_paced90/a3_raw_sessions_adjacent_results.json"
DEPENDENCIES = (
    *a20.DEPENDENCIES,
    "src/agents_memory/propmem_premise_paths.py",
    "src/agents_memory/propmem_scope_ablation.py",
    "scripts/run_propmem_scope_ablation.py",
)


def forbidden_client():
    def create(**kwargs):
        raise AssertionError("A frozen control replay attempted a model call")

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def load_controls(args, anchors, previous, systems, profile, provenance):
    manifest = a20.a19.read(args.p1_dir / "manifest.json")
    if manifest["status"] != "complete" or manifest["identity"]["source"] != provenance:
        raise ValueError("Frozen P1 control must use the exact A19/A18 sources")
    for relative, digest in manifest["identity"]["code_sha256"].items():
        if a20.a19.sha(args.p1_dir / "runtime_code" / relative) != digest:
            raise ValueError(f"Frozen P1 source was modified: {relative}")
        if relative in DEPENDENCIES and a20.a19.sha(ROOT / relative) != digest:
            raise ValueError(f"Inherited P1 dependency differs: {relative}")
    result_file = args.p1_dir / P1 / f"{P1}_results.json"
    payload = a20.a19.read(result_file)
    if payload["gateway_configuration"] != manifest["identity"]:
        raise ValueError("P1 manifest and result configuration differ")
    indexed = {r["question_id"]: r for r in payload["results"]}
    a3_payload = a20.a19.read(args.a3_results)
    a3 = {r["question_id"]: r for r in a3_payload["results"]}
    if len(indexed) != 1986 or len(a3) != 1986:
        raise ValueError("Controls must contain all 1,986 distinct questions")
    previous_by_id = {r["question_id"]: r for r in previous}
    replays = {}
    shortlist = {}
    for anchor in anchors:
        qid = anchor["question_id"]
        control, initial = indexed[qid], a3[qid]
        for row in (control, initial):
            for key in ("question", "sample_id", "ground_truth", "category"):
                if row[key] != anchor[key]:
                    raise ValueError(f"Control question mismatch: {qid} {key}")
            if row.get("answer_status") != "ok" or row.get("judge_status") != "ok":
                raise ValueError(f"Unsuccessful control: {qid}")
            if (
                abs(a20.evaluation.compute_f1(row["predicted"], row["ground_truth"]) - row["f1"])
                > 1e-12
            ):
                raise ValueError(f"Control F1 mismatch: {qid}")
        system = systems[anchor["sample_id"]]
        raw_ids = initial["answer_diagnostics"]["raw_session_ids"]
        serialized = system._serialize_raw_sessions([system.raw_sessions[s] for s in raw_ids])
        if (
            hashlib.sha256(serialized.encode()).hexdigest()
            != initial["answer_diagnostics"]["reader_evidence_sha256"]
        ):
            raise ValueError(f"A3 evidence mismatch: {qid}")
        shortlist[qid] = raw_ids
        diagnostic = control["answer_diagnostics"]["quality_review"]
        calls = diagnostic["calls"]
        replayed_answer, replayed = review_scope(
            system,
            anchor["question"],
            anchor["predicted"],
            previous_by_id[qid]["predicted"],
            forbidden_client(),
            profile.reader_model,
            profile.answer,
            FOCUS,
            raw_ids,
            prior_calls=calls,
        )
        if replayed_answer != control["predicted"] or replayed["status"] != diagnostic["status"]:
            raise ValueError(f"Frozen control replay changed the decision: {qid}")
        if replayed["calls"] != calls:
            raise ValueError(f"Frozen control replay failed to consume its calls: {qid}")
        replays[qid] = replayed
    return (
        indexed,
        shortlist,
        replays,
        {
            "p1_manifest_sha256": a20.a19.sha(args.p1_dir / "manifest.json"),
            "p1_results_sha256": a20.a19.sha(result_file),
            "a3_results_sha256": a20.a19.sha(args.a3_results),
            "all_control_prompt_hashes_replayed": len(replays),
            "historical_control_calls": sum(len(r["calls"]) for r in replays.values()),
        },
    )


class ExactGrades(a20.GradeCache):
    def __init__(self, output, identity_sha, grade, controls):
        super().__init__(output, identity_sha, grade)
        self.exact = {}
        for rows in controls:
            for row in rows:
                key = content_hash(
                    [row["question_id"], row["question"], row["ground_truth"], row["predicted"]]
                )
                self.exact.setdefault(key, {k: row[k] for k in a20.SCORE_FIELDS if k != "f1"})

    def get(self, question_id, question, expected, answer):
        saved = self.exact.get(content_hash([question_id, question, expected, answer]))
        if saved is not None:
            return dict(saved), "exact_frozen_control"
        return super().get(question_id, question, expected, answer)


def run_question(
    anchor,
    previous,
    system,
    client,
    profile,
    variant,
    ids,
    control,
    replay,
    output,
    identity_sha,
    grades,
    fresh_control,
):
    qid = anchor["question_id"]
    stem = hashlib.sha256(qid.encode()).hexdigest()
    row_path = output / "result_checkpoints" / f"{stem}.json"
    saved = a20.a19.checked_checkpoint(row_path, identity_sha, qid)
    if saved is not None and not a20.needs_retry(saved):
        return saved
    if variant == FOCUS and not fresh_control:
        row = copy.deepcopy(control)
        row["answer_diagnostics"]["quality_review"] = {
            **replay,
            "historical_calls_reused": True,
        }
        row["experiment_origin"] = "frozen_control_exact_prompt_replay"
        row["judge_reuse_source"] = "p1_frozen"
        a20.a19.checkpoint(row_path, identity_sha, qid, row)
        return row
    answer_path = output / "answer_checkpoints" / f"{stem}.json"
    calls_path = output / "review_calls" / f"{stem}.json"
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
                "variant": variant,
                "sample_id": anchor["sample_id"],
                "question_id": qid,
                "phase": "scope_ablation",
            },
        )
        answer, diagnostic = review_scope(
            system,
            anchor["question"],
            anchor["predicted"],
            previous["predicted"],
            captured,
            profile.reader_model,
            profile.answer,
            variant,
            ids,
            prior_calls=calls,
            on_call=save_call,
        )
        result = {"answer": answer, "diagnostics": diagnostic}
        if diagnostic["status"] != "request_error":
            a20.a19.checkpoint(answer_path, identity_sha, qid, result)
    row = a20.score_result(anchor, previous, result["answer"], result["diagnostics"], grades)
    row["experiment_origin"] = "new_model_run"
    a20.a19.checkpoint(row_path, identity_sha, qid, row)
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=a20.DEFAULT_SOURCE)
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1)
    parser.add_argument("--a3-results", type=Path, default=DEFAULT_A3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260915)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--fresh-control", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if min(args.concurrency, args.request_rpm, args.checkpoint_every) <= 0:
        raise ValueError("Concurrency, request rate and checkpoint interval must be positive")
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("Duplicate variants")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = args.output_dir.resolve()
    anchors, previous, expected, systems, profile, provenance = a20.prepare(args)
    controls, ids, replay, control_provenance = load_controls(
        args,
        anchors,
        previous,
        systems,
        profile,
        provenance,
    )
    print(
        json.dumps(
            {
                "status": "sources_and_control_prompts_verified",
                "questions": len(anchors),
                "variants": args.variants,
                "fresh_control": args.fresh_control,
                **control_provenance,
            }
        ),
        flush=True,
    )
    if args.dry_run:
        return
    for source in (
        args.source_dir.resolve(),
        args.p1_dir.resolve(),
        Path(provenance["ancestor"]["source_dir"]),
    ):
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Output must be separate from historical results")
    validate_profile_model_environment(profile)
    for role in ("READER", "EVALUATOR"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    roles = a20.a19.configure_review_roles(profile)
    identity = json.loads(
        json.dumps(
            {
                "experiment": "p1_evidence_scope_ablation",
                "source": provenance,
                "controls": control_provenance,
                "profile": profile.public_dict(),
                "roles": {k: r.public_dict() for k, r in roles.items()},
                "variants": {name: scope_manifest(name) for name in args.variants},
                "selection": [r["question_id"] for r in anchors],
                "fresh_control": args.fresh_control,
                "sample_seed": args.sample_seed,
                "code_sha256": {p: a20.a19.sha(ROOT / p) for p in DEPENDENCIES},
                "judge": {
                    "prompt_sha256": content_hash(a20.evaluation.JUDGE_PROMPT),
                    "max_output_tokens": a20.JUDGE_TOKENS,
                    "reuse": "A19 then A18 then exact P1 then shared cache",
                },
            }
        )
    )
    identity_sha = content_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    previous_by_id = {r["question_id"]: r for r in previous}
    rows = {name: {} for name in args.variants}
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            old = a20.a19.read(manifest_path)
            if not args.resume or old["identity"] != identity:
                raise ValueError("Resume requires the identical frozen experiment")
            started = old["started_at"]
        else:
            if args.resume or any(p.name != ".run.lock" for p in output.iterdir()):
                raise ValueError("A new experiment requires an empty output directory")
            started = datetime.now(timezone.utc).isoformat()
        for path in DEPENDENCIES:
            destination = output / "runtime_code" / path
            if destination.exists() and a20.a19.sha(destination) != identity["code_sha256"][path]:
                raise ValueError(f"Runtime snapshot changed: {path}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / path).read_bytes())

        def manifest(status, **extra):
            atomic_write_json(
                manifest_path,
                {
                    "status": status,
                    "identity": identity,
                    "started_at": started,
                    **extra,
                },
            )

        def persist():
            reports = {}
            for name in args.variants:
                ordered = [
                    rows[name][a["question_id"]] for a in anchors if a["question_id"] in rows[name]
                ]
                reports[name] = a20.summarize(anchors, ordered, expected)
                atomic_write_json(
                    output / name / f"{name}_results.json",
                    {
                        "system": "PropMem",
                        "variant": name,
                        "gateway_configuration": identity,
                        "experiment_metadata": {
                            "type": "frozen_control"
                            if name == FOCUS and not args.fresh_control
                            else "new_model_run",
                            "source": provenance,
                            "arm": scope_manifest(name),
                        },
                        "summary": reports[name]["candidate"],
                        "results": ordered,
                    },
                )
                atomic_write_json(output / name / "comparison_summary.json", reports[name])
                atomic_write_json(
                    output / name / "changed_cases.json", a20.changes(anchors, ordered)
                )
            atomic_write_json(output / "ablation_summary.json", {"variants": reports})
            return reports

        pending = []
        for anchor in anchors:
            qid = anchor["question_id"]
            stem = hashlib.sha256(qid.encode()).hexdigest()
            for name in args.variants:
                saved = a20.a19.checked_checkpoint(
                    output / name / "result_checkpoints" / f"{stem}.json",
                    identity_sha,
                    qid,
                )
                if saved is not None and not a20.needs_retry(saved):
                    rows[name][qid] = saved
                else:
                    pending.append((name, anchor))
        random.Random(args.sample_seed).shuffle(pending)
        manifest("running")
        client = judge_client = None
        try:
            client = create_openai_client(roles["reader"])
            judge_client = create_openai_client(roles["evaluator"])

            def grade(qid, question, expected_answer, answer):
                captured = a20.a19.paired.capture_reader_client(
                    judge_client,
                    output / "judge_traces",
                    {
                        "phase": "scope_judge",
                        "question_id": qid,
                        "answer_sha256": content_hash(answer),
                    },
                )
                return a20.fixed_judge(
                    question, expected_answer, answer, captured, profile.judge_model
                )

            grades = ExactGrades(
                output, identity_sha, grade, [anchors, previous, list(controls.values())]
            )
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {
                    executor.submit(
                        run_question,
                        anchor,
                        previous_by_id[anchor["question_id"]],
                        systems[anchor["sample_id"]],
                        client,
                        profile,
                        name,
                        ids[anchor["question_id"]],
                        controls[anchor["question_id"]],
                        replay[anchor["question_id"]],
                        output / name,
                        identity_sha,
                        grades,
                        args.fresh_control,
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
                    print(
                        f"{completed}/{len(pending)} {name} "
                        f"{':'.join(row['question_id'].split(':')[:2])} "
                        f"{diag['status']} judge={row['judge_status']}",
                        flush=True,
                    )
            reports = persist()
            errors = sum(r["retryable_rows"] for r in reports.values())
            manifest(
                "complete" if not errors else "completed_with_errors",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            print(json.dumps({"retryable_rows": errors}), flush=True)
        except BaseException as exc:
            persist()
            manifest("interrupted", error=redact_credentials(str(exc)))
            raise
        finally:
            if client is not None:
                client.close()
            if judge_client is not None:
                judge_client.close()


if __name__ == "__main__":
    main()
