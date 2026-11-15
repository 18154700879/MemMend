#!/usr/bin/env python3
"""Run six preregistered focus/verification interventions on frozen A19 answers."""

from __future__ import annotations

import argparse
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
import run_propmem_scope_ablation as scope

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials
from agents_memory.propmem_focus_mechanisms import (
    VARIANTS,
    mechanism_manifest,
    review_mechanism,
)
from agents_memory.propmem_profiles import validate_profile_model_environment
from agents_memory.propmem_scope_ablation import FULL, review_scope

ROOT = a20.ROOT
DEFAULT_P1 = ROOT / "data/a20_path_ablation_20260915/full1986_p1_p2"
DEFAULT_A3 = ROOT / "data/a16_full_20260912/full1986_paced90/a3_raw_sessions_adjacent_results.json"
DEFAULT_NOFOCUS = ROOT / "data/mechanism_ablation_20260915/scope"
DEFAULT_NOVERIFIER = ROOT / "data/mechanism_ablation_20260915/paths"
DEPENDENCIES = tuple(dict.fromkeys((
    *scope.DEPENDENCIES,
    "src/agents_memory/propmem_focus_mechanisms.py",
    "scripts/run_propmem_focus_mechanisms.py",
)))
NOFOCUS_SOURCE = {"focus_verifier_only", "no_focus_no_verifier"}



def forbidden_client():
    def create(**kwargs):
        raise AssertionError("A frozen control replay attempted a model call")

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def load_controls(args, anchors, previous, systems, profile, provenance):
    controls, shortlist, full_replays, full_provenance = scope.load_controls(
        args, anchors, previous, systems, profile, provenance
    )
    directory = args.nofocus_dir.resolve()
    manifest = a20.a19.read(directory / "manifest.json")
    identity = manifest["identity"]
    if manifest["status"] != "complete" or identity["source"] != provenance:
        raise ValueError("No-focus control must be complete and use the same A19/A18")
    if identity["profile"] != json.loads(json.dumps(profile.public_dict())):
        raise ValueError("No-focus model/sampling profile differs")
    for relative, digest in identity["code_sha256"].items():
        if a20.a19.sha(directory / "runtime_code" / relative) != digest:
            raise ValueError(f"Modified frozen no-focus source: {relative}")
        if relative in DEPENDENCIES and a20.a19.sha(ROOT / relative) != digest:
            raise ValueError(f"Modified inherited no-focus dependency: {relative}")
    path = directory / FULL / f"{FULL}_results.json"
    payload = a20.a19.read(path)
    if payload["gateway_configuration"] != identity:
        raise ValueError("No-focus output and manifest differ")
    nofocus = {r["question_id"]: r for r in payload["results"]}
    if len(nofocus) != len(payload["results"]) or len(nofocus) != 1986:
        raise ValueError("No-focus control needs all 1986 distinct questions")
    parents = {r["question_id"]: r for r in previous}
    nofocus_replays = {}
    for anchor in anchors:
        qid = anchor["question_id"]
        row = nofocus[qid]
        for key in ("question", "sample_id", "ground_truth", "category"):
            if row[key] != anchor[key]:
                raise ValueError(f"No-focus input mismatch: {qid}/{key}")
        if a20.needs_retry(row) or row.get("answer_status") != "ok":
            raise ValueError(f"Unsuccessful no-focus control: {qid}")
        if abs(a20.evaluation.compute_f1(row["predicted"], row["ground_truth"])
               - row["f1"]) > 1e-12:
            raise ValueError(f"No-focus F1 mismatch: {qid}")
        old = row["answer_diagnostics"]["quality_review"]
        answer, replay = review_scope(
            systems[anchor["sample_id"]], anchor["question"], anchor["predicted"],
            parents[qid]["predicted"], forbidden_client(), profile.reader_model,
            profile.answer, FULL, shortlist[qid], prior_calls=old["calls"],
        )
        if answer != row["predicted"] or replay != old:
            raise ValueError(f"No-focus exact replay mismatch: {qid}")
        nofocus_replays[qid] = replay
    verifier_manifest = a20.a19.read(DEFAULT_NOVERIFIER / "manifest.json")
    verifier_identity = verifier_manifest["identity"]
    if verifier_manifest["status"] != "complete" or verifier_identity["source"] != provenance:
        raise ValueError("No-verifier score control must share the frozen A19/A18 ancestors")
    if verifier_identity["profile"] != json.loads(json.dumps(profile.public_dict())):
        raise ValueError("No-verifier scoring profile differs")
    verifier_name = "p1_frozen_proposals_no_verifier"
    verifier_path = DEFAULT_NOVERIFIER / verifier_name / f"{verifier_name}_results.json"
    verifier_payload = a20.a19.read(verifier_path)
    if verifier_payload["gateway_configuration"] != verifier_identity:
        raise ValueError("No-verifier control identity differs")
    verifier_rows = {r["question_id"]: r for r in verifier_payload["results"]}
    if len(verifier_rows) != len(verifier_payload["results"]) or len(verifier_rows) != 1986:
        raise ValueError("No-verifier control needs all 1986 distinct questions")
    for anchor in anchors:
        qid = anchor["question_id"]
        row = verifier_rows[qid]
        if any(row[k] != anchor[k] for k in ("question", "sample_id", "ground_truth", "category")):
            raise ValueError(f"No-verifier score input mismatch: {qid}")
        proposal = full_replays[qid].get("proposal_validation") or {}
        wanted = "None" if proposal.get("valid") and proposal.get("decision") == "ABSTAIN" else (
            anchor["predicted"]
        )
        if row["predicted"] != wanted or a20.needs_retry(row):
            raise ValueError(f"No-verifier frozen counterfactual mismatch: {qid}")
        if abs(a20.evaluation.compute_f1(wanted, row["ground_truth"]) - row["f1"]) > 1e-12:
            raise ValueError(f"No-verifier control F1 mismatch: {qid}")
    retrieved_name = "p1_retrieved_only"
    retrieved_path = directory / retrieved_name / f"{retrieved_name}_results.json"
    retrieved_payload = a20.a19.read(retrieved_path)
    if retrieved_payload["gateway_configuration"] != identity:
        raise ValueError("Retrieved-only score control identity differs")
    retrieved_rows = {r["question_id"]: r for r in retrieved_payload["results"]}
    if len(retrieved_rows) != len(retrieved_payload["results"]) or len(retrieved_rows) != 1986:
        raise ValueError("Retrieved-only score control needs all 1986 distinct questions")
    for anchor in anchors:
        row = retrieved_rows[anchor["question_id"]]
        if any(row[k] != anchor[k] for k in ("question", "sample_id", "ground_truth", "category")):
            raise ValueError("Retrieved-only score control question changed")
        if a20.needs_retry(row) or abs(
            a20.evaluation.compute_f1(row["predicted"], row["ground_truth"]) - row["f1"]
        ) > 1e-12:
            raise ValueError("Invalid retrieved-only score control")
    return controls, nofocus, {
        "full": full_replays, "none": nofocus_replays, "no_verifier_rows": verifier_rows,
        "retrieved_rows": retrieved_rows,
    }, {
        "full": full_provenance,
        "nofocus_dir": str(directory),
        "nofocus_manifest_sha256": a20.a19.sha(directory / "manifest.json"),
        "nofocus_results_sha256": a20.a19.sha(path),
        "all_nofocus_prompts_replayed": len(nofocus_replays),
        "no_verifier_score_manifest_sha256": a20.a19.sha(DEFAULT_NOVERIFIER / "manifest.json"),
        "no_verifier_score_results_sha256": a20.a19.sha(verifier_path),
        "retrieved_score_results_sha256": a20.a19.sha(retrieved_path),
    }


def frozen_diagnostic(variant, question_id, replays):
    return replays["none" if variant in NOFOCUS_SOURCE else "full"][question_id]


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
    anchor, previous, system, client, profile, variant, frozen,
    output, identity_sha, grades,
):
    qid = anchor["question_id"]
    stem = hashlib.sha256(qid.encode()).hexdigest()
    row_path = output / "result_checkpoints" / f"{stem}.json"
    saved = a20.a19.checked_checkpoint(row_path, identity_sha, qid)
    if saved is not None and not a20.needs_retry(saved):
        return saved
    answer_path = output / "answer_checkpoints" / f"{stem}.json"
    calls_path = output / "review_calls" / f"{stem}.json"
    result = a20.a19.checked_checkpoint(answer_path, identity_sha, qid)
    if result is None:
        calls = a20.a19.checked_checkpoint(calls_path, identity_sha, qid) or []

        def save_call(record):
            calls.append(record)
            a20.a19.checkpoint(calls_path, identity_sha, qid, calls)

        captured = a20.a19.paired.capture_reader_client(
            client, output / "reader_traces", {
                "variant": variant, "sample_id": anchor["sample_id"],
                "question_id": qid, "phase": "focus_mechanisms",
            },
        )
        answer, diagnostic = review_mechanism(
            system, anchor["question"], anchor["predicted"], previous["predicted"],
            captured, profile.reader_model, profile.answer, variant,
            frozen_diagnostic=frozen, prior_calls=calls, on_call=save_call,
        )
        result = {"answer": answer, "diagnostics": diagnostic}
        if diagnostic["status"] != "request_error":
            a20.a19.checkpoint(answer_path, identity_sha, qid, result)
    row = a20.score_result(anchor, previous, result["answer"], result["diagnostics"], grades)
    row["judge_reused"] = row["judge_reuse_source"] in (
        "a19", "a18", "a20_shared", "exact_frozen_control"
    )
    row["experiment_origin"] = (
        "frozen_proposal_counterfactual" if variant == "no_focus_no_verifier"
        else "frozen_proposal_new_verifier" if variant in (
            "focus_proposer_only", "focus_verifier_only", "verifier_with_rationale"
        ) else "new_p1_review"
    )
    a20.a19.checkpoint(row_path, identity_sha, qid, row)
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=a20.DEFAULT_SOURCE)
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1)
    parser.add_argument("--a3-results", type=Path, default=DEFAULT_A3)
    parser.add_argument("--nofocus-dir", type=Path, default=DEFAULT_NOFOCUS)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/mechanism_extension_20260916/focus_mechanisms")
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260915)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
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
    controls, nofocus, replay, control_provenance = load_controls(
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
        args.nofocus_dir.resolve(),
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
                "experiment": "p1_focus_mechanisms_extension",
                "source": provenance,
                "controls": control_provenance,
                "profile": profile.public_dict(),
                "roles": {k: r.public_dict() for k, r in roles.items()},
                "variants": {name: mechanism_manifest(name) for name in args.variants},
                "selection": [r["question_id"] for r in anchors],
                "sample_seed": args.sample_seed,
                "code_sha256": {p: a20.a19.sha(ROOT / p) for p in DEPENDENCIES},
                "judge": {
                    "prompt_sha256": content_hash(a20.evaluation.JUDGE_PROMPT),
                    "max_output_tokens": a20.JUDGE_TOKENS,
                    "reuse": "A19, A18, exact P1, no-focus, no-verifier, retrieved, shared cache",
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
                            "type": "frozen_proposal_counterfactual"
                            if name == "no_focus_no_verifier"
                            else "mixed_frozen_and_new_model_calls",
                            "source": provenance,
                            "arm": mechanism_manifest(name),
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
                        "phase": "focus_mechanisms_judge",
                        "question_id": qid,
                        "answer_sha256": content_hash(answer),
                    },
                )
                return a20.fixed_judge(
                    question, expected_answer, answer, captured, profile.judge_model
                )

            grades = ExactGrades(
                output, identity_sha, grade,
                [anchors, previous, list(controls.values()), list(nofocus.values()),
                 list(replay["no_verifier_rows"].values()), list(replay["retrieved_rows"].values())]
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
                        frozen_diagnostic(name, anchor["question_id"], replay),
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
