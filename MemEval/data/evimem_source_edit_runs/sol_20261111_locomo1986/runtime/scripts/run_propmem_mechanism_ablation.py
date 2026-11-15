#!/usr/bin/env python3
"""Frozen P1 proposal/no-verifier and A18+P1 mechanism interventions.

The first intervention reuses proposals, never regenerates them. The second
replays every unchanged P1 request and only reviews newly exposed A18 answers.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import run_propmem_a20_reuse as a20
from dotenv import load_dotenv

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials
from agents_memory.propmem_premise_paths import P1, POLICIES, policy_manifest, review_path
from agents_memory.propmem_profiles import validate_profile_model_environment

ROOT = a20.ROOT
NO_VERIFIER = "p1_frozen_proposals_no_verifier"
DIRECT = "a18_plus_p1"
VARIANTS = (NO_VERIFIER, DIRECT)
DEFAULT_P1 = ROOT / "data/a20_path_ablation_20260915/full1986_p1_p2"
DEPENDENCIES = (
    *a20.DEPENDENCIES,
    "src/agents_memory/propmem_premise_paths.py",
    "scripts/run_propmem_mechanism_ablation.py",
    "scripts/audit_propmem_mechanism_ablation.py",
)


def no_api_client():
    def fail(**kwargs):
        raise AssertionError("Frozen replay attempted a new model request")

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))


def replay_p1(anchor, previous, system, profile, source_row):
    """Rebuild actual prompts using frozen code and verify every saved call hash."""
    old = source_row["answer_diagnostics"]["quality_review"]
    answer, diag = review_path(
        system,
        anchor["question"],
        anchor["predicted"],
        previous["predicted"],
        no_api_client(),
        profile.reader_model,
        profile.answer,
        POLICIES[P1],
        prior_calls=old["calls"],
    )
    if diag["status"] == "request_error":
        raise ValueError("Frozen replay exhausted or mismatched saved calls")
    if answer != source_row["predicted"] or diag["status"] != old["status"]:
        raise ValueError("Frozen P1 response/decision replay differs from source")
    if diag["calls"] != old["calls"]:
        raise ValueError("Frozen P1 replay did not consume exactly the saved calls")
    for field in ("proposal", "proposal_validation", "verification", "verification_validation"):
        if diag.get(field) != old.get(field):
            raise ValueError(f"Frozen P1 replay differs in {field}")
    return answer, diag


def frozen_no_verifier(anchor, replayed):
    """Intervene after validated proposal; retain source/protocol and routing gates."""
    old = replayed[1]
    proposal = old.get("proposal_validation") or {}
    accepted = proposal.get("valid") and proposal.get("decision") == "ABSTAIN"
    if accepted and proposal.get("answer") != "None":
        raise ValueError("Validated ABSTAIN must yield exactly None")
    diag = {
        "version": 1,
        "variant": NO_VERIFIER,
        "status": "accepted" if accepted else "kept",
        "decision": "ABSTAIN" if accepted else "KEEP",
        "calls": [],
        "allowed_operations": old["allowed_operations"],
        "proposal": copy.deepcopy(old.get("proposal")),
        "proposal_validation": copy.deepcopy(old.get("proposal_validation")),
        "evidence_sha256": old.get("evidence_sha256"),
        "mechanism": {
            "intervention": "frozen_validated_proposal_without_independent_verification",
            "new_proposals_generated": False,
            "independent_verification_disabled": True,
            "original_review_status": old["status"],
            "reused_proposal_calls": [
                copy.deepcopy(c) for c in old["calls"] if c["stage"].startswith("proposal_")
            ],
            "ignored_historical_verification_calls": sum(
                c["stage"] == "semantic_verification" for c in old["calls"]
            ),
        },
    }
    return "None" if accepted else anchor["predicted"], diag


def reused_direct(replayed):
    answer, source = replayed
    diag = copy.deepcopy(source)
    diag["variant"] = DIRECT
    diag["mechanism"] = {
        "intervention": "P1_directly_on_A18_without_A19",
        "frozen_p1_reused": True,
        "all_rebuilt_prompt_hashes_match": True,
        "reused_calls": diag["calls"],
    }
    diag["calls"] = []
    return answer, diag


def read_frozen_p1(directory, anchors, previous, systems, profile, provenance):
    directory = directory.resolve()
    manifest_path = directory / "manifest.json"
    manifest = a20.a19.read(manifest_path)
    identity = manifest["identity"]
    if manifest["status"] != "complete" or identity["experiment"] != "a20_premise_path_ablation":
        raise ValueError("Requires a complete frozen P1 path experiment")
    if identity["source"] != provenance:
        raise ValueError("P1 source A19/A18 differs from the prepared ancestors")
    if identity["profile"] != json.loads(json.dumps(profile.public_dict())):
        raise ValueError("P1 model profile differs")
    for relative, expected in identity["code_sha256"].items():
        if a20.a19.sha(directory / "runtime_code" / relative) != expected:
            raise ValueError(f"Frozen P1 code changed: {relative}")
        if a20.a19.sha(ROOT / relative) != expected:
            raise ValueError(f"Inherited P1 code changed: {relative}")
    result_path = directory / P1 / f"{P1}_results.json"
    payload = a20.a19.read(result_path)
    if payload["gateway_configuration"] != identity:
        raise ValueError("Frozen P1 output identity mismatch")
    rows = {row["question_id"]: row for row in payload["results"]}
    if len(rows) != len(payload["results"]) or set(rows) != set(identity["selection"]):
        raise ValueError("P1 question inventory mismatch")
    traces, trace_inventory = Counter(), []
    for path in sorted((directory / P1 / "reader_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        request, response = trace["request"], trace["response"]
        wanted = a20.chat_completion_kwargs(
            model=profile.reader_model,
            messages=request["messages"],
            max_output_tokens=POLICIES[P1].review_policy.max_output_tokens,
            json_mode=True,
            temperature=profile.answer.temperature,
        )
        if request != wanted:
            raise ValueError("Frozen P1 request parameters differ")
        choice = response["choices"][0]
        traces[
            (
                trace["metadata"]["question_id"],
                content_hash(request["messages"][0]["content"]),
                choice["message"]["content"] or "",
                choice["finish_reason"],
                response["model"],
            )
        ] += 1
        trace_inventory.append(
            {"path": str(path.relative_to(directory)), "sha256": a20.a19.sha(path)}
        )
    expected_traces = Counter(
        (r["question_id"], c["prompt_sha256"], c["response_text"], c["finish_reason"], c["model"])
        for r in rows.values()
        for c in r["answer_diagnostics"]["quality_review"]["calls"]
    )
    if traces != expected_traces:
        raise ValueError("Frozen P1 traces differ from saved calls")
    by_previous = {r["question_id"]: r for r in previous}
    replayed, counts, details = {}, Counter(), []
    for anchor in anchors:
        qid = anchor["question_id"]
        old = rows[qid]
        for key in ("question", "sample_id", "ground_truth", "category"):
            if anchor[key] != old[key]:
                raise ValueError(f"P1 input mismatch: {key}")
        if a20.needs_retry(old):
            raise ValueError("Frozen P1 has incomplete output")
        if (
            abs(a20.evaluation.compute_f1(old["predicted"], old["ground_truth"]) - old["f1"])
            > 1e-12
        ):
            raise ValueError("Frozen P1 F1 mismatch")
        parent = by_previous[qid]
        same = anchor["predicted"] == parent["predicted"]
        # Pass the A18 row itself for unchanged inputs, rebuilding the exact
        # counterfactual A18+P1 requests instead of relying on string equality.
        replayed[qid] = replay_p1(
            parent if same else anchor, parent, systems[anchor["sample_id"]], profile, old
        )
        diag = replayed[qid][1]
        counts["a18_p1_reused_questions" if same else "a18_p1_new_questions"] += 1
        proposal = diag.get("proposal_validation") or {}
        legal = bool(proposal.get("valid") and proposal.get("decision") == "ABSTAIN")
        counts["legal_frozen_abstain_proposals"] += legal
        counts["rebuilt_matching_calls"] += len(diag["calls"])
        details.append(
            {
                "question_id": qid,
                "direct_a18_reuse": same,
                "source_prediction_sha256": content_hash(old["predicted"]),
                "frozen_proposal_accepted_without_verifier": legal,
                "matched_prompt_hashes": [c["prompt_sha256"] for c in diag["calls"]],
            }
        )
    frozen = {
        "source_dir": str(directory),
        "manifest_sha256": a20.a19.sha(manifest_path),
        "results_sha256": a20.a19.sha(result_path),
        "reader_trace_inventory_sha256": content_hash(trace_inventory),
        "request_and_response_traces_verified": len(trace_inventory),
        "counts": dict(counts),
        "replay_verification_sha256": content_hash(details),
    }
    return (
        rows,
        replayed,
        frozen,
        {"summary": frozen, "questions": details, "traces": trace_inventory},
    )


def score_answer(base, answer, diagnostics, known, grades):
    row = copy.deepcopy(base)
    row["predicted"] = answer
    row["answer_diagnostics"]["quality_review"] = diagnostics
    row["answer_diagnostics"]["quality_anchor_sha256"] = content_hash(base["predicted"])
    row["shared_anchor_result"] = answer == base["predicted"]
    row["shared_baseline_result"] = False
    for origin, old in known:
        if any(row[k] != old[k] for k in ("question_id", "question", "ground_truth")):
            raise ValueError("Grade reuse must match the exact question and reference")
        if answer == old["predicted"]:
            row.update({key: old[key] for key in a20.SCORE_FIELDS})
            break
    else:
        grade, origin = grades.get(row["question_id"], row["question"], row["ground_truth"], answer)
        row.update(grade)
        row["f1"] = a20.evaluation.compute_f1(answer, row["ground_truth"])
    row["judge_reuse_source"] = origin
    row["judge_reused"] = origin in ("a19", "p1", "a18", "a20_shared")
    return row


def run_question(
    name,
    anchor,
    previous,
    frozen_row,
    replayed,
    system,
    client,
    profile,
    output,
    identity_sha,
    grades,
):
    qid = anchor["question_id"]
    stem = hashlib.sha256(qid.encode()).hexdigest()
    result_path = output / "result_checkpoints" / f"{stem}.json"
    answer_path = output / "answer_checkpoints" / f"{stem}.json"
    calls_path = output / "review_calls" / f"{stem}.json"
    saved = a20.a19.checked_checkpoint(result_path, identity_sha, qid)
    if saved is not None and not a20.needs_retry(saved):
        return saved
    result = a20.a19.checked_checkpoint(answer_path, identity_sha, qid)
    if result is None:
        if name == NO_VERIFIER:
            answer, diag = frozen_no_verifier(anchor, replayed)
        elif anchor["predicted"] == previous["predicted"]:
            answer, diag = reused_direct(replayed)
        else:
            calls = a20.a19.checked_checkpoint(calls_path, identity_sha, qid) or []

            def save_call(record):
                calls.append(record)
                a20.a19.checkpoint(calls_path, identity_sha, qid, calls)

            captured = a20.a19.paired.capture_reader_client(
                client,
                output / "reader_traces",
                {
                    "variant": name,
                    "sample_id": anchor["sample_id"],
                    "question_id": qid,
                    "phase": "a18_direct_p1_review",
                },
            )
            started = time.monotonic()
            answer, diag = review_path(
                system,
                previous["question"],
                previous["predicted"],
                previous["predicted"],
                captured,
                profile.reader_model,
                profile.answer,
                POLICIES[P1],
                prior_calls=calls,
                on_call=save_call,
            )
            diag["variant"] = DIRECT
            diag["elapsed_seconds_this_attempt"] = time.monotonic() - started
            diag["mechanism"] = {
                "intervention": "P1_directly_on_A18_without_A19",
                "frozen_p1_reused": False,
            }
        result = {"answer": answer, "diagnostics": diag}
        if diag["status"] != "request_error":
            a20.a19.checkpoint(answer_path, identity_sha, qid, result)
    row = score_answer(
        anchor if name == NO_VERIFIER else previous,
        result["answer"],
        result["diagnostics"],
        [("a19", anchor), ("p1", frozen_row), ("a18", previous)],
        grades,
    )
    a20.a19.checkpoint(result_path, identity_sha, qid, row)
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=a20.DEFAULT_SOURCE)
    parser.add_argument("--p1-source-dir", type=Path, default=DEFAULT_P1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260915)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if min(args.concurrency, args.request_rpm, args.checkpoint_every) <= 0:
        raise ValueError("Concurrency, request rate and checkpoint interval must be positive")
    if len(args.variants) != len(set(args.variants)):
        raise ValueError("Duplicate variants")
    return args


def main(argv=None):
    args = parse_args(argv)
    anchors, previous, expected, systems, profile, provenance = a20.prepare(args)
    output = args.output_dir.resolve()
    for source in (
        args.source_dir.resolve(),
        args.p1_source_dir.resolve(),
        Path(provenance["ancestor"]["source_dir"]),
    ):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Output must be separate from all frozen sources")
    p1_rows, replayed, frozen, verification = read_frozen_p1(
        args.p1_source_dir, anchors, previous, systems, profile, provenance
    )
    print(
        json.dumps(
            {
                "status": "all_frozen_inputs_and_rebuilt_prompts_verified",
                "n_selected": len(anchors),
                **frozen["counts"],
            }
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
                "experiment": "a20_mechanism_interventions",
                "version": 1,
                "source": provenance,
                "frozen_p1_source": frozen,
                "profile": profile.public_dict(),
                "roles": {key: value.public_dict() for key, value in roles.items()},
                "selection": [r["question_id"] for r in anchors],
                "full_benchmark": len(anchors) == len(expected),
                "policies": {
                    name: {
                        "parent": policy_manifest(POLICIES[P1]),
                        "intervention": "frozen_proposals_remove_verifier"
                        if name == NO_VERIFIER
                        else "remove_A19_run_P1_on_A18_reuse_exact_matching_requests",
                        "new_proposals_generated": name != NO_VERIFIER,
                    }
                    for name in args.variants
                },
                "judge": {
                    "prompt_sha256": content_hash(a20.evaluation.JUDGE_PROMPT),
                    "max_output_tokens": 512,
                    "json_mode": True,
                    "reuse": "exact A19, P1, A18, then shared successful exact-answer grade",
                },
                "selection_policy": {"F1_primary": True, "tokens_in_selection": False},
                "code_sha256": {p: a20.a19.sha(ROOT / p) for p in DEPENDENCIES},
            }
        )
    )
    identity_sha = content_hash(identity)
    previous_by_id = {r["question_id"]: r for r in previous}
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            saved = a20.a19.read(manifest_path)
            if not args.resume or saved["identity"] != identity:
                raise ValueError("Existing output requires --resume and identical identity")
            started_at = saved["started_at"]
        else:
            if args.resume or any(p.name != ".run.lock" for p in output.iterdir()):
                raise ValueError(
                    "New experiment requires an empty output; resume requires manifest"
                )
            started_at = datetime.now(timezone.utc).isoformat()

        def save_manifest(status, **extra):
            atomic_write_json(
                manifest_path,
                {"status": status, "identity": identity, "started_at": started_at, **extra},
            )

        for relative, sha in identity["code_sha256"].items():
            destination = output / "runtime_code" / relative
            if destination.exists() and a20.a19.sha(destination) != sha:
                raise ValueError("Frozen mechanism code was modified")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / relative).read_bytes())
        atomic_write_json(output / "frozen_input_verification.json", verification)
        save_manifest("running")
        rows = {name: {} for name in args.variants}

        def persist():
            reports = {}
            for name in args.variants:
                ordered = [
                    rows[name][r["question_id"]] for r in anchors if r["question_id"] in rows[name]
                ]
                report = a20.summarize(anchors, ordered, expected)
                report["comparison_vs_a18"] = a20.summarize(previous, ordered, expected)
                report["comparison_vs_p1"] = a20.summarize(
                    [p1_rows[r["question_id"]] for r in anchors], ordered, expected
                )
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
            report = {
                "variants": reports,
                "tokens_used_for_selection": False,
                "frozen_proposal_intervention_not_fresh_generation": True,
            }
            atomic_write_json(output / "ablation_summary.json", report)
            return report

        client = judge_client = None
        try:
            client = create_openai_client(roles["reader"])
            judge_client = create_openai_client(roles["evaluator"])

            def grade(qid, question, reference, answer):
                captured = a20.a19.paired.capture_reader_client(
                    judge_client,
                    output / "judge_traces",
                    {
                        "phase": "mechanism_judge",
                        "question_id": qid,
                        "answer_sha256": content_hash(answer),
                    },
                )
                return a20.fixed_judge(question, reference, answer, captured, profile.judge_model)

            grades = a20.GradeCache(output, identity_sha, grade)
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {
                    executor.submit(
                        run_question,
                        name,
                        anchor,
                        previous_by_id[anchor["question_id"]],
                        p1_rows[anchor["question_id"]],
                        replayed[anchor["question_id"]],
                        systems[anchor["sample_id"]],
                        client,
                        profile,
                        output / name,
                        identity_sha,
                        grades,
                    ): name
                    for name in args.variants
                    for anchor in anchors
                }
                for count, future in enumerate(as_completed(futures), 1):
                    name = futures[future]
                    row = future.result()
                    rows[name][row["question_id"]] = row
                    if count % args.checkpoint_every == 0:
                        persist()
                        print(json.dumps({"completed": count, "total": len(futures)}), flush=True)
            report = persist()
            errors = sum(v["retryable_rows"] for v in report["variants"].values())
            save_manifest(
                "complete" if not errors else "completed_with_errors",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            print(
                json.dumps(
                    {
                        name: {
                            "f1": v["candidate"][a20.F1],
                            "judge": v["candidate"][a20.JUDGE],
                            "retryable_rows": v["retryable_rows"],
                        }
                        for name, v in report["variants"].items()
                    }
                ),
                flush=True,
            )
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
