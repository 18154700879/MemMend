#!/usr/bin/env python3
"""A20 quality ablation on frozen A19 answers; F1 primary, Judge secondary."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import run_propmem_a19_reuse as a19
from dotenv import load_dotenv

from agents_memory import evaluation
from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import (
    chat_completion_kwargs,
    create_openai_client,
    redact_credentials,
)
from agents_memory.propmem_profiles import validate_profile_model_environment
from agents_memory.propmem_quality import (
    COMBINED,
    COMPLETENESS,
    POLICIES,
    PREMISE,
    allowed_operations,
    compose_reviews,
    policy_manifest,
    review_quality,
)

ROOT = a19.ROOT
DEFAULT_SOURCE = ROOT / "data/a19_premise_guard_20260914/full1986"
DEPENDENCIES = (
    *a19.DEPENDENCIES,
    "scripts/run_propmem_a20_reuse.py",
    "src/agents_memory/propmem_quality.py",
)
F1 = "failure_zero_conversation_macro_f1"
JUDGE = "failure_zero_judge_mean"
SCORE_FIELDS = ("f1", *a19.paired.JUDGE_KEYS, "judge_explanation", "judge_status")
JUDGE_TOKENS = 512
PUBLIC_REFERENCE = 0.823


def prepare(args):
    """Verify both frozen ancestors and rebuild original records without API calls."""
    source = args.source_dir.resolve()
    manifest = a19.read(source / "manifest.json")
    identity = manifest["identity"]
    if manifest["status"] != "complete" or identity["variant"] != a19.A19_NAME:
        raise ValueError("A20 requires the complete, judged A19 run")
    payload = a19.read(source / f"{a19.A19_NAME}_results.json")
    if payload["gateway_configuration"] != identity:
        raise ValueError("A19 results do not match their frozen manifest")
    for relative, expected_sha in identity["code_sha256"].items():
        if a19.sha(source / "runtime_code" / relative) != expected_sha:
            raise ValueError(f"Frozen A19 code was modified: {relative}")
        if relative in a19.DEPENDENCIES and a19.sha(ROOT / relative) != expected_sha:
            raise ValueError(f"An inherited A19 dependency has changed: {relative}")
    ancestor = Path(identity["source"]["source_dir"])
    previous_args = copy.copy(args)
    previous_args.source_dir = ancestor
    previous, expected, systems, profile, ancestor_provenance = a19.prepare(previous_args)
    if ancestor_provenance != identity["source"]:
        raise ValueError("A18 ancestor differs from the one used by A19")
    if json.loads(json.dumps(profile.public_dict())) != identity["profile"]:
        raise ValueError("Model or sampling profile differs from A19")
    rows = payload["results"]
    indexed = {row["question_id"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(expected):
        raise ValueError("A19 question inventory is missing or duplicated")
    for row in rows:
        question = expected[row["question_id"]]
        for key in ("question", "sample_id", "category"):
            if row[key] != question[key]:
                raise ValueError(f"A19 question mismatch: {key}")
        if row["ground_truth"] != question.get("answer", ""):
            raise ValueError("A19 reference differs from the dataset")
        if row.get("answer_status") != "ok" or a19.needs_retry(row):
            raise ValueError("A19 contains an unsuccessful answer, review or grade")
        if not isinstance(row.get("predicted"), str) or not row["predicted"].strip():
            raise ValueError("A19 contains an empty answer")
        if any(type(row.get(k)) is not int or row[k] not in (0, 1) for k in a19.paired.JUDGE_KEYS):
            raise ValueError("A19 contains an invalid Judge dimension")
        if abs(evaluation.compute_f1(row["predicted"], row["ground_truth"]) - row["f1"]) > 1e-12:
            raise ValueError("A19 F1 does not match the unchanged scorer")
    anchors = [indexed[row["question_id"]] for row in previous]
    for anchor, parent in zip(anchors, previous, strict=True):
        if anchor["answer_diagnostics"]["premise_anchor_sha256"] != content_hash(
            parent["predicted"]
        ):
            raise ValueError("A19 answer does not match its A18 ancestor")
    provenance = {
        "source_dir": str(source),
        "manifest_sha256": a19.sha(source / "manifest.json"),
        "results_sha256": a19.sha(source / f"{a19.A19_NAME}_results.json"),
        "ancestor": ancestor_provenance,
    }
    return anchors, previous, expected, systems, profile, provenance


def fixed_judge(question, expected, answer, client, model):
    """Same A19 rubric/refusal rule and actual 512-token request, independent of env."""
    if not str(expected).strip() and evaluation._is_refusal(str(answer)):
        return {
            **dict.fromkeys(a19.paired.JUDGE_KEYS, 1),
            "judge_explanation": "Correctly refused to answer unanswerable question",
            "judge_status": "ok",
        }
    try:
        response = client.chat.completions.create(
            **chat_completion_kwargs(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": evaluation.JUDGE_PROMPT.format(
                            query=question,
                            expected=expected,
                            retrieved=answer,
                        ),
                    }
                ],
                max_output_tokens=JUDGE_TOKENS,
                json_mode=True,
                temperature=0.1,
            )
        )
        if not response.choices or response.choices[0].finish_reason != "stop":
            raise ValueError("Judge response was missing or truncated")
        result = json.loads(response.choices[0].message.content)
        if (
            not isinstance(result, dict)
            or any(
                type(result.get(k)) is not int or result[k] not in (0, 1)
                for k in ("relevant", "complete", "accurate")
            )
            or not isinstance(result.get("explanation"), str)
        ):
            raise ValueError("Judge response must contain three binary dimensions and explanation")
        return {
            **{f"judge_{k}": result[k] for k in ("relevant", "complete", "accurate")},
            "judge_explanation": result["explanation"],
            "judge_status": "ok",
        }
    except Exception as exc:
        return {
            **dict.fromkeys(a19.paired.JUDGE_KEYS),
            "judge_explanation": redact_credentials(str(exc)),
            "judge_status": "error",
        }


class GradeCache:
    """One successful grade per exact question/reference/answer across ablations."""

    def __init__(self, output, identity_sha, grade):
        self.output = output
        self.identity_sha = identity_sha
        self.grade = grade
        self._guard = threading.Lock()
        self._locks = {}

    def get(self, question_id, question, expected, answer):
        key = content_hash([question_id, question, expected, answer])
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            path = self.output / "judge_cache" / f"{key}.json"
            saved = a19.checked_checkpoint(path, self.identity_sha, key)
            if saved is not None:
                return saved, "a20_shared"
            result = self.grade(question_id, question, expected, answer)
            if result.get("judge_status") == "ok":
                a19.checkpoint(path, self.identity_sha, key, result)
            origin = (
                "automatic_refusal"
                if not str(expected).strip() and evaluation._is_refusal(str(answer))
                else "new_judge"
            )
            return result, origin


def score_result(anchor, previous, answer, diagnostics, grades):
    row = copy.deepcopy(anchor)
    row["predicted"] = answer
    row["shared_anchor_result"] = answer == anchor["predicted"]
    row["shared_baseline_result"] = (
        bool(row.get("shared_baseline_result")) and row["shared_anchor_result"]
    )
    row["answer_diagnostics"]["quality_review"] = diagnostics
    row["answer_diagnostics"]["quality_anchor_sha256"] = content_hash(anchor["predicted"])
    if answer == anchor["predicted"]:
        origin = "a19"
    elif answer == previous["predicted"]:
        row.update({k: previous[k] for k in SCORE_FIELDS})
        origin = "a18"
    else:
        row["f1"] = evaluation.compute_f1(answer, row["ground_truth"])
        score, origin = grades.get(
            row["question_id"],
            row["question"],
            row["ground_truth"],
            answer,
        )
        row.update(score)
    row["judge_reuse_source"] = origin
    row["judge_reused"] = origin in ("a19", "a18", "a20_shared")
    return row


def needs_retry(row):
    return (
        row.get("judge_status") != "ok"
        or row["answer_diagnostics"]["quality_review"]["status"] == "request_error"
    )


def run_question(
    anchor,
    previous,
    system,
    client,
    profile,
    policy,
    output,
    identity_sha,
    grades,
    review_locks=None,
):
    lock = (
        review_locks[(policy.name, anchor["question_id"])]
        if review_locks is not None
        else nullcontext()
    )
    with lock:
        return _run_question(
            anchor,
            previous,
            system,
            client,
            profile,
            policy,
            output,
            identity_sha,
            grades,
            review_locks,
        )


def _run_question(
    anchor,
    previous,
    system,
    client,
    profile,
    policy,
    output,
    identity_sha,
    grades,
    review_locks,
):
    qid = anchor["question_id"]
    stem = hashlib.sha256(qid.encode()).hexdigest()
    calls_path = output / "review_calls" / f"{stem}.json"
    answer_path = output / "answer_checkpoints" / f"{stem}.json"
    result_path = output / "result_checkpoints" / f"{stem}.json"
    saved = a19.checked_checkpoint(result_path, identity_sha, qid)
    if saved is not None and not needs_retry(saved):
        return saved
    result = a19.checked_checkpoint(answer_path, identity_sha, qid)
    if result is None and policy.name == COMBINED:
        start = time.monotonic()

        def component(name):
            row = run_question(
                anchor,
                previous,
                system,
                client,
                profile,
                POLICIES[name],
                output.parent / name,
                identity_sha,
                grades,
                review_locks,
            )
            return row["predicted"], row["answer_diagnostics"]["quality_review"]

        premise = component(PREMISE)
        completion = None
        if premise[1]["status"] != "request_error" and not (
            premise[1]["status"] == "accepted" and premise[0] != anchor["predicted"]
        ):
            completion = component(COMPLETENESS)
        answer, diagnostics = compose_reviews(anchor["predicted"], premise, completion)
        diagnostics["elapsed_seconds_this_attempt"] = time.monotonic() - start
        result = {"answer": answer, "diagnostics": diagnostics}
        if diagnostics["status"] != "request_error":
            a19.checkpoint(answer_path, identity_sha, qid, result)
    if result is None:
        calls = a19.checked_checkpoint(calls_path, identity_sha, qid) or []

        def save_call(record):
            calls.append(record)
            a19.checkpoint(calls_path, identity_sha, qid, calls)

        captured = a19.paired.capture_reader_client(
            client,
            output / "reader_traces",
            {
                "variant": policy.name,
                "sample_id": anchor["sample_id"],
                "question_id": qid,
                "phase": "quality_review",
            },
        )
        start = time.monotonic()
        answer, diagnostics = review_quality(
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
            a19.checkpoint(answer_path, identity_sha, qid, result)
    row = score_result(anchor, previous, result["answer"], result["diagnostics"], grades)
    a19.checkpoint(result_path, identity_sha, qid, row)
    return row


def changes(anchors, rows):
    baseline = {r["question_id"]: r for r in anchors}
    result = []
    for row in rows:
        old = baseline[row["question_id"]]
        if row["predicted"] == old["predicted"]:
            continue
        diag = row["answer_diagnostics"]["quality_review"]
        result.append(
            {
                "question_id": row["question_id"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "before": old["predicted"],
                "after": row["predicted"],
                "f1_before": old["f1"],
                "f1_after": row["f1"],
                "f1_delta": row["f1"] - old["f1"],
                "judge_before": {k: old[k] for k in a19.paired.JUDGE_KEYS},
                "judge_after": {k: row[k] for k in a19.paired.JUDGE_KEYS},
                "judge_delta": (
                    sum(row[k] - old[k] for k in a19.paired.JUDGE_KEYS)
                    if row.get("judge_status") == "ok"
                    else None
                ),
                "judge_explanation": row.get("judge_explanation"),
                "decision": diag["decision"],
                "issue": (diag.get("proposal") or {}).get("issue"),
                "reason": (diag.get("proposal") or {}).get("reason"),
                "verification": diag.get("verification"),
                "judge_reuse_source": row["judge_reuse_source"],
            }
        )
    return result


def summarize(anchors, rows, expected):
    selected = [expected[row["question_id"]] for row in anchors]
    baseline = a19.paired.summarize(anchors, selected)
    candidate = a19.paired.summarize(rows, selected)
    diffs = changes(anchors, rows)
    judge_diffs = [row["judge_delta"] for row in diffs if row["judge_delta"] is not None]
    diagnostics = [row["answer_diagnostics"]["quality_review"] for row in rows]
    return {
        "n_selected": len(anchors),
        "n_recorded": len(rows),
        "baseline": baseline,
        "candidate": candidate,
        "f1_macro_delta": candidate[F1] - baseline[F1],
        "judge_delta": candidate[JUDGE] - baseline[JUDGE],
        "changed_answers": len(diffs),
        "review_status": dict(Counter(diag["status"] for diag in diagnostics)),
        "decisions": dict(Counter(diag["decision"] for diag in diagnostics)),
        "accepted_issues": dict(Counter(row["issue"] for row in diffs)),
        "judge_reuse": dict(Counter(row["judge_reuse_source"] for row in rows)),
        "judge_improved": sum(delta > 0 for delta in judge_diffs),
        "judge_regressed": sum(delta < 0 for delta in judge_diffs),
        "net_judge_dimension_passes": sum(judge_diffs),
        "f1_improved": sum(row["f1_delta"] > 1e-12 for row in diffs),
        "f1_regressed": sum(row["f1_delta"] < -1e-12 for row in diffs),
        "review_calls": sum(len(diag["calls"]) for diag in diagnostics),
        "review_usage_diagnostic_only": {
            key: sum(
                (call.get("usage") or {}).get(key, 0) or 0
                for diag in diagnostics
                for call in diag["calls"]
            )
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "retryable_rows": sum(needs_retry(row) for row in rows),
    }


def select_variant(baseline, reports, *, target=0.82, full_benchmark=False):
    """F1/Judge only: incomplete or regressing variants cannot be selected."""
    eligible, target_variants = [], []
    for name, report in reports.items():
        candidate = report["candidate"]
        complete = (
            report["n_recorded"] == report["n_selected"]
            and not report["retryable_rows"]
            and candidate["n_judged"] == report["n_selected"]
        )
        if (
            complete
            and candidate[F1] >= baseline[F1] - 1e-12
            and candidate[JUDGE] >= baseline[JUDGE]
        ):
            eligible.append(name)
            if candidate[JUDGE] >= target:
                target_variants.append(name)

    def rank(name):
        candidate = reports[name]["candidate"]
        return (-candidate[F1], -candidate[JUDGE], name)

    eligible.sort(key=rank)
    target_variants.sort(key=rank)
    improving = [
        name
        for name in eligible
        if reports[name]["candidate"][F1] > baseline[F1] + 1e-12
        or reports[name]["candidate"][JUDGE] > baseline[JUDGE]
    ]
    preferred = (target_variants or improving or [a19.A19_NAME])[0]
    return {
        "primary_metric": "conversation macro F1",
        "secondary_metric": "mean of Relevant, Complete and Accurate",
        "gates": ["complete run", "F1 >= A19", "Judge >= A19"],
        "rank": "target-reaching candidates first, then F1, then Judge",
        "tokens_in_selection": False,
        "f1_plus_judge_is_not_an_official_total": True,
        "judge_target": target,
        "public_judge_reference": PUBLIC_REFERENCE,
        "eligible_variants": eligible,
        "improving_variants": improving,
        "target_variants": target_variants,
        "preferred_on_this_selection": preferred,
        "full_benchmark_target_met": full_benchmark and bool(target_variants),
        "scope": "full benchmark" if full_benchmark else "development sample; no full-score claim",
        "note": (
            "82 is below the public 82.3 reference; a different Judge is not a matched SOTA test."
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260914)
    parser.add_argument("--variants", nargs="+", choices=list(POLICIES), default=[COMBINED])
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--judge-target", type=float, default=82.0)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1 or args.request_rpm <= 0 or args.checkpoint_every < 1:
        raise ValueError("Concurrency, request rate and checkpoint interval must be positive")
    if not 0 < args.judge_target <= 100:
        raise ValueError("Judge target is a percentage in (0, 100]")
    if len(args.variants) != len(set(args.variants)):
        raise ValueError("Ablation variants must be unique")
    return args


def main():
    args = parse_args()
    output = args.output_dir.resolve()
    anchors, previous, expected, systems, profile, provenance = prepare(args)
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
                or "protected"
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
    roles = a19.configure_review_roles(profile)
    identity = json.loads(
        json.dumps(
            {
                "experiment": "a20_quality_ablation",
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
                    "prompt_sha256": content_hash(evaluation.JUDGE_PROMPT),
                    "max_output_tokens": JUDGE_TOKENS,
                    "json_mode": True,
                    "refusal_rule": "unchanged evaluation._is_refusal with empty reference",
                    "reuse": "exact A19, then exact A18, then shared successful answer grade",
                },
                "selection_policy": {
                    "F1_primary": True,
                    "tokens_in_selection": False,
                    "judge_target": args.judge_target / 100,
                    "public_reference": PUBLIC_REFERENCE,
                },
                "code_sha256": {relative: a19.sha(ROOT / relative) for relative in DEPENDENCIES},
            }
        )
    )
    identity_sha = content_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            saved_manifest = a19.read(manifest_path)
            if not args.resume or saved_manifest["identity"] != identity:
                raise ValueError("Existing output requires --resume with identical frozen identity")
            started_at = saved_manifest["started_at"]
        elif args.resume:
            raise ValueError("Cannot resume without a manifest")
        else:
            started_at = datetime.now(timezone.utc).isoformat()

        def save_manifest(status, **extra):
            atomic_write_json(
                manifest_path,
                {
                    "status": status,
                    "identity": identity,
                    "started_at": started_at,
                    **extra,
                },
            )

        save_manifest("running")
        for relative in DEPENDENCIES:
            destination = output / "runtime_code" / relative
            if destination.exists() and a19.sha(destination) != identity["code_sha256"][relative]:
                raise ValueError(f"Frozen A20 code was modified: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / relative).read_bytes())
        rows = {name: {} for name in args.variants}
        pending = []
        for anchor in anchors:
            qid = anchor["question_id"]
            stem = hashlib.sha256(qid.encode()).hexdigest()
            for name in args.variants:
                saved = a19.checked_checkpoint(
                    output / name / "result_checkpoints" / f"{stem}.json",
                    identity_sha,
                    qid,
                )
                if saved is not None and not needs_retry(saved):
                    rows[name][qid] = saved
                else:
                    pending.append((name, anchor))
        client = create_openai_client(roles["reader"])
        judge_client = create_openai_client(roles["evaluator"])

        def grade(qid, question, expected_answer, answer):
            captured = a19.paired.capture_reader_client(
                judge_client,
                output / "judge_traces",
                {
                    "phase": "a20_judge",
                    "question_id": qid,
                    "answer_sha256": content_hash(answer),
                },
            )
            return fixed_judge(question, expected_answer, answer, captured, profile.judge_model)

        grades = GradeCache(output, identity_sha, grade)
        review_locks = {
            (name, anchor["question_id"]): threading.Lock()
            for name in POLICIES
            for anchor in anchors
        }

        def persist():
            reports = {}
            for name in args.variants:
                ordered = [
                    rows[name][r["question_id"]] for r in anchors if r["question_id"] in rows[name]
                ]
                report = summarize(anchors, ordered, expected)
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
                atomic_write_json(output / name / "changed_cases.json", changes(anchors, ordered))
            baseline = next(iter(reports.values()))["baseline"]
            report = {
                "baseline": baseline,
                "variants": reports,
                "selection": select_variant(
                    baseline,
                    reports,
                    target=args.judge_target / 100,
                    full_benchmark=full_benchmark,
                ),
            }
            atomic_write_json(output / "ablation_summary.json", report)
            return report

        try:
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
                        review_locks,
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
            print(
                json.dumps(
                    {
                        "baseline": {key: report["baseline"][key] for key in (F1, JUDGE)},
                        "variants": {
                            name: {
                                "F1": value["candidate"][F1],
                                "Judge": value["candidate"][JUDGE],
                                "changed": value["changed_answers"],
                                "retryable": value["retryable_rows"],
                            }
                            for name, value in report["variants"].items()
                        },
                        "selection": report["selection"],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )
        except BaseException as exc:
            persist()
            save_manifest("interrupted", error=redact_credentials(str(exc)))
            raise
        finally:
            client.close()
            judge_client.close()


if __name__ == "__main__":
    main()
