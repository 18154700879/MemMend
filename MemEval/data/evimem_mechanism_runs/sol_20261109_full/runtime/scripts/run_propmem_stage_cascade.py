#!/usr/bin/env python3
"""Remove early review stages, then reconstruct A19 and P1 on frozen A3/A16."""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import run_propmem_a20_reuse as a20
import run_propmem_mechanism_ablation as mechanism

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials
from agents_memory.propmem_premise import DEFAULT_POLICY, review_answer
from agents_memory.propmem_premise_paths import P1, POLICIES, policy_manifest, review_path
from agents_memory.propmem_profiles import validate_profile_model_environment

ROOT = a20.ROOT
INITIAL = {"a3_a19_p1": "a3_raw_sessions_adjacent", "a16_a19_p1": "a16_source_list_review"}
DEFAULT_INITIAL = ROOT / "data/a16_full_20260912/full1986_paced90"
DEFAULT_OUTPUT = ROOT / "data/mechanism_extension_20260916/stage_cascade"
DEPENDENCIES = tuple(
    dict.fromkeys(
        (
            *mechanism.DEPENDENCIES,
            "scripts/run_propmem_stage_cascade.py",
            "scripts/audit_propmem_stage_cascade.py",
        )
    )
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stage_calls(stage, diagnostic):
    return diagnostic["rounds" if stage == "a19" else "calls"]


def call_key(qid, call):
    return (
        qid,
        call["prompt_sha256"],
        call["response_text"],
        call["finish_reason"],
        call["model"],
        content_hash(call.get("usage")),
    )


def invoke(stage, initial, candidate, system, profile, client, calls=(), on_call=None):
    if stage == "a19":
        sessions = [
            system.raw_sessions[s] for s in initial["answer_diagnostics"]["raw_session_ids"]
        ]
        return review_answer(
            system,
            initial["question"],
            candidate,
            sessions,
            client,
            profile.reader_model,
            profile.answer,
            prior_rounds=calls,
            on_round=on_call,
        )
    require(stage == "p1", "Unknown cascade stage")
    return review_path(
        system,
        initial["question"],
        candidate,
        initial["predicted"],
        client,
        profile.reader_model,
        profile.answer,
        POLICIES[P1],
        prior_calls=calls,
        on_call=on_call,
    )


def status(stage, diagnostic):
    return diagnostic["review_status" if stage == "a19" else "status"]


def input_hash(stage, initial, candidate, system, profile):
    sessions = (
        [system.raw_sessions[s] for s in initial["answer_diagnostics"]["raw_session_ids"]]
        if stage == "a19"
        else sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    )
    return content_hash(
        {
            "stage": stage,
            "question": initial["question"],
            "candidate": candidate,
            "previous": initial["predicted"] if stage == "p1" else None,
            "records": system._serialize_raw_sessions(sessions),
            "model": profile.reader_model,
            "behavior": profile.answer.__dict__,
        }
    )


def exact_replay(stage, initial, candidate, system, profile, control):
    """Rebuild every request. A changed input is not grounds for output reuse."""
    old = control["answer_diagnostics"]["premise_guard" if stage == "a19" else "quality_review"]
    calls = stage_calls(stage, old)
    try:
        answer, diagnostic = invoke(
            stage, initial, candidate, system, profile, mechanism.no_api_client(), calls
        )
    except ValueError as exc:
        if str(exc).startswith(
            (
                "Saved premise review does not match",
                "Cached quality call",
                "A disabled or protected path",
            )
        ):
            return None
        raise
    if status(stage, diagnostic) == "request_error":
        return None
    if len(stage_calls(stage, diagnostic)) != len(calls):
        return None
    if answer != control["predicted"] or status(stage, diagnostic) != status(stage, old):
        return None
    # Derived validation fields are regenerated, not copied from old outcomes.
    if stage_calls(stage, diagnostic) != calls:
        return None
    return {
        "answer": answer,
        "diagnostics": diagnostic,
        "origin": "historical_exact_request_replay",
        "new_calls": [],
        "reused_calls": copy.deepcopy(calls),
        "source_control": stage,
        "input_sha256": input_hash(stage, initial, candidate, system, profile),
    }


def verify_a19_sources(args, anchors, previous, systems, profile):
    expected = Counter(
        call_key(row["question_id"], call)
        for row in anchors
        for call in row["answer_diagnostics"]["premise_guard"]["rounds"]
    )
    selected = {row["question_id"] for row in anchors}
    actual, inventory = Counter(), []
    for path in sorted((args.source_dir / "reader_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        qid = trace["metadata"]["question_id"]
        request, response = trace["request"], trace["response"]
        wanted = a20.chat_completion_kwargs(
            model=profile.reader_model,
            messages=request["messages"],
            max_output_tokens=DEFAULT_POLICY.max_output_tokens,
            json_mode=True,
            temperature=profile.answer.temperature,
        )
        require(request == wanted, "Historical A19 request parameters changed")
        choice = response["choices"][0]
        if qid in selected:
            actual[
                call_key(
                    qid,
                    {
                        "prompt_sha256": content_hash(request["messages"][0]["content"]),
                        "response_text": choice["message"]["content"] or "",
                        "finish_reason": choice["finish_reason"],
                        "model": response["model"],
                        "usage": response.get("usage"),
                    },
                )
            ] += 1
        inventory.append({"path": str(path.resolve()), "sha256": a20.a19.sha(path)})
    require(actual == expected, "Historical A19 requests/responses differ from saved rounds")
    for row, initial in zip(anchors, previous, strict=True):
        replay = exact_replay(
            "a19", initial, initial["predicted"], systems[row["sample_id"]], profile, row
        )
        require(
            replay is not None, f"Historical A19 cannot be exactly replayed: {row['question_id']}"
        )
    return {
        "trace_inventory_sha256": content_hash(inventory),
        "traces": len(inventory),
        "selected_rounds": sum(expected.values()),
    }


def prepare(args):
    anchors, previous, expected, systems, profile, provenance = a20.prepare(args)
    require(len(expected) == 1986, "Expected the complete 1,986-question LoCoMo dataset")
    a19_provenance = verify_a19_sources(args, anchors, previous, systems, profile)
    p1, _, p1_provenance, _ = mechanism.read_frozen_p1(
        args.p1_dir, anchors, previous, systems, profile, provenance
    )
    ancestor = Path(provenance["ancestor"]["source_dir"])
    inherited = a20.a19.read(ancestor / "manifest.json")["identity"]["reused_anchors"]
    initial, initial_provenance = {}, {}
    for name, path in (("a3_a19_p1", args.a3_results), ("a16_a19_p1", args.a16_results)):
        digest = a20.a19.sha(path)
        require(
            digest == inherited["result_sha256"][INITIAL[name]], "Initial answer source SHA changed"
        )
        payload = a20.a19.read(path)
        require(
            payload["gateway_configuration"] == inherited["source_identity"],
            "Initial answer model/data configuration differs from A18 ancestry",
        )
        indexed = {row["question_id"]: row for row in payload["results"]}
        require(
            len(indexed) == len(payload["results"]) == 1986 and set(indexed) == set(expected),
            "Initial answers missing or duplicated",
        )
        for anchor in anchors:
            row = indexed[anchor["question_id"]]
            require(
                all(
                    row[k] == anchor[k]
                    for k in ("question", "sample_id", "ground_truth", "category")
                ),
                "Initial question/reference identity differs",
            )
            require(
                row.get("answer_status") == row.get("judge_status") == "ok",
                "Initial answer or Judge failed",
            )
            require(
                abs(a20.evaluation.compute_f1(row["predicted"], row["ground_truth"]) - row["f1"])
                < 1e-12,
                "Initial F1 differs from frozen evaluator",
            )
            system = systems[row["sample_id"]]
            text = system._serialize_raw_sessions(
                [system.raw_sessions[s] for s in row["answer_diagnostics"]["raw_session_ids"]]
            )
            require(
                hashlib.sha256(text.encode()).hexdigest()
                == row["answer_diagnostics"]["reader_evidence_sha256"],
                "Initial evidence serialization differs",
            )
        initial[name] = indexed
        initial_provenance[name] = {
            "path": str(path.resolve()),
            "sha256": digest,
            "variant": INITIAL[name],
        }
    by_a19 = {r["question_id"]: r for r in anchors}
    counts = {}
    for name in args.variants:
        count = Counter()
        for anchor in anchors:
            qid = anchor["question_id"]
            base = initial[name][qid]
            system = systems[base["sample_id"]]
            first = exact_replay("a19", base, base["predicted"], system, profile, anchor)
            count["a19_replay_questions" if first else "a19_new_questions"] += 1
            if first:
                second = exact_replay("p1", base, first["answer"], system, profile, p1[qid])
                count["p1_replay_questions_known" if second else "p1_new_questions_known"] += 1
            else:
                count["p1_pending_new_a19_answer"] += 1
        counts[name] = dict(count)
    return {
        "anchors": anchors,
        "previous": previous,
        "expected": expected,
        "systems": systems,
        "profile": profile,
        "source": provenance,
        "a19": by_a19,
        "p1": p1,
        "initial": initial,
        "controls": {"a19": a19_provenance, "p1": p1_provenance, "initial": initial_provenance},
        "dry_run_counts": counts,
    }


class ExactGradeCache(a20.GradeCache):
    def __init__(self, output, identity_sha, grade, controls):
        super().__init__(output, identity_sha, grade)
        self.exact = {}
        for name, rows in controls:
            for row in rows:
                require(row.get("judge_status") == "ok", "Cannot cache unsuccessful frozen grade")
                key = content_hash(
                    [row["question_id"], row["question"], row["ground_truth"], row["predicted"]]
                )
                self.exact.setdefault(
                    key, ({k: row[k] for k in a20.SCORE_FIELDS if k != "f1"}, f"frozen:{name}")
                )

    def get(self, question_id, question, expected, answer):
        saved = self.exact.get(content_hash([question_id, question, expected, answer]))
        if saved is not None:
            return dict(saved[0]), saved[1]
        return super().get(question_id, question, expected, answer)


def grade_controls(context):
    return [
        ("p1", context["p1"].values()),
        ("a19", context["anchors"]),
        ("a18", context["previous"]),
        *[(name, rows.values()) for name, rows in context["initial"].items()],
    ]


def run_stage(stage, initial, candidate, system, profile, control, client, output, identity_sha):
    qid = initial["question_id"]
    stem = hashlib.sha256(qid.encode()).hexdigest()
    path = output / "stage_checkpoints" / stage / f"{stem}.json"
    digest = input_hash(stage, initial, candidate, system, profile)
    saved = a20.a19.checked_checkpoint(path, identity_sha, qid)
    if saved is not None:
        require(saved["input_sha256"] == digest, "Downstream stage input changed on resume")
        return saved
    result = exact_replay(stage, initial, candidate, system, profile, control)
    if result is None:
        calls_path = output / "stage_calls" / stage / f"{stem}.json"
        calls = a20.a19.checked_checkpoint(calls_path, identity_sha, qid) or []

        def save(record):
            calls.append(record)
            a20.a19.checkpoint(calls_path, identity_sha, qid, calls)

        captured = a20.a19.paired.capture_reader_client(
            client,
            output / "reader_traces" / stage,
            {
                "variant": output.name,
                "sample_id": initial["sample_id"],
                "question_id": qid,
                "phase": f"cascade_{stage}",
            },
        )
        answer, diagnostic = invoke(
            stage, initial, candidate, system, profile, captured, calls, save
        )
        result = {
            "answer": answer,
            "diagnostics": diagnostic,
            "origin": "new_generation",
            "new_calls": copy.deepcopy(calls),
            "reused_calls": [],
            "source_control": None,
            "input_sha256": digest,
        }
    if status(stage, result["diagnostics"]) != "request_error":
        a20.a19.checkpoint(path, identity_sha, qid, result)
    return result


def needs_retry(row):
    return (
        row.get("answer_status") != "ok"
        or row.get("judge_status") != "ok"
        or any(
            status(stage, result["diagnostics"]) == "request_error"
            for stage, result in row["answer_diagnostics"]["stage_cascade"].items()
            if stage in ("a19", "p1")
        )
    )


def run_question(name, initial, system, profile, controls, client, output, identity_sha, grades):
    qid = initial["question_id"]
    path = output / "result_checkpoints" / f"{hashlib.sha256(qid.encode()).hexdigest()}.json"
    saved = a20.a19.checked_checkpoint(path, identity_sha, qid)
    if saved is not None and not needs_retry(saved):
        return saved
    first = run_stage(
        "a19",
        initial,
        initial["predicted"],
        system,
        profile,
        controls["a19"],
        client,
        output,
        identity_sha,
    )
    failed = status("a19", first["diagnostics"]) == "request_error"
    second = (
        {
            "answer": first["answer"],
            "diagnostics": {
                "status": "request_error",
                "decision": "KEEP",
                "calls": [],
                "blocked_by": "a19_request_error",
            },
            "origin": "blocked",
            "new_calls": [],
            "reused_calls": [],
            "source_control": None,
            "input_sha256": input_hash("p1", initial, first["answer"], system, profile),
        }
        if failed
        else run_stage(
            "p1",
            initial,
            first["answer"],
            system,
            profile,
            controls["p1"],
            client,
            output,
            identity_sha,
        )
    )
    failed = failed or status("p1", second["diagnostics"]) == "request_error"
    row = copy.deepcopy(initial)
    row["predicted"] = second["answer"]
    row["f1"] = a20.evaluation.compute_f1(row["predicted"], row["ground_truth"])
    row["answer_status"] = "error" if failed else "ok"
    row["answer_diagnostics"].update(
        premise_guard=first["diagnostics"],
        quality_review=second["diagnostics"],
        stage_cascade={
            "variant": name,
            "initial_answer_sha256": content_hash(initial["predicted"]),
            "previous_answer_sha256": content_hash(initial["predicted"]),
            "a19": first,
            "p1": second,
        },
    )
    if failed:
        score = {
            **dict.fromkeys(a20.a19.paired.JUDGE_KEYS),
            "judge_status": "error",
            "judge_explanation": "Cascade incomplete; no final answer graded",
        }
        origin = "cascade_incomplete"
    else:
        score, origin = grades.get(qid, row["question"], row["ground_truth"], row["predicted"])
    row.update(score)
    row["judge_reuse_source"] = origin
    row["judge_reused"] = origin.startswith("frozen:") or origin == "a20_shared"
    row["experiment_origin"] = "frozen_initial_answer_recomputed_cascade"
    a20.a19.checkpoint(path, identity_sha, qid, row)
    return row


def summarize(anchors, rows, expected):
    report = a20.summarize(anchors, rows, expected)
    report["retryable_rows"] = sum(needs_retry(r) for r in rows)
    report["stage_accounting"] = {}
    for stage in ("a19", "p1"):
        results = [r["answer_diagnostics"]["stage_cascade"][stage] for r in rows]
        report["stage_accounting"][stage] = {
            "origins": dict(Counter(r["origin"] for r in results)),
            **{kind: sum(len(r[kind]) for r in results) for kind in ("new_calls", "reused_calls")},
            "new_usage": {
                key: sum(
                    (c.get("usage") or {}).get(key, 0) or 0 for r in results for c in r["new_calls"]
                )
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            },
        }
    # The inherited diagnostic total includes replayed P1 calls; physical calls
    # are explicitly counted by stage above and must not include those replays.
    return json.loads(json.dumps(report))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=a20.DEFAULT_SOURCE)
    parser.add_argument("--p1-dir", type=Path, default=mechanism.DEFAULT_P1)
    parser.add_argument(
        "--a3-results", type=Path, default=DEFAULT_INITIAL / "a3_raw_sessions_adjacent_results.json"
    )
    parser.add_argument(
        "--a16-results", type=Path, default=DEFAULT_INITIAL / "a16_source_list_review_results.json"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260916)
    parser.add_argument("--variants", nargs="+", choices=INITIAL, default=list(INITIAL))
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--request-rpm", type=float, default=30)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    require(
        min(args.concurrency, args.request_rpm, args.checkpoint_every) > 0,
        "Positive execution limits required",
    )
    require(len(args.variants) == len(set(args.variants)), "Duplicate variants")
    return args


def main(argv=None):
    args = parse_args(argv)
    context = prepare(args)
    print(
        json.dumps(
            {
                "status": "sources_and_replays_verified",
                "questions": len(context["anchors"]),
                "variants": context["dry_run_counts"],
                "dry_run": args.dry_run,
            }
        ),
        flush=True,
    )
    if args.dry_run:
        return context["dry_run_counts"]
    output = args.output_dir.resolve()
    for source in (
        args.source_dir.resolve(),
        args.p1_dir.resolve(),
        args.a3_results.resolve().parent,
        args.a16_results.resolve().parent,
        Path(context["source"]["ancestor"]["source_dir"]),
    ):
        require(
            output != source and output not in source.parents and source not in output.parents,
            "Output must be separate from all historical results",
        )
    profile = context["profile"]
    validate_profile_model_environment(profile)
    for role in ("READER", "EVALUATOR"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    roles = a20.a19.configure_review_roles(profile)
    identity = json.loads(
        json.dumps(
            {
                "experiment": "propmem_stage_cascade",
                "source": context["source"],
                "controls": context["controls"],
                "profile": profile.public_dict(),
                "roles": {k: r.public_dict() for k, r in roles.items()},
                "variants": {
                    name: {
                        "initial": INITIAL[name],
                        "pipeline": ["a19", "p1"],
                        "previous": INITIAL[name],
                    }
                    for name in args.variants
                },
                "selection": [r["question_id"] for r in context["anchors"]],
                "data_file": str(args.data_file.resolve()),
                "p1_dir": str(args.p1_dir.resolve()),
                "p1_policy": policy_manifest(POLICIES[P1]),
                "a19_policy": DEFAULT_POLICY.__dict__,
                "code_sha256": {p: a20.a19.sha(ROOT / p) for p in DEPENDENCIES},
                "judge": {
                    "prompt_sha256": content_hash(a20.evaluation.JUDGE_PROMPT),
                    "max_output_tokens": 512,
                    "exact_grade_precedence": [n for n, _ in grade_controls(context)],
                },
                "reuse": (
                    "complete stage replay only after request/configuration/evidence reconstruction"
                ),
            }
        )
    )
    identity_sha = content_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    rows = {name: {} for name in args.variants}
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            old = a20.a19.read(manifest_path)
            require(
                args.resume and old["identity"] == identity,
                "Resume requires identical experiment configuration",
            )
            started = old["started_at"]
        else:
            require(
                not args.resume and all(p.name == ".run.lock" for p in output.iterdir()),
                "New experiment requires empty output directory",
            )
            started = datetime.now(timezone.utc).isoformat()
        for relative, digest in identity["code_sha256"].items():
            path = output / "runtime_code" / relative
            require(not path.exists() or a20.a19.sha(path) == digest, "Runtime snapshot changed")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT / relative).read_bytes())

        def manifest(run_status, **extra):
            atomic_write_json(
                manifest_path,
                {"status": run_status, "identity": identity, "started_at": started, **extra},
            )

        def persist():
            reports = {}
            for name in args.variants:
                ordered = [
                    rows[name][r["question_id"]]
                    for r in context["anchors"]
                    if r["question_id"] in rows[name]
                ]
                reports[name] = summarize(context["anchors"], ordered, context["expected"])
                atomic_write_json(
                    output / name / f"{name}_results.json",
                    {
                        "system": "PropMem",
                        "variant": name,
                        "gateway_configuration": identity,
                        "experiment_metadata": {
                            "type": "frozen_initial_answer_recomputed_cascade",
                            "arm": identity["variants"][name],
                        },
                        "summary": reports[name]["candidate"],
                        "results": ordered,
                    },
                )
                atomic_write_json(output / name / "comparison_summary.json", reports[name])
                atomic_write_json(
                    output / name / "changed_cases.json", a20.changes(context["anchors"], ordered)
                )
            atomic_write_json(output / "ablation_summary.json", {"variants": reports})
            return reports

        pending = []
        for name in args.variants:
            for anchor in context["anchors"]:
                qid = anchor["question_id"]
                saved = a20.a19.checked_checkpoint(
                    output
                    / name
                    / "result_checkpoints"
                    / f"{hashlib.sha256(qid.encode()).hexdigest()}.json",
                    identity_sha,
                    qid,
                )
                if saved is not None and not needs_retry(saved):
                    rows[name][qid] = saved
                else:
                    pending.append((name, qid))
        manifest("running")
        client = judge_client = None
        try:
            client = create_openai_client(roles["reader"])
            judge_client = create_openai_client(roles["evaluator"])

            def grade(qid, question, expected, answer):
                captured = a20.a19.paired.capture_reader_client(
                    judge_client,
                    output / "judge_traces",
                    {
                        "phase": "cascade_judge",
                        "question_id": qid,
                        "answer_sha256": content_hash(answer),
                    },
                )
                return a20.fixed_judge(question, expected, answer, captured, profile.judge_model)

            grades = ExactGradeCache(output, identity_sha, grade, grade_controls(context))
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {}
                for name, qid in pending:
                    initial = context["initial"][name][qid]
                    future = executor.submit(
                        run_question,
                        name,
                        initial,
                        context["systems"][initial["sample_id"]],
                        profile,
                        {"a19": context["a19"][qid], "p1": context["p1"][qid]},
                        client,
                        output / name,
                        identity_sha,
                        grades,
                    )
                    futures[future] = name
                for completed, future in enumerate(as_completed(futures), 1):
                    row = future.result()
                    name = futures[future]
                    rows[name][row["question_id"]] = row
                    if completed % args.checkpoint_every == 0:
                        persist()
                    print(
                        f"{completed}/{len(pending)} {name} {row['question_id'].split(':')[:2]} "
                        f"answer={row['answer_status']} judge={row['judge_status']}",
                        flush=True,
                    )
            reports = persist()
            errors = sum(r["retryable_rows"] for r in reports.values())
            manifest(
                "completed_with_errors" if errors else "complete",
                retryable_rows=errors,
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
        except BaseException as exc:
            persist()
            manifest("interrupted", error=redact_credentials(str(exc)))
            raise
        finally:
            for active in (client, judge_client):
                if active is not None:
                    active.close()


if __name__ == "__main__":
    main()
