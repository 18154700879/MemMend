#!/usr/bin/env python3
"""Plan, run, and independently score the frozen EviMem validation protocol.

Planning never constructs an API client. Generation never opens targets.jsonl.
The scoring subcommand is the only path that reads reference answers.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents_memory.evimem_source_edit_factorial import (  # noqa: E402
    DEFAULT_ARMS as FACTORIAL_ARMS,
)
from agents_memory.evimem_source_edit_factorial import (  # noqa: E402
    policy_manifest as factorial_policy_manifest,
)
from agents_memory.evimem_source_edit_factorial import (  # noqa: E402
    run_factorial_arms,
)

from agents_memory.checkpoint import atomic_write_json, content_hash  # noqa: E402
from agents_memory.evimem_coverage_revision import (  # noqa: E402
    DEFAULT_ARMS as COVERAGE_ARMS,
)
from agents_memory.evimem_coverage_revision import (  # noqa: E402
    policy_manifest as coverage_policy_manifest,
)
from agents_memory.evimem_coverage_revision import (  # noqa: E402
    run_coverage_arms,
)
from agents_memory.evimem_direct_ablation import (  # noqa: E402
    DEFAULT_ARMS as DIRECT_ARMS,
)
from agents_memory.evimem_direct_ablation import (  # noqa: E402
    policy_manifest as direct_policy_manifest,
)
from agents_memory.evimem_direct_ablation import (  # noqa: E402
    run_direct_ablation_arms,
)
from agents_memory.evimem_selected_revision import (  # noqa: E402
    DEFAULT_ARMS as SELECTED_ARMS,
)
from agents_memory.evimem_selected_revision import (  # noqa: E402
    policy_manifest as selected_policy_manifest,
)
from agents_memory.evimem_selected_revision import (  # noqa: E402
    run_selected_arms,
)
from agents_memory.evimem_validation_chain import ARMS, policy_manifest, run_arms  # noqa: E402
from agents_memory.evimem_validation_data import file_sha  # noqa: E402
from agents_memory.evimem_validation_upstream import build_system, generate_upstream  # noqa: E402
from agents_memory.propmem_profiles import CompletionBehavior  # noqa: E402

DEFAULT_PROTOCOL = ROOT / "experiments/evimem_validation_gpt5_v1.json"
INPUT_FIELDS = {"case_id", "group_id", "question", "question_date", "conversation", "upstream"}
COMPLETE = {"ok", "complete", "budget_exhausted"}
SELECTED_STUDY = "selected_revision_confirmation_v1"
COVERAGE_STUDY = "coverage_revision_ablation_v1"
DIRECT_STUDY = "direct_revision_ablation_v1"
FACTORIAL_STUDY = "source_edit_factorial_v1"
SUPPORTED_ARMS = tuple(dict.fromkeys(
    (*ARMS, *SELECTED_ARMS, *COVERAGE_ARMS, *DIRECT_ARMS, *FACTORIAL_ARMS)
))


def registered_arms(protocol):
    study = protocol.get("study")
    if study is None:
        return ARMS
    if study == FACTORIAL_STUDY:
        if (protocol.get("budgets") != [3]
                or set(protocol.get("arms", [])) != set(FACTORIAL_ARMS)):
            raise ValueError("Source/edit factorial study requires all six arms and budget three")
        return FACTORIAL_ARMS
    if study == DIRECT_STUDY:
        if protocol.get("budgets") != [3] or set(protocol.get("arms", [])) != set(DIRECT_ARMS):
            raise ValueError("Direct study requires all nine arms and budget three")
        return DIRECT_ARMS
    if study == COVERAGE_STUDY:
        if protocol.get("budgets") != [3] or set(protocol.get("arms", [])) != set(COVERAGE_ARMS):
            raise ValueError("Coverage study requires all eight arms and budget three")
        return COVERAGE_ARMS
    if study != SELECTED_STUDY:
        raise ValueError("Unregistered experiment study")
    if protocol.get("budgets") != [3] or set(protocol.get("arms", [])) != set(SELECTED_ARMS):
        raise ValueError("Selected-revision study requires all six arms and budget three")
    return SELECTED_ARMS


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def benchmark_of(manifest):
    mode = manifest["mode"]
    if mode in {"raw-locomo", "frozen-locomo"}:
        return "locomo"
    if mode in {"longmemeval", "external-conversations"}:
        return mode
    raise ValueError("Unsupported dataset mode")


def load_inputs(bundle, protocol_path):
    """Read inference data only; reference file is checked only at scoring."""
    bundle, protocol_path = Path(bundle), Path(protocol_path)
    manifest = json.loads((bundle / "manifest.json").read_text())
    protocol = json.loads(protocol_path.read_text())
    if manifest["protocol_sha256"] != file_sha(protocol_path):
        raise ValueError("Dataset is bound to a different protocol; rebind before running")
    if file_sha(bundle / "inputs.jsonl") != manifest["inputs_sha256"]:
        raise ValueError("Inference data hash changed")
    rows = read_jsonl(bundle / "inputs.jsonl")
    if len(rows) != manifest["input_count"] or not rows:
        raise ValueError("Dataset count mismatch or empty inference set")
    ids = set()
    for row in rows:
        if set(row) - INPUT_FIELDS:
            raise ValueError("Unrecognized inference field; references must remain isolated")
        for key in ("case_id", "group_id", "question"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError("Missing inference identity or question")
        if row["case_id"] in ids:
            raise ValueError("Duplicate case identity")
        ids.add(row["case_id"])
        if set(row.get("upstream", {})) not in (set(), {"SC", "PG"}):
            raise ValueError("Only frozen SC/PG may enter the upstream field")
        if (protocol.get("study") in {COVERAGE_STUDY, DIRECT_STUDY, FACTORIAL_STUDY}
                and row.get("upstream")):
            raise ValueError("Registered component study requires freshly generated SC/PG")
    source_model = (manifest.get("frozen_upstream") or {}).get("model")
    if source_model and source_model != protocol["reader_model"]:
        raise ValueError("Frozen upstream Reader differs from the requested Reader")
    return manifest, protocol, rows


def select_cases(rows, limit):
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    order = sorted(rows, key=lambda row: content_hash(["evimem_validation_v1", row["case_id"]]))
    return order[:limit] if limit else order


def code_identity():
    paths = sorted((ROOT / "src/agents_memory").glob("*.py")) + [Path(__file__)]
    return {str(path.relative_to(ROOT)): file_sha(path) for path in paths}


def make_identity(data_manifest, protocol, rows, args):
    benchmark = benchmark_of(data_manifest)
    budgets = list(args.budgets or protocol["budgets"])
    arms = list(args.arms or protocol["arms"])
    required_arms = registered_arms(protocol)
    if not budgets or len(set(budgets)) != len(budgets) or any(b < 1 for b in budgets):
        raise ValueError("Budgets must be unique positive call counts")
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(required_arms):
        raise ValueError("Invalid or duplicate experiment arms")
    if not {"SC", "PG"}.issubset(arms):
        raise ValueError("Every campaign must include its shared SC and PG controls")
    if set(arms) != set(required_arms):
        raise ValueError(
            "The registered study requires all declared arms; use --limit for a smoke run"
        )
    if (protocol.get("study") in {
        SELECTED_STUDY, COVERAGE_STUDY, DIRECT_STUDY, FACTORIAL_STUDY,
    } and budgets != [3]):
        raise ValueError("Registered revision study uses the frozen budget three")
    identity = {
        "schema_version": 1,
        "dataset_hash": content_hash(data_manifest),
        "inputs_sha256": data_manifest["inputs_sha256"],
        "targets_sha256": data_manifest["targets_sha256"],
        "protocol_sha256": data_manifest["protocol_sha256"],
        "protocol": protocol,
        "benchmark": benchmark,
        "dataset_mode": data_manifest["mode"],
        "freshness": data_manifest["freshness"],
        "freshness_gate_passed": data_manifest.get("freshness_gate_passed", False),
        "case_ids": [row["case_id"] for row in rows],
        "arms": arms,
        "budgets": budgets,
        "model": protocol["reader_model"],
        "metric_names": (
            ["native_accuracy"]
            if benchmark == "longmemeval"
            else ["f1", "judge_accuracy", "judge_relevance", "judge_completeness"]
        ),
        "judge_model": protocol["longmemeval_judge_model"]
        if benchmark == "longmemeval"
        else protocol["locomo_judge_model"],
        "judge_response_model": protocol.get("judge_response_model", "gpt-5.2-2025-12-11"),
        "abstention_answers": protocol["abstention_answers"],
        "code_sha256": code_identity(),
        "method": (factorial_policy_manifest() if protocol.get("study") == FACTORIAL_STUDY
                   else direct_policy_manifest() if protocol.get("study") == DIRECT_STUDY
                   else coverage_policy_manifest() if protocol.get("study") == COVERAGE_STUDY
                   else selected_policy_manifest() if protocol.get("study") == SELECTED_STUDY
                   else policy_manifest()),
        "quality_scope": (
            "New common upstream/evidence protocol, unless frozen upstream is explicit"
        ),
        "cost_scope": (
            "reader_usage is incremental per-arm logical cost; upstream is shared once per case; "
            "physical_usage.json counts physical requests"
        ),
        "partial_case_selection": args.limit is not None,
    }
    return json.loads(json.dumps(identity))


def plan(args):
    manifest, protocol, all_rows = load_inputs(args.data, args.protocol)
    rows = select_cases(all_rows, args.limit)
    identity = make_identity(manifest, protocol, rows, args)
    # Upper bounds count shared VAR/AR only once within each budget; execution
    # remains routed and typically requires fewer calls. API retries are off.
    per_budget = {}
    for budget in identity["budgets"]:
        # Conservative sum over requested outputs; sharing only reduces this.
        limits = {
            "SC": 0,
            "PG": 0,
            "VAR": 3,
            "VAR_AR": 4,
            "VAR_VCR": 6,
            "VAR_AR_VCR": 7,
            "GENERIC_REVISION": budget,
            "CRITIQUE_REWRITE": budget,
            "NO_VAR_DIRECT": 3,
            "COVERAGE": 3,
            "COVERAGE_NO_PLAN": 2,
            "COVERAGE_NO_SOURCE_TEXT": 3,
            "COVERAGE_NO_AR": 2,
            "DIRECT_NO_AR": 2,
            "DIRECT_NO_ROUTE": 3,
            "DIRECT_NO_BOUNDS": 3,
            "SOURCE_PATCH": 3,
            "NO_SOURCE_PATCH": 3,
            "SOURCE_REWRITE": 3,
            "NO_SOURCE_REWRITE": 3,
        }
        per_budget[str(budget)] = sum(min(budget, limits[a]) for a in identity["arms"])
    fresh_upstream = sum(not row.get("upstream") for row in rows)
    # Conservatively allow six calls for the existing RSR/LR/SC/PG path.
    # PG has a second lookup round; transport errors never retry here.
    upstream_bound = fresh_upstream * 6
    review_bound = len(rows) * sum(per_budget.values())
    chars = [
        sum(
            len(t.get("text", ""))
            for k, turns in row["conversation"].items()
            if k.startswith("session_") and isinstance(turns, list)
            for t in turns
        )
        for row in rows
    ]
    output = {
        "status": "plan_only_no_api_calls",
        "reader": protocol["reader_model"],
        "reader_response_model": protocol.get("reader_response_model"),
        "reasoning_effort": protocol.get("reasoning_effort"),
        "judge": identity["judge_model"],
        "questions": len(rows),
        "source_groups": len({r["group_id"] for r in rows}),
        "freshness": manifest["freshness"],
        "freshness_gate_passed": manifest.get("freshness_gate_passed", False),
        "arms": identity["arms"],
        "budgets": identity["budgets"],
        "conservative_reader_call_upper_bound": upstream_bound + review_bound,
        "reader_call_bound_without_sharing_per_case_by_budget": per_budget,
        "judge_call_upper_bound": len(rows) * len(identity["arms"]) * len(identity["budgets"]),
        "per_call_max_output_tokens": protocol["max_output_tokens"],
        "source_text_characters_max": max(chars),
        "review_source_character_cap": protocol["new_data_retrieval"]["max_evidence_characters"],
        "notes": [
            "Call bounds are conservative, not actual usage or monetary prices.",
            "Repeated identical answers share same-question Judge requests.",
            "Unknown/candidate first-use is never automatically promoted to fresh testing.",
            "LongMemEval native rubric uses GPT-5.2; published GPT-4o judging differs.",
        ],
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(Path(args.output), output)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return output


def checked_stage(directory, run_sha, case_id):
    def store(name, input_identity, work):
        identity = json.loads(
            json.dumps(
                {
                    "run_sha256": run_sha,
                    "case_id": case_id,
                    "stage": name,
                    "input": input_identity,
                }
            )
        )
        path = directory / (content_hash([case_id, name]) + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            if (
                saved.get("identity") != identity
                or saved.get("identity_sha256") != content_hash(identity)
                or saved.get("value_sha256") != content_hash(saved.get("value"))
            ):
                raise ValueError("Stage checkpoint input or content mismatch")
            return saved["value"]
        value = work()
        diagnostics = value.get("diagnostics", {})
        if diagnostics.get("status") == "request_error":
            return value
        if not isinstance(value.get("answer"), str) or not value["answer"].strip():
            raise ValueError("Stage did not produce a valid answer")
        atomic_write_json(
            path,
            {
                "identity": identity,
                "identity_sha256": content_hash(identity),
                "value": value,
                "value_sha256": content_hash(value),
            },
        )
        return value

    return store


def claim_run(output, identity):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("identity") != identity or saved.get("identity_sha256") != content_hash(
            identity
        ):
            raise ValueError(
                "Run identity differs in dataset/model/protocol/code; use a new directory"
            )
        return saved
    value = {
        "identity": identity,
        "identity_sha256": content_hash(identity),
        "status": "initialized",
    }
    atomic_write_json(path, value)
    return value


def infer_question(row):
    return (
        row["question"] + "\nQuestion date: " + row["question_date"]
        if row.get("question_date")
        else row["question"]
    )


def generate(args):
    from agents_memory import evimem_validation_transport as transport

    data_manifest, protocol, all_rows = load_inputs(args.data, args.protocol)
    rows = select_cases(all_rows, args.limit)
    if args.require_fresh and not data_manifest.get("freshness_gate_passed"):
        raise ValueError("Dataset has not passed the documented first-use gate")
    identity = make_identity(data_manifest, protocol, rows, args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = claim_run(output, identity)
        run_sha = content_hash(identity)
        client = transport.make_client(
            "reader", protocol["reader_model"], requests_per_minute=args.rpm
        )
        behavior = CompletionBehavior(
            protocol["max_output_tokens"],
            True,
            protocol.get("temperature"),
            retry_delays=(0,),
            require_json_answer=True,
        )
        errors = []

        def run_case(row):
            cid = row["case_id"]
            question = infer_question(row)
            system = build_system(row["conversation"], behavior)

            def bound(stage):
                return transport.bound_client(
                    client,
                    output,
                    run_sha,
                    cid,
                    stage,
                    protocol["reader_model"],
                    protocol.get("reasoning_effort"),
                    protocol["max_output_tokens"],
                    response_model=protocol.get("reader_response_model"),
                )

            upstream_path = output / "upstream" / f"{cid}.json"
            upstream_identity = content_hash([run_sha, row])
            if upstream_path.exists():
                saved = json.loads(upstream_path.read_text())
                if saved.get("identity_sha256") != upstream_identity or saved.get(
                    "value_sha256"
                ) != content_hash(saved.get("value")):
                    raise ValueError("Upstream checkpoint mismatch")
                upstream = saved["value"]
            else:
                if row.get("upstream"):
                    from agents_memory.evimem_validation_upstream import select_review_system

                    review, pool = select_review_system(
                        system, question, protocol["new_data_retrieval"]
                    )
                    upstream = {
                        **row["upstream"],
                        "frozen_reuse": True,
                        "review_session_ids": list(review.raw_sessions),
                        "diagnostics": pool,
                    }
                else:
                    upstream = generate_upstream(
                        system,
                        question,
                        bound,
                        protocol["reader_model"],
                        behavior,
                        retrieval_config=protocol["new_data_retrieval"],
                        stage_store=checked_stage(output / "upstream_stages", run_sha, cid),
                    )
                atomic_write_json(
                    upstream_path,
                    {
                        "identity_sha256": upstream_identity,
                        "value": upstream,
                        "value_sha256": content_hash(upstream),
                    },
                )
            review_system = copy.copy(system)
            review_system.raw_sessions = {
                sid: system.raw_sessions[sid] for sid in upstream["review_session_ids"]
            }
            upstream_usage = (
                {"frozen_reuse": True}
                if upstream.get("frozen_reuse")
                else transport.usage_for_stages(output, cid, ["UPSTREAM_"])
            )
            generated = []
            for budget in identity["budgets"]:
                execute_arms = (
                    run_factorial_arms if protocol.get("study") == FACTORIAL_STUDY
                    else run_direct_ablation_arms if protocol.get("study") == DIRECT_STUDY
                    else run_coverage_arms if protocol.get("study") == COVERAGE_STUDY
                    else run_selected_arms if protocol.get("study") == SELECTED_STUDY
                    else run_arms
                )
                values = execute_arms(
                    review_system,
                    question,
                    upstream["SC"],
                    upstream["PG"],
                    lambda stage, b=budget: bound(f"budget_{b}/{stage}"),
                    protocol["reader_model"],
                    behavior,
                    arms=identity["arms"],
                    max_calls_per_arm=budget,
                    max_output_tokens=protocol["max_output_tokens"],
                    stage_store=checked_stage(output / f"stages_budget_{budget}", run_sha, cid),
                )
                for arm, value in values.items():
                    diag = value["diagnostics"]
                    status = diag.get("status", "complete")
                    usage = diag.get("usage", {})
                    stages = [f"budget_{budget}/{s}/" for s in value["stages"]]
                    trace_usage = transport.usage_for_stages(output, cid, stages) if stages else {}
                    record = {
                        "case_id": cid,
                        "group_id": row["group_id"],
                        "arm": arm,
                        "budget_calls": budget,
                        "answer": value["answer"],
                        "status": "ok" if status == "complete" else status,
                        "reader_usage": {
                            "calls": diag["logical_calls"],
                            "input_tokens": usage.get("prompt_tokens", 0),
                            "output_tokens": usage.get("completion_tokens", 0),
                            "reasoning_tokens": usage.get("reasoning_tokens", 0),
                            "elapsed_seconds": trace_usage.get("elapsed_seconds", 0),
                            "usage_complete": (
                                usage.get("calls_without_usage", 0) == 0
                                and (
                                    not stages
                                    or (
                                        trace_usage.get("usage_complete", False)
                                        and trace_usage.get("calls") == diag["logical_calls"]
                                    )
                                )
                            ),
                        },
                        "upstream_usage": upstream_usage,
                        "stages": value["stages"],
                        "answer_sha256": content_hash(value["answer"]),
                        "diagnostics": diag,
                    }
                    checkpoint = (
                        output / "result_checkpoints" / f"{content_hash([cid, arm, budget])}.json"
                    )
                    atomic_write_json(
                        checkpoint,
                        {
                            "run_sha256": run_sha,
                            "record": record,
                            "record_sha256": content_hash(record),
                        },
                    )
                    generated.append(record)
            return generated

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_case, row): row["case_id"] for row in rows}
            for future in as_completed(futures):
                cid = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    errors.append({"case_id": cid, "error_type": type(exc).__name__})
                print(
                    json.dumps(
                        {
                            "completed_cases": sum(f.done() for f in futures),
                            "total_cases": len(rows),
                            "failed_cases": len(errors),
                        }
                    ),
                    flush=True,
                )
        results = []
        for path in sorted((output / "result_checkpoints").glob("*.json")):
            saved = json.loads(path.read_text())
            if saved["run_sha256"] != run_sha or saved["record_sha256"] != content_hash(
                saved["record"]
            ):
                raise ValueError("Result checkpoint identity mismatch")
            results.append(saved["record"])
        write_jsonl(output / "results.jsonl", results)
        expected_count = len(rows) * len(identity["arms"]) * len(identity["budgets"])
        complete = (
            len(results) == expected_count
            and not errors
            and all(row["status"] in COMPLETE for row in results)
        )
        manifest.update(
            status="generated" if complete else "partial",
            errors=errors,
            completed_result_rows=sum(row["status"] in COMPLETE for row in results),
            expected_result_rows=expected_count,
            results_sha256=file_sha(output / "results.jsonl"),
        )
        atomic_write_json(output / "manifest.json", manifest)
        transport.write_physical_usage(output)
        if not complete:
            raise RuntimeError(
                "Campaign incomplete; successful requests are checkpointed for resume"
            )
    return manifest


def score(args):
    from agents_memory import evimem_validation_transport as transport
    from agents_memory.evimem_validation_scoring import score_answer

    output = Path(args.output)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((output / "manifest.json").read_text())
        identity = manifest["identity"]
        if manifest["identity_sha256"] != content_hash(identity):
            raise ValueError("Run identity changed")
        if code_identity() != identity["code_sha256"]:
            raise ValueError("Runtime/scoring code changed since generation")
        data_manifest, protocol, inputs = load_inputs(args.data, args.protocol)
        if content_hash(data_manifest) != identity["dataset_hash"]:
            raise ValueError("Scoring data differs from generation")
        target_path = Path(args.data) / "targets.jsonl"
        if file_sha(target_path) != identity["targets_sha256"]:
            raise ValueError("Scoring targets changed")
        if file_sha(output / "results.jsonl") != manifest["results_sha256"]:
            raise ValueError("Generated results changed")
        targets = {r["case_id"]: r for r in read_jsonl(target_path)}
        questions = {r["case_id"]: infer_question(r) for r in inputs}
        results = read_jsonl(output / "results.jsonl")
        model = identity["judge_model"]
        client = transport.make_client("evaluator", model, requests_per_minute=args.rpm)
        run_sha = manifest["identity_sha256"]
        # One key represents one case/target/answer/model judgement, even when
        # several arms or budgets produced the same answer. Build unique jobs
        # before submitting threads so concurrent workers cannot race to score
        # or checkpoint the same answer twice.
        jobs = {}
        row_keys = {}
        row_errors = {}
        for index, row in enumerate(results):
            if row["status"] not in COMPLETE:
                row_errors[index] = {
                    "case_id": row["case_id"],
                    "error_type": "IncompleteReaderResult",
                }
                continue
            try:
                cid, answer = row["case_id"], row["answer"]
                target = targets[cid]
                question = questions[cid]
                key = content_hash([cid, question, target, answer, model, identity["benchmark"]])
                row_keys[index] = key
                jobs.setdefault(key, (cid, question, target, answer))
            except Exception as exc:
                row_errors[index] = {
                    "case_id": row["case_id"],
                    "arm": row["arm"],
                    "error_type": type(exc).__name__,
                }

        def score_unique(key, job):
            cid, question, target, answer = job
            path = output / "score_checkpoints" / f"{key}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if (
                    saved.get("run_sha256") != run_sha
                    or saved.get("key") != key
                    or saved.get("value_sha256") != content_hash(saved.get("value"))
                ):
                    raise ValueError("Score checkpoint mismatch")
                return saved["value"]
            bound = transport.bound_client(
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
                target["reference"],
                answer,
                benchmark=identity["benchmark"],
                category=target["category"],
                native_id=target["native_id"],
                client=bound,
                model=model,
                max_output_tokens=protocol["judge_max_output_tokens"],
            )
            atomic_write_json(
                path,
                {
                    "run_sha256": run_sha,
                    "key": key,
                    "value": value,
                    "value_sha256": content_hash(value),
                },
            )
            return value

        values, failures = {}, {}
        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(score_unique, key, job): key for key, job in jobs.items()}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    values[key] = future.result()
                except Exception as exc:
                    failures[key] = type(exc).__name__
                completed += 1
                if completed % 25 == 0 or completed == len(jobs):
                    print(
                        json.dumps(
                            {
                                "completed_unique_scores": completed,
                                "total_unique_scores": len(jobs),
                                "failed_unique_scores": len(failures),
                            }
                        ),
                        flush=True,
                    )
        if not jobs:
            print(
                json.dumps(
                    {
                        "completed_unique_scores": 0,
                        "total_unique_scores": 0,
                        "failed_unique_scores": 0,
                    }
                ),
                flush=True,
            )

        # Reconstruct scores and errors in results.jsonl order, independent of
        # thread completion order. One failed unique job invalidates every row
        # that depended on that answer; it never supplies a synthetic zero.
        scored, errors = [], []
        for index, row in enumerate(results):
            if index in row_errors:
                errors.append(row_errors[index])
                continue
            key = row_keys[index]
            if key in failures:
                errors.append(
                    {
                        "case_id": row["case_id"],
                        "arm": row["arm"],
                        "error_type": failures[key],
                    }
                )
                continue
            value = values[key]
            scored.append(
                {
                    "case_id": row["case_id"],
                    "arm": row["arm"],
                    "budget_calls": row["budget_calls"],
                    "status": "ok",
                    "answer_sha256": content_hash(row["answer"]),
                    **value,
                }
            )
        write_jsonl(output / "scores.jsonl", scored)
        complete = len(scored) == manifest["expected_result_rows"] and not errors
        manifest.update(
            status="judged" if complete else "partial",
            scoring_errors=errors,
            completed_score_rows=len(scored),
            scores_sha256=file_sha(output / "scores.jsonl"),
        )
        atomic_write_json(output / "manifest.json", manifest)
        transport.write_physical_usage(output)
        if not complete:
            raise RuntimeError(
                "Scoring incomplete; no failed judgement is converted to a zero score"
            )
    return manifest


def rebind(args):
    source, target = Path(args.data), Path(args.output)
    manifest = json.loads((source / "manifest.json").read_text())
    if target.exists() and any(target.iterdir()):
        raise ValueError("Refusing to replace a prepared dataset")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("inputs", "targets"):
        path = source / f"{name}.jsonl"
        if file_sha(path) != manifest[f"{name}_sha256"]:
            raise ValueError("Source bundle content changed")
        # Independent files prevent later writes through one path changing the other.
        import shutil

        shutil.copyfile(path, target / path.name)
    manifest["previous_protocol_sha256"] = manifest["protocol_sha256"]
    manifest["protocol_sha256"] = file_sha(args.protocol)
    manifest["rebound_from_manifest_sha256"] = file_sha(source / "manifest.json")
    manifest["freshness_gate_passed"] = False
    if manifest["freshness"] != "development":
        manifest["freshness"] = "candidate"
    manifest.pop("first_use_attestation", None)
    manifest.pop("first_use_declaration", None)
    manifest.pop("first_use_declaration_sha256", None)
    manifest["freshness_reason"] = (
        "Protocol changed: original development status persists; "
        "candidates require a declaration bound to the new protocol"
    )
    atomic_write_json(target / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "output": str(target),
                "input_count": manifest["input_count"],
                "protocol_sha256": manifest["protocol_sha256"],
            },
            indent=2,
        )
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["plan", "run", "score", "rebind"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    p.add_argument("--output", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--budgets", nargs="+", type=int)
    p.add_argument("--arms", nargs="+", choices=SUPPORTED_ARMS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rpm", type=float, default=60)
    p.add_argument("--require-fresh", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if args.command != "plan" and args.output is None:
        raise SystemExit("--output is required")
    if args.workers < 1 or args.rpm <= 0:
        raise SystemExit("workers and rpm must be positive")
    try:
        return {"plan": plan, "run": generate, "score": score, "rebind": rebind}[args.command](args)
    except Exception as exc:
        # A model exception can carry request headers. Persist structured failure
        # traces only, and keep console messages free from arbitrary exception text.
        print(f"Validation stopped: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
