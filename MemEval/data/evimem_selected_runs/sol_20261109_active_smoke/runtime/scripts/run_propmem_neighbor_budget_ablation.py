#!/usr/bin/env python3
"""Compare adjacent/nonadjacent turn evidence with the same supplemental cap."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import run_propmem_a20_reuse as a20
import run_propmem_representation_ablation as representation
import tiktoken
from dotenv import load_dotenv
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials
from agents_memory.propmem_neighbor_budget_ablation import (
    ARMS,
    build_pair,
    policy_manifest,
    request_for_arm,
    tokenizer_manifest,
)
from agents_memory.propmem_profiles import validate_profile_model_environment
from agents_memory.propmem_representation_ablation import clean_answer

ROOT = a20.ROOT
DEPENDENCIES = tuple(
    dict.fromkeys(
        (
            *representation.DEPENDENCIES,
            "scripts/run_propmem_neighbor_budget_ablation.py",
            "src/agents_memory/propmem_neighbor_budget_ablation.py",
        )
    )
)


def token_summary(prepared):
    diagnostics = [pair[ARMS[0]]["diagnostics"] for pair in prepared.values()]
    comparable = [pair for pair in prepared.values() if pair[ARMS[0]]["diagnostics"]["comparable"]]
    gaps = [
        pair[ARMS[0]]["diagnostics"]["supplement_tokens"]
        - pair[ARMS[1]]["diagnostics"]["supplement_tokens"]
        for pair in comparable
    ]
    absolute = sorted(abs(gap) for gap in gaps)
    prompt_gaps = [
        pair[ARMS[0]]["diagnostics"].get("prompt_text_tokens", 0)
        - pair[ARMS[1]]["diagnostics"].get("prompt_text_tokens", 0)
        for pair in comparable
    ]
    return {
        "all_questions": len(prepared),
        "comparable_questions": len(comparable),
        "no_comparison_questions": len(prepared) - len(comparable),
        "comparison_status_counts": dict(
            Counter(item["comparison_status"] for item in diagnostics)
        ),
        "shared_cap_min": min(item["shared_supplement_token_cap"] for item in diagnostics),
        "shared_cap_max": max(item["shared_supplement_token_cap"] for item in diagnostics),
        "shared_cap_mean": mean(item["shared_supplement_token_cap"] for item in diagnostics),
        "actual_supplement_token_delta_adjacent_minus_nonadjacent_mean": mean(gaps)
        if gaps
        else None,
        "actual_supplement_token_absolute_delta_median": median(absolute) if absolute else None,
        "actual_supplement_token_absolute_delta_p95": absolute[
            min(len(absolute) - 1, int(len(absolute) * 0.95))
        ]
        if absolute
        else None,
        "actual_supplement_token_absolute_delta_max": max(absolute) if absolute else None,
        "actual_prompt_text_token_delta_adjacent_minus_nonadjacent_mean": mean(prompt_gaps)
        if prompt_gaps
        else None,
        "actual_prompt_text_token_absolute_delta_max": max(map(abs, prompt_gaps))
        if prompt_gaps
        else None,
        "limitation": "The two arms share an upper bound, not an exact token count. "
        "All no-comparison rows remain in the full benchmark and share a seed-only answer.",
    }


def load_seed_reuse(source, anchors, prepared, systems, profile):
    """Only completed source runs with exact request/response checkpoints qualify."""
    if all(pair[ARMS[0]]["diagnostics"]["comparable"] for pair in prepared.values()):
        return {}, {}, {"status": "not_needed_all_questions_comparable"}
    manifest_path = source / "manifest.json"
    if not manifest_path.exists():
        return {}, {}, {"status": "absent_no_reuse", "source_dir": str(source.resolve())}
    manifest = a20.a19.read(manifest_path)
    if manifest["status"] != "complete":
        return {}, {}, {"status": "incomplete_no_reuse", "source_dir": str(source.resolve())}
    identity = manifest["identity"]
    if identity.get("experiment") != "representation_ablation":
        raise ValueError("Seed source is not a representation ablation")
    if identity["profile"] != json.loads(json.dumps(profile.public_dict())):
        raise ValueError("Seed source model profile differs")
    for relative, digest in identity["code_sha256"].items():
        if a20.a19.sha(source / "runtime_code" / relative) != digest:
            raise ValueError("Seed source frozen code was modified")
    source_identity_sha = content_hash(identity)
    reused, grades, hashes = {}, {}, {}
    for anchor in anchors:
        qid = anchor["question_id"]
        pair = prepared[qid]
        if pair[ARMS[0]]["diagnostics"]["comparable"]:
            continue
        request = request_for_arm(
            systems[anchor["sample_id"]], anchor["question"], pair[ARMS[0]], profile
        )
        stem = content_hash(["raw_seed", qid])
        answer_path = source / "raw_seed" / "answer_checkpoints" / f"{stem}.json"
        answer = a20.a19.checked_checkpoint(answer_path, source_identity_sha, qid)
        if answer is None or answer["request_sha256"] != content_hash(request):
            continue
        call_key = content_hash(["raw_seed", qid, request])
        call_path = source / "call_checkpoints" / f"{call_key}.json"
        call = a20.a19.checked_checkpoint(call_path, source_identity_sha, call_key)
        if not call or call["status"] != "ok" or call["request"] != request:
            raise ValueError("Seed answer lacks an exact successful request checkpoint")
        decoded = representation.decode_response(
            ChatCompletion.model_validate(call["response"]), request, profile
        )
        if clean_answer(decoded["answer"]) != answer["answer"]:
            raise ValueError("Seed response and recorded answer differ")
        reused[qid] = {
            **answer,
            "answer_origin": "historical_seed_exact_request",
            "source_checkpoint": str(answer_path.resolve()),
        }
        hashes[qid] = {"answer": a20.a19.sha(answer_path), "call": a20.a19.sha(call_path)}
        row_path = source / "raw_seed" / "result_checkpoints" / f"{stem}.json"
        row = a20.a19.checked_checkpoint(row_path, source_identity_sha, qid)
        if row and row.get("judge_status") == "ok":
            if (
                any(row[key] != anchor[key] for key in ("question", "ground_truth", "sample_id"))
                or row["predicted"] != answer["answer"]
            ):
                raise ValueError("Seed score identity differs")
            grades[content_hash([qid, row["question"], row["ground_truth"], row["predicted"]])] = {
                key: row[key] for key in a20.SCORE_FIELDS if key != "f1"
            }
            hashes[qid]["result"] = a20.a19.sha(row_path)
    return (
        reused,
        grades,
        {
            "status": "verified",
            "source_dir": str(source.resolve()),
            "manifest_sha256": a20.a19.sha(manifest_path),
            "reused_answers": len(reused),
            "checkpoint_inventory_sha256": content_hash(hashes),
        },
    )


def prepare(args):
    anchors, previous, expected, systems, profile, provenance = a20.prepare(args)
    replay = a20.a19.read(args.replay_navigation)
    if replay["dataset_sha256"] != content_hash(a20.a19.read(args.data_file)) or set(
        replay["questions"]
    ) != set(expected):
        raise ValueError("Navigation dataset/inventory differs")
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", "/private/tmp/memeval-neighbor-tiktoken")
    encoding = tiktoken.encoding_for_model(profile.reader_model)
    prepared = {}
    for index, anchor in enumerate(anchors, 1):
        qid = anchor["question_id"]
        navigation = replay["questions"][qid]
        if (
            navigation["question"] != anchor["question"]
            or navigation["sample_id"] != anchor["sample_id"]
        ):
            raise ValueError("Navigation question identity changed")
        pair = build_pair(systems[anchor["sample_id"]], anchor["question"], navigation, encoding)
        for arm, value in pair.items():
            request = request_for_arm(
                systems[anchor["sample_id"]], anchor["question"], value, profile
            )
            value["request"] = request
            value["diagnostics"].update(
                request_sha256=content_hash(request),
                prompt_text_tokens=len(
                    encoding.encode(request["messages"][0]["content"], disallowed_special=())
                ),
            )
        prepared[qid] = pair
        if index % 250 == 0:
            print(f"Prepared exact-turn budgets: {index}/{len(anchors)}", flush=True)
    reused, reusable_grades, seed_provenance = load_seed_reuse(
        args.seed_source_dir, anchors, prepared, systems, profile
    )
    summary = token_summary(prepared)
    summary.update(
        reader_model=profile.reader_model,
        judge_model=profile.judge_model,
        new_extraction_calls=0,
        new_embedding_calls=0,
        historical_seed_answers_reused=len(reused),
        new_reader_call_upper_bound=len(anchors) + summary["comparable_questions"] - len(reused),
        new_judge_call_upper_bound=len(anchors)
        + summary["comparable_questions"]
        - len(reusable_grades),
    )
    provenance.update(
        navigation_sha256=a20.a19.sha(args.replay_navigation),
        seed_reuse=seed_provenance,
        prepared_evidence_inventory_sha256=content_hash(
            {
                qid: {arm: value["diagnostics"] for arm, value in pair.items()}
                for qid, pair in prepared.items()
            }
        ),
    )
    return (
        anchors,
        previous,
        expected,
        profile,
        provenance,
        prepared,
        reused,
        reusable_grades,
        tokenizer_manifest(encoding),
        summary,
    )


class AnswerCache:
    def __init__(self, output, identity_sha, client, profile, reused):
        self.output, self.identity_sha, self.client = output, identity_sha, client
        self.profile, self.reused = profile, reused
        self.guard = threading.Lock()
        self.locks = {}

    def get(self, qid, request):
        key = content_hash([qid, request])
        with self.guard:
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:
            path = self.output / "answer_checkpoints" / f"{key}.json"
            saved = a20.a19.checked_checkpoint(path, self.identity_sha, key)
            if saved:
                if saved["request_sha256"] != content_hash(request):
                    raise ValueError("Answer request hash mismatch")
                return saved
            historic = self.reused.get(qid)
            if historic and historic["request_sha256"] == content_hash(request):
                result = dict(historic)
            else:
                captured = representation.StageClient(
                    self.client,
                    self.output,
                    self.identity_sha,
                    "neighbor_reader",
                    qid,
                    validator=lambda response, query: representation.decode_response(
                        response, query, self.profile
                    ),
                )
                response = captured.chat.completions.create(**request)
                decoded = representation.decode_response(response, request, self.profile)
                result = {
                    "answer": clean_answer(decoded["answer"]),
                    "request_sha256": content_hash(request),
                    "answer_origin": "new_reader",
                    "response_model": response.model,
                    "usage": response.model_dump(mode="json").get("usage"),
                }
            a20.a19.checkpoint(path, self.identity_sha, key, result)
            return result


class ExactGrades(a20.GradeCache):
    def __init__(self, output, identity_sha, grade, anchors, previous, additional):
        super().__init__(output, identity_sha, grade)
        self.exact = {}
        for rows in (anchors, previous):
            for row in rows:
                key = content_hash(
                    [row["question_id"], row["question"], row["ground_truth"], row["predicted"]]
                )
                self.exact.setdefault(
                    key, {field: row[field] for field in a20.SCORE_FIELDS if field != "f1"}
                )
        for key, value in additional.items():
            self.exact.setdefault(key, value)

    def get(self, qid, question, expected, answer):
        frozen = self.exact.get(content_hash([qid, question, expected, answer]))
        if frozen is not None:
            return dict(frozen), "exact_frozen_answer"
        return super().get(qid, question, expected, answer)


def run_question(anchor, arm, prepared, answers, grades, output, identity_sha):
    qid = anchor["question_id"]
    path = output / arm / "result_checkpoints" / f"{content_hash(qid)}.json"
    saved = a20.a19.checked_checkpoint(path, identity_sha, qid)
    if saved and saved.get("answer_status") == "ok" and saved.get("judge_status") == "ok":
        return saved
    row = {
        key: anchor[key]
        for key in (
            "sample_id",
            "question_id",
            "question",
            "ground_truth",
            "category",
            "category_name",
        )
    }
    row["experiment_metadata"] = {
        "type": "common_supplement_budget_neighbor_ablation",
        "arm": arm,
        "source": "same_frozen_five_seeds_and_exact_original_turns",
        "comparable": prepared["diagnostics"]["comparable"],
    }
    row["answer_diagnostics"] = dict(prepared["diagnostics"])
    try:
        answer = answers.get(qid, prepared["request"])
        row.update(
            predicted=answer["answer"],
            answer_status="ok",
            f1=a20.evaluation.compute_f1(answer["answer"], anchor["ground_truth"]),
        )
        row["answer_diagnostics"].update(
            {key: value for key, value in answer.items() if key != "answer"}
        )
        score, origin = grades.get(qid, row["question"], row["ground_truth"], row["predicted"])
        row.update(score, judge_reuse_source=origin)
    except Exception as exc:
        row.setdefault("predicted", None)
        row.setdefault("answer_status", "error")
        row.setdefault("f1", None)
        row.update(judge_status="error", error=redact_credentials(str(exc)))
    a20.a19.checkpoint(path, identity_sha, qid, row)
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=a20.DEFAULT_SOURCE)
    parser.add_argument(
        "--seed-source-dir",
        type=Path,
        default=ROOT / "data/mechanism_ablation_20260915/representation",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/mechanism_ablation_20260915/neighbor_budget"
    )
    parser.add_argument(
        "--replay-navigation",
        type=Path,
        default=ROOT / "data/a3_improvement_20260910/verified_navigation_replay.json",
    )
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260915)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if min(args.concurrency, args.request_rpm, args.checkpoint_every) <= 0:
        raise ValueError("Concurrency, RPM and checkpoint interval must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    (
        anchors,
        previous,
        expected,
        profile,
        provenance,
        prepared,
        reused,
        reusable_grades,
        tokenizer,
        plan,
    ) = prepare(args)
    print(json.dumps({"status": "inputs_verified", "tokenizer": tokenizer, **plan}), flush=True)
    if args.dry_run:
        return
    output = args.output_dir.resolve()
    sources = (
        args.source_dir.resolve(),
        args.seed_source_dir.resolve(),
        Path(provenance["ancestor"]["source_dir"]),
    )
    if any(
        output == source or output in source.parents or source in output.parents
        for source in sources
    ):
        raise ValueError("Output must be separate from every frozen source")
    load_dotenv(ROOT / ".env")
    validate_profile_model_environment(profile)
    for role in ("READER", "EVALUATOR"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    roles = a20.a19.configure_review_roles(profile)
    identity = json.loads(
        json.dumps(
            {
                "experiment": "neighbor_budget_ablation",
                "source": provenance,
                "plan": plan,
                "profile": profile.public_dict(),
                "tokenizer": tokenizer,
                "policy": policy_manifest(),
                "roles": {key: value.public_dict() for key, value in roles.items()},
                "selection": [row["question_id"] for row in anchors],
                "judge": {
                    "prompt_sha256": content_hash(a20.evaluation.JUDGE_PROMPT),
                    "max_output_tokens": a20.JUDGE_TOKENS,
                    "reuse": "A19 then A18 then exact seed then shared same-answer cache",
                },
                "code_sha256": {
                    relative: a20.a19.sha(ROOT / relative) for relative in DEPENDENCIES
                },
            }
        )
    )
    identity_sha = content_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    rows = {arm: {} for arm in ARMS}
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "manifest.json"
        if path.exists():
            prior = a20.a19.read(path)
            if not args.resume or prior["identity"] != identity:
                raise ValueError("Resume requires the same sources, tokenizer, policy and code")
            started = prior["started_at"]
        else:
            if args.resume or any(item.name != ".run.lock" for item in output.iterdir()):
                raise ValueError("A new experiment requires an empty output directory")
            started = datetime.now(timezone.utc).isoformat()
        for relative in DEPENDENCIES:
            target = output / "runtime_code" / relative
            if target.exists() and a20.a19.sha(target) != identity["code_sha256"][relative]:
                raise ValueError("Frozen runtime source was modified")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative).read_bytes())
        atomic_write_json(
            output / "evidence_plan.json",
            {
                qid: {arm: value["diagnostics"] for arm, value in pair.items()}
                for qid, pair in prepared.items()
            },
        )

        def manifest(status, **extra):
            atomic_write_json(
                path, {"status": status, "identity": identity, "started_at": started, **extra}
            )

        def persist():
            summaries = {}
            eligible = {
                qid for qid, pair in prepared.items() if pair[ARMS[0]]["diagnostics"]["comparable"]
            }
            for arm in ARMS:
                ordered = [
                    rows[arm][row["question_id"]]
                    for row in anchors
                    if row["question_id"] in rows[arm]
                ]
                full = a20.a19.paired.summarize(
                    ordered, [expected[row["question_id"]] for row in anchors]
                )
                comparable_rows = [row for row in ordered if row["question_id"] in eligible]
                subset = (
                    a20.a19.paired.summarize(comparable_rows, [expected[qid] for qid in eligible])
                    if eligible
                    else None
                )
                summaries[arm] = {
                    "all_questions": full,
                    "comparable_questions_only": subset,
                    "answer_origins": dict(
                        Counter(
                            row.get("answer_diagnostics", {}).get("answer_origin", "error")
                            for row in ordered
                        )
                    ),
                }
                atomic_write_json(
                    output / arm / f"{arm}_results.json",
                    {
                        "system": "PropMem",
                        "variant": arm,
                        "gateway_configuration": identity,
                        "experiment_metadata": {
                            "type": "common_supplement_budget_neighbor_ablation",
                            "source": provenance,
                            "arm": arm,
                        },
                        "summary": full,
                        "results": ordered,
                    },
                )
            atomic_write_json(
                output / "ablation_summary.json",
                {"token_budget_audit": plan, "variants": summaries},
            )
            return summaries

        pending = []
        for anchor in anchors:
            for arm in ARMS:
                qid = anchor["question_id"]
                saved = a20.a19.checked_checkpoint(
                    output / arm / "result_checkpoints" / f"{content_hash(qid)}.json",
                    identity_sha,
                    qid,
                )
                if (
                    saved
                    and saved.get("answer_status") == "ok"
                    and saved.get("judge_status") == "ok"
                ):
                    rows[arm][qid] = saved
                else:
                    pending.append((arm, anchor))
        random.Random(args.sample_seed).shuffle(pending)
        manifest("running")
        client = judge_client = None
        try:
            client = create_openai_client(roles["reader"])
            judge_client = create_openai_client(roles["evaluator"])

            def grade(qid, question, expected_answer, answer):
                def validate(response, request):
                    replay = SimpleNamespace(
                        chat=SimpleNamespace(
                            completions=SimpleNamespace(create=lambda **kw: response)
                        )
                    )
                    result = a20.fixed_judge(
                        question, expected_answer, answer, replay, profile.judge_model
                    )
                    if result["judge_status"] != "ok":
                        raise ValueError(result["judge_explanation"])

                captured = representation.StageClient(
                    judge_client,
                    output,
                    identity_sha,
                    "neighbor_judge",
                    content_hash([qid, answer]),
                    validator=validate,
                )
                return a20.fixed_judge(
                    question, expected_answer, answer, captured, profile.judge_model
                )

            grades = ExactGrades(output, identity_sha, grade, anchors, previous, reusable_grades)
            answers = AnswerCache(output, identity_sha, client, profile, reused)
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = {
                    pool.submit(
                        run_question,
                        anchor,
                        arm,
                        prepared[anchor["question_id"]][arm],
                        answers,
                        grades,
                        output,
                        identity_sha,
                    ): arm
                    for arm, anchor in pending
                }
                for number, future in enumerate(as_completed(futures), 1):
                    row = future.result()
                    rows[futures[future]][row["question_id"]] = row
                    if number % args.checkpoint_every == 0:
                        persist()
                        print(f"{number}/{len(pending)} neighbor-budget rows recorded", flush=True)
            summaries = persist()
            errors = sum(
                value["all_questions"]["n_questions"]
                - min(value["all_questions"]["n_answered"], value["all_questions"]["n_judged"])
                for value in summaries.values()
            )
            calls = Counter()
            for trace in (output / "call_traces").glob("*.json"):
                record = a20.a19.read(trace)
                calls[f"{record['metadata']['stage']}:{record['status']}"] += 1
            manifest(
                "complete" if not errors else "completed_with_errors",
                pending_rows=errors,
                physical_calls=dict(calls),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            print(json.dumps({"pending_rows": errors, "physical_calls": calls}), flush=True)
        except BaseException as exc:
            persist()
            manifest("interrupted", error=redact_credentials(str(exc)))
            raise
        finally:
            if client:
                client.close()
            if judge_client:
                judge_client.close()


if __name__ == "__main__":
    main()
