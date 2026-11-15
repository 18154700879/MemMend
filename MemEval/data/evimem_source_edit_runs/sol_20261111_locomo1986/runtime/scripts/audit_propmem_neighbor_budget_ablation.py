#!/usr/bin/env python3
"""Offline audit of source selection, tokenizer budgets, calls and frozen scoring."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import run_propmem_neighbor_budget_ablation as runner
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_neighbor_budget_ablation import ARMS, policy_manifest
from agents_memory.propmem_representation_ablation import clean_answer


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equivalent(actual, expected, context):
    """Compare recomputed summaries without treating summation roundoff as drift."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"{context}: field inventory differs")
        for key in expected:
            equivalent(actual[key], expected[key], f"{context}.{key}")
    elif isinstance(actual, list) and isinstance(expected, list):
        require(len(actual) == len(expected), f"{context}: list length differs")
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            equivalent(left, right, f"{context}[{index}]")
    elif isinstance(actual, float) or isinstance(expected, float):
        require(
            isinstance(actual, (int, float)) and isinstance(expected, (int, float)),
            f"{context}: numeric type differs",
        )
        require(
            math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= 1e-12,
            f"{context}: numeric value differs",
        )
    else:
        require(actual == expected, f"{context}: value differs")


def row_inventory(rows, anchors):
    expected = {row["question_id"]: row for row in anchors}
    indexed = {row["question_id"]: row for row in rows}
    require(len(indexed) == len(rows), "Duplicate output question")
    require(indexed.keys() == expected.keys(), "Missing or extra output questions")
    for qid, row in indexed.items():
        anchor = expected[qid]
        for key in ("sample_id", "question", "ground_truth", "category", "category_name"):
            require(row[key] == anchor[key], f"Question/reference identity differs: {qid} {key}")
        require(
            row.get("answer_status") == row.get("judge_status") == "ok",
            f"Unfinished answer or Judge: {qid}",
        )
        require(
            isinstance(row.get("predicted"), str) and row["predicted"].strip(),
            f"Missing answer: {qid}",
        )
        score = runner.a20.evaluation.compute_f1(row["predicted"], row["ground_truth"])
        equivalent(row["f1"], score, f"F1 {qid}")
        for field in runner.a20.a19.paired.JUDGE_KEYS:
            require(
                type(row.get(field)) is int and row[field] in (0, 1),
                f"Nonbinary Judge dimension: {qid} {field}",
            )
        require(isinstance(row.get("judge_explanation"), str), f"Missing Judge rationale: {qid}")
    return indexed


def raw_catalog(data_file, profile):
    systems = {}
    for conversation in runner.a20.a19.read(data_file):
        system = PropMemSystem(
            use_propositions=False,
            use_clustering=False,
            extraction_behavior=profile.extraction,
            answer_behavior=profile.answer,
            retrieval_config=runner.a20.a19.paired.resolve_propmem_retrieval(
                runner.a20.a19.paired.BASELINE
            ),
        )
        system.ingest_conversation(
            {"conversation": conversation["conversation"]}, object(), profile.extraction_model
        )
        systems[conversation["sample_id"]] = system
    return systems


def verify_source_pair(system, navigation, pair):
    """Independently check that reconstruction contains whole original records."""
    seeds = set(navigation["seed_session_ids"])
    require(
        len(seeds) == len(navigation["seed_session_ids"]) == 5,
        "Exactly five distinct protected seeds are required",
    )
    neighborhood = set(navigation["selected_session_ids"])
    pool_ids = {
        ARMS[0]: neighborhood - seeds,
        ARMS[1]: set(system.raw_sessions) - neighborhood,
    }
    require(pool_ids[ARMS[0]].isdisjoint(pool_ids[ARMS[1]]), "Candidate pools overlap")
    caps = {pair[arm]["diagnostics"]["shared_supplement_token_cap"] for arm in ARMS}
    require(len(caps) == 1 and 0 <= next(iter(caps)) <= 2048, "Different or invalid token caps")
    for arm in ARMS:
        item = pair[arm]
        diagnostic = item["diagnostics"]
        require(set(diagnostic["pool_session_ids"]) == pool_ids[arm], "Candidate pool differs")
        require(set(diagnostic["seed_session_ids"]) == seeds, "Seed inventory changed")
        require(
            diagnostic["supplement_tokens"] <= diagnostic["shared_supplement_token_cap"],
            "Supplement exceeds the common token cap",
        )
        shown = {session.session_id: session for session in item["sessions"]}
        require(len(shown) == len(item["sessions"]), "Duplicate displayed source session")
        require(seeds <= shown.keys(), "Protected seed was removed")
        for seed in seeds:
            require(shown[seed] == system.raw_sessions[seed], "A protected seed was truncated")
        extra_coordinates = set()
        for sid, session in shown.items():
            original = system.raw_sessions[sid]
            require(
                session.timestamp == original.timestamp
                and session.session_index == original.session_index,
                "Source date/index changed",
            )
            if sid not in seeds:
                require(sid in pool_ids[arm], "Extra turn crossed the assigned pool")
                for turn in session.turns:
                    matches = [
                        value for value in original.turns if value.turn_index == turn.turn_index
                    ]
                    require(
                        len(matches) == 1 and turn == matches[0], "Turn is truncated or fabricated"
                    )
                    extra_coordinates.add((sid, turn.turn_index))
        recorded = [
            (item["session_id"], item["turn_index"]) for item in diagnostic["extra_turn_ids"]
        ]
        require(
            len(recorded) == len(set(recorded)) and set(recorded) == extra_coordinates,
            "Displayed extra turns differ from their recorded coordinates",
        )
        require(len(recorded) == diagnostic["extra_turn_count"], "Extra turn count differs")
        require(
            item["evidence"] == system._serialize_raw_sessions(item["sessions"]),
            "Evidence serializer changed source text",
        )
        require(
            content_hash(item["evidence"]) == diagnostic["evidence_sha256"], "Evidence hash differs"
        )
        require(
            content_hash(item["request"]) == diagnostic["request_sha256"], "Request hash differs"
        )
    if not pair[ARMS[0]]["diagnostics"]["comparable"]:
        require(
            pair[ARMS[0]]["request"] == pair[ARMS[1]]["request"],
            "No-comparison arms do not share the seed-only request",
        )


def judge_request(row, profile):
    return runner.a20.chat_completion_kwargs(
        model=profile.judge_model,
        messages=[
            {
                "role": "user",
                "content": runner.a20.evaluation.JUDGE_PROMPT.format(
                    query=row["question"], expected=row["ground_truth"], retrieved=row["predicted"]
                ),
            }
        ],
        max_output_tokens=runner.a20.JUDGE_TOKENS,
        json_mode=True,
        temperature=0.1,
    )


def replay_judge(row, profile, response=None):
    def create(**request):
        require(response is not None, "Automatic refusal unexpectedly invoked the Judge")
        require(request == judge_request(row, profile), "Judge replay request parameters changed")
        return ChatCompletion.model_validate(response)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = runner.a20.fixed_judge(
        row["question"], row["ground_truth"], row["predicted"], client, profile.judge_model
    )
    require(result["judge_status"] == "ok", "Saved Judge response does not parse successfully")
    return result


def frozen_grade_bank(anchors, previous, additional):
    bank = {}
    for rows in (anchors, previous):
        for row in rows:
            key = content_hash(
                [row["question_id"], row["question"], row["ground_truth"], row["predicted"]]
            )
            bank.setdefault(
                key, {field: row[field] for field in runner.a20.SCORE_FIELDS if field != "f1"}
            )
    for key, value in additional.items():
        bank.setdefault(key, value)
    return bank


def call_value(output, identity_sha, stage, qid, request):
    key = content_hash([stage, qid, request])
    value = runner.a20.a19.checked_checkpoint(
        output / "call_checkpoints" / f"{key}.json", identity_sha, key
    )
    require(value is not None and value["status"] == "ok", "Missing successful call checkpoint")
    require(
        value["request"] == request and value["request_sha256"] == content_hash(request),
        "Call checkpoint request differs",
    )
    require(value["metadata"] == {"stage": stage, "question_id": qid}, "Call metadata differs")
    return key, value


def verify_answer(output, identity_sha, row, prepared, profile, reused):
    qid = row["question_id"]
    request = prepared["request"]
    key = content_hash([qid, request])
    answer = runner.a20.a19.checked_checkpoint(
        output / "answer_checkpoints" / f"{key}.json", identity_sha, key
    )
    require(
        answer is not None and answer["answer"] == row["predicted"],
        "Answer checkpoint differs from the final answer",
    )
    for field, value in answer.items():
        if field != "answer":
            require(row["answer_diagnostics"].get(field) == value, "Answer provenance differs")
    require(answer["request_sha256"] == content_hash(request), "Answer prompt hash differs")
    if answer["answer_origin"] == "historical_seed_exact_request":
        require(qid in reused and answer == reused[qid], "Unverified historical seed answer")
        return key, None, None
    require(answer["answer_origin"] == "new_reader", "Unknown answer origin")
    call_key, call = call_value(output, identity_sha, "neighbor_reader", qid, request)
    response = ChatCompletion.model_validate(call["response"])
    decoded = runner.representation.decode_response(response, request, profile)
    require(
        clean_answer(decoded["answer"]) == row["predicted"], "Reader response and answer differ"
    )
    require(answer["response_model"] == response.model, "Reader deployment differs")
    require(answer["usage"] == call["response"].get("usage"), "Reader token usage differs")
    return key, call_key, call


def verify_grade(output, identity_sha, row, profile, bank):
    qid = row["question_id"]
    key = content_hash([qid, row["question"], row["ground_truth"], row["predicted"]])
    origin = row["judge_reuse_source"]
    if key in bank:
        require(origin == "exact_frozen_answer", "Exact frozen answer was unnecessarily regraded")
        expected = bank[key]
        call_key, call = None, None
    else:
        require(origin in ("new_judge", "a20_shared", "automatic_refusal"), "Unknown Judge origin")
        expected = runner.a20.a19.checked_checkpoint(
            output / "judge_cache" / f"{key}.json", identity_sha, key
        )
        require(expected is not None, "Missing successful Judge cache")
        if not str(row["ground_truth"]).strip() and runner.a20.evaluation._is_refusal(
            row["predicted"]
        ):
            require(
                origin in ("automatic_refusal", "a20_shared"),
                "Automatic refusal incorrectly claims a new Judge call",
            )
            require(expected == replay_judge(row, profile), "Automatic refusal grade changed")
            call_key, call = None, None
        else:
            require(
                origin != "automatic_refusal",
                "Ordinary answer incorrectly claims an automatic grade",
            )
            request = judge_request(row, profile)
            call_key, call = call_value(
                output,
                identity_sha,
                "neighbor_judge",
                content_hash([qid, row["predicted"]]),
                request,
            )
            require(call["response"]["model"].startswith("gpt-5.2"), "Judge response model changed")
            require(
                expected == replay_judge(row, profile, call["response"]),
                "Judge response differs from its cached dimensions",
            )
    for field, value in expected.items():
        require(row.get(field) == value, f"Final Judge score differs: {field}")
    return key, call_key, call


def audit_trace_inventory(output, identity_sha, expected_calls):
    trace_counts, response_models = Counter(), Counter()
    successful, all_hashes = Counter(), set()
    expected_requests = {
        (
            value["metadata"]["stage"],
            value["metadata"]["question_id"],
            content_hash(value["request"]),
        )
        for value in expected_calls.values()
    }
    for path in (output / "call_traces").glob("*.json"):
        value = runner.a20.a19.read(path)
        meta, request = value["metadata"], value["request"]
        request_sha = content_hash(request)
        require(value["request_sha256"] == request_sha, "Trace request hash changed")
        require(
            (meta["stage"], meta["question_id"], request_sha) in expected_requests,
            "Trace does not belong to an expected final request",
        )
        require(value["status"] in ("ok", "error"), "Unknown trace status")
        trace_counts[f"{meta['stage']}:{value['status']}"] += 1
        digest = content_hash(value)
        all_hashes.add(digest)
        if "response" in value:
            response_models[value["response"]["model"]] += 1
        if value["status"] == "ok":
            successful[digest] += 1
    checkpoint_keys = set()
    for path in (output / "call_checkpoints").glob("*.json"):
        key = path.stem
        value = runner.a20.a19.checked_checkpoint(path, identity_sha, key)
        require(
            key
            == content_hash(
                [value["metadata"]["stage"], value["metadata"]["question_id"], value["request"]]
            ),
            "Call checkpoint storage key changed",
        )
        require(content_hash(value) in all_hashes, "Call checkpoint lacks its original trace")
        require(
            key in expected_calls and value == expected_calls[key],
            "Completed call checkpoint is not bound to the final answer or score",
        )
        checkpoint_keys.add(key)
    require(checkpoint_keys == expected_calls.keys(), "Missing or extra completed call checkpoints")
    for value in expected_calls.values():
        require(successful[content_hash(value)] >= 1, "Consumed response lacks a successful trace")
    return {
        "recorded_completion_calls": dict(trace_counts),
        "unique_consumed_calls": len(expected_calls),
        "extra_successful_trace_records": sum(successful.values()) - len(expected_calls),
        "response_models": dict(response_models),
        "counter_scope": "Recorded SDK completion invocations; transport retries inside the SDK "
        "may not produce separate trace files.",
    }


def audit(output, data_file, navigation_file):
    a19 = runner.a20.a19
    manifest_path = output / "manifest.json"
    manifest = a19.read(manifest_path)
    require(manifest["status"] == "complete", "Neighbor-budget experiment is not complete")
    manifest_sha = a19.sha(manifest_path)
    identity = manifest["identity"]
    require(identity["experiment"] == "neighbor_budget_ablation", "Wrong experiment type")
    require(identity["policy"] == policy_manifest(), "Frozen neighbor-budget policy changed")
    require(
        set(identity["code_sha256"]) == set(runner.DEPENDENCIES),
        "Frozen runtime dependency inventory differs",
    )
    for relative, digest in identity["code_sha256"].items():
        require(
            a19.sha(output / "runtime_code" / relative) == digest,
            f"Frozen runtime changed: {relative}",
        )
        require(a19.sha(runner.ROOT / relative) == digest, f"Current runtime changed: {relative}")
    args = runner.parse_args(
        [
            "--source-dir",
            identity["source"]["source_dir"],
            "--output-dir",
            str(output),
            "--data-file",
            str(data_file),
            "--replay-navigation",
            str(navigation_file),
            "--seed-source-dir",
            identity["source"]
            .get("seed_reuse", {})
            .get(
                "source_dir", str(runner.ROOT / "data/mechanism_ablation_20260915/representation")
            ),
        ]
    )
    (
        anchors,
        previous,
        expected,
        profile,
        provenance,
        prepared,
        reused,
        extra_grades,
        tokenizer,
        plan,
    ) = runner.prepare(args)
    require(
        [row["question_id"] for row in anchors] == identity["selection"],
        "Audit requires the complete frozen dataset inventory",
    )
    require(provenance == identity["source"], "Frozen source or prepared evidence hashes differ")
    require(tokenizer == identity["tokenizer"], "Tokenizer version/vocabulary/rules changed")
    equivalent(plan, identity["plan"], "Budget plan")
    require(
        identity["profile"] == json.loads(json.dumps(profile.public_dict())),
        "Reader profile changed",
    )
    require(
        identity["judge"]["prompt_sha256"] == content_hash(runner.a20.evaluation.JUDGE_PROMPT)
        and identity["judge"]["max_output_tokens"] == 512,
        "Judge protocol changed",
    )
    require(
        identity["roles"]["reader"]["model"] == profile.reader_model
        and identity["roles"]["evaluator"]["model"] == profile.judge_model,
        "Runtime model role changed",
    )
    evidence_plan = {
        qid: {arm: value["diagnostics"] for arm, value in pair.items()}
        for qid, pair in prepared.items()
    }
    require(
        evidence_plan == a19.read(output / "evidence_plan.json"), "Saved evidence selection differs"
    )
    navigation = a19.read(navigation_file)["questions"]
    systems = raw_catalog(data_file, profile)
    for anchor in anchors:
        qid = anchor["question_id"]
        verify_source_pair(systems[anchor["sample_id"]], navigation[qid], prepared[qid])
    identity_sha = content_hash(identity)
    bank = frozen_grade_bank(anchors, previous, extra_grades)
    consumed_calls, answers, grades = {}, set(), set()
    origins, summaries = Counter(), {}
    verified_rows = 0
    comparable_ids = {
        qid for qid, pair in prepared.items() if pair[ARMS[0]]["diagnostics"]["comparable"]
    }
    baseline = {row["question_id"]: row for row in anchors}
    for arm in ARMS:
        payload = a19.read(output / arm / f"{arm}_results.json")
        require(payload["gateway_configuration"] == identity, "Output experiment identity differs")
        require(
            payload["experiment_metadata"]
            == {
                "type": "common_supplement_budget_neighbor_ablation",
                "source": provenance,
                "arm": arm,
            },
            "Output experiment metadata differs",
        )
        rows = payload["results"]
        row_inventory(rows, anchors)
        for row in rows:
            qid = row["question_id"]
            checkpoint = a19.checked_checkpoint(
                output / arm / "result_checkpoints" / f"{content_hash(qid)}.json", identity_sha, qid
            )
            require(checkpoint == row, "Result JSON differs from its durable checkpoint")
            item = prepared[qid][arm]
            require(
                row["experiment_metadata"]
                == {
                    "type": "common_supplement_budget_neighbor_ablation",
                    "arm": arm,
                    "source": "same_frozen_five_seeds_and_exact_original_turns",
                    "comparable": item["diagnostics"]["comparable"],
                },
                "Per-question comparison metadata differs",
            )
            for field, value in item["diagnostics"].items():
                require(
                    row["answer_diagnostics"][field] == value,
                    f"Recorded selection differs: {field}",
                )
            answer_key, call_key, call = verify_answer(
                output, identity_sha, row, item, profile, reused
            )
            answers.add(answer_key)
            if call_key is not None:
                require(
                    call_key not in consumed_calls or consumed_calls[call_key] == call,
                    "Shared Reader request produced conflicting accepted responses",
                )
                consumed_calls[call_key] = call
            grade_key, call_key, call = verify_grade(output, identity_sha, row, profile, bank)
            grades.add(grade_key)
            if call_key is not None:
                consumed_calls[call_key] = call
            origins[row["judge_reuse_source"]] += 1
            verified_rows += 1
        full = a19.paired.summarize(rows, [expected[row["question_id"]] for row in anchors])
        equivalent(payload["summary"], full, f"{arm} full summary")
        comparable_rows = [row for row in rows if row["question_id"] in comparable_ids]
        subset = (
            a19.paired.summarize(comparable_rows, [expected[qid] for qid in comparable_ids])
            if comparable_ids
            else None
        )
        summaries[arm] = {
            "all_questions": full,
            "comparable_questions_only": subset,
            "answer_origins": dict(
                Counter(row["answer_diagnostics"]["answer_origin"] for row in rows)
            ),
        }
    equivalent(
        a19.read(output / "ablation_summary.json"),
        {"token_budget_audit": plan, "variants": summaries},
        "Combined summary",
    )
    require(
        {path.stem for path in (output / "answer_checkpoints").glob("*.json")} == answers,
        "Answer cache contains missing or unbound completed requests",
    )
    require(
        {path.stem for path in (output / "judge_cache").glob("*.json")}
        == {key for key in grades if key not in bank},
        "Judge cache contains missing or unbound completed grades",
    )
    traces = audit_trace_inventory(output, identity_sha, consumed_calls)
    require(
        manifest.get("physical_calls") == traces["recorded_completion_calls"],
        "Manifest call counter differs",
    )
    require(manifest.get("pending_rows") == 0, "Manifest still records unfinished rows")
    require(a19.sha(manifest_path) == manifest_sha, "Run changed while the audit was reading it")
    result = {
        "status": "verified",
        "experiment": "neighbor_budget_ablation",
        "n_questions": len(baseline),
        "verified_output_rows": verified_rows,
        "comparable_questions": len(comparable_ids),
        "arms": list(ARMS),
        "unique_answer_requests": len(answers),
        "unique_question_answer_grade_keys": len(grades),
        "score_origins": dict(origins),
        "token_budget_audit": plan,
        "tokenizer": tokenizer,
        "exact_five_seed_sessions_retained": True,
        "adjacent_and_nonadjacent_pools_disjoint": True,
        "original_complete_turns_and_coordinates_verified": True,
        "all_reader_requests_rebuilt_from_question_raw_sources_and_navigation": True,
        "selection_inputs_exclude_gold_categories_scores_and_previous_answers": True,
        "all_reader_responses_and_judge_reuse_verified": True,
        "same_supplemental_upper_bound_not_exact_token_equality": True,
        "manifest_sha256": manifest_sha,
        "audit_source_sha256": a19.sha(Path(__file__)),
        **traces,
    }
    atomic_write_json(output / "neighbor_budget_verification.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-file", type=Path, default=runner.ROOT / "data/locomo10.json")
    parser.add_argument(
        "--replay-navigation",
        type=Path,
        default=runner.ROOT / "data/a3_improvement_20260910/verified_navigation_replay.json",
    )
    args = parser.parse_args(argv)
    print(
        json.dumps(audit(args.output.resolve(), args.data_file, args.replay_navigation), indent=2)
    )


if __name__ == "__main__":
    main()
