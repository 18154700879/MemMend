#!/usr/bin/env python3
"""Audit cascade sources, reconstructed stages, physical requests and exact grades."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import run_propmem_stage_cascade as runner

from agents_memory.checkpoint import atomic_write_json, content_hash

A20 = runner.a20
require = runner.require


def reader_traces(directory, stage, profile, selected, variant):
    actual, inventory = Counter(), []
    response_models = Counter()
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        request, response, meta = trace["request"], trace["response"], trace["metadata"]
        require(
            meta["question_id"] in selected
            and meta["variant"] == variant
            and meta["phase"] == f"cascade_{stage}",
            "Trace belongs to another stage/question",
        )
        wanted = A20.chat_completion_kwargs(
            model=profile.reader_model,
            messages=request["messages"],
            max_output_tokens=(
                runner.DEFAULT_POLICY.max_output_tokens
                if stage == "a19"
                else runner.POLICIES[runner.P1].review_policy.max_output_tokens
            ),
            json_mode=True,
            temperature=profile.answer.temperature,
        )
        require(
            request == wanted and len(request["messages"]) == 1,
            "Reader request configuration changed",
        )
        choice = response["choices"][0]
        response_models[response["model"]] += 1
        actual[
            runner.call_key(
                meta["question_id"],
                {
                    "prompt_sha256": content_hash(request["messages"][0]["content"]),
                    "response_text": choice["message"]["content"] or "",
                    "finish_reason": choice["finish_reason"],
                    "model": response["model"],
                    "usage": response.get("usage"),
                },
            )
        ] += 1
        inventory.append({"path": str(path.relative_to(directory)), "sha256": A20.a19.sha(path)})
    return actual, {
        "calls": sum(actual.values()),
        "inventory_sha256": content_hash(inventory),
        "response_models": dict(response_models),
    }


def judge_traces(output, rows, profile):
    scores, inventory, invalid = {}, [], 0
    response_models = Counter()
    for path in sorted((output / "judge_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        meta, request, response = trace["metadata"], trace["request"], trace["response"]
        response_models[response["model"]] += 1
        key = (meta["question_id"], meta["answer_sha256"])
        require(key in rows, "Judge trace does not refer to an actual final answer")
        row = rows[key]
        wanted = A20.chat_completion_kwargs(
            model=profile.judge_model,
            messages=[
                {
                    "role": "user",
                    "content": A20.evaluation.JUDGE_PROMPT.format(
                        query=row["question"],
                        expected=row["ground_truth"],
                        retrieved=row["predicted"],
                    ),
                }
            ],
            max_output_tokens=512,
            json_mode=True,
            temperature=0.1,
        )
        require(request == wanted, "Judge request changed")
        choice = response["choices"][0]
        try:
            value = json.loads(choice["message"]["content"])
        except (ValueError, TypeError):
            value = None
        if (
            choice["finish_reason"] == "stop"
            and isinstance(value, dict)
            and all(
                type(value.get(k)) is int and value[k] in (0, 1)
                for k in ("relevant", "complete", "accurate")
            )
            and isinstance(value.get("explanation"), str)
        ):
            score = {
                **{f"judge_{k}": value[k] for k in ("relevant", "complete", "accurate")},
                "judge_status": "ok",
                "judge_explanation": value["explanation"],
            }
            require(key not in scores, "An exact answer was successfully judged more than once")
            scores[key] = score
        else:
            invalid += 1
        inventory.append({"path": str(path.relative_to(output)), "sha256": A20.a19.sha(path)})
    return scores, {
        "calls": len(inventory),
        "unsuccessful_response_attempts": invalid,
        "inventory_sha256": content_hash(inventory),
        "response_models": dict(response_models),
    }


def audit(output):
    output = Path(output).resolve()
    manifest = A20.a19.read(output / "manifest.json")
    require(manifest["status"] == "complete", "Cascade experiment is not complete")
    identity = manifest["identity"]
    require(identity["experiment"] == "propmem_stage_cascade", "Wrong experiment")
    require(
        identity["a19_policy"] == json.loads(json.dumps(runner.DEFAULT_POLICY.__dict__)),
        "A19 policy changed",
    )
    require(
        identity["p1_policy"]
        == json.loads(json.dumps(runner.policy_manifest(runner.POLICIES[runner.P1]))),
        "P1 policy changed",
    )
    require(
        identity["judge"]["max_output_tokens"] == 512
        and identity["judge"]["prompt_sha256"] == content_hash(A20.evaluation.JUDGE_PROMPT),
        "Judge policy changed",
    )
    require(
        set(identity["code_sha256"]) == set(runner.DEPENDENCIES), "Dependency inventory changed"
    )
    for relative, digest in identity["code_sha256"].items():
        require(
            A20.a19.sha(output / "runtime_code" / relative) == digest, "Runtime snapshot changed"
        )
        require(A20.a19.sha(runner.ROOT / relative) == digest, "Inherited source changed")
    argv = [
        "--source-dir",
        identity["source"]["source_dir"],
        "--p1-dir",
        identity["p1_dir"],
        "--a3-results",
        identity["controls"]["initial"]["a3_a19_p1"]["path"],
        "--a16-results",
        identity["controls"]["initial"]["a16_a19_p1"]["path"],
        "--data-file",
        identity["data_file"],
        "--variants",
        *identity["variants"],
    ]
    args = runner.parse_args(argv)
    context = runner.prepare(args)
    require(context["source"] == identity["source"], "Historical source identity changed")
    require(
        json.loads(json.dumps(context["profile"].public_dict())) == identity["profile"],
        "Model profile changed",
    )
    # Verify full source files first, then audit exactly the stored selection.
    selected = identity["selection"]
    require(
        len(selected) == len(set(selected)) and set(selected) <= set(context["expected"]),
        "Invalid selection",
    )
    if len(selected) != len(context["anchors"]):
        # Source controls contain selection-dependent replay counts, but their
        # file hashes and full trace inventories are independently checked.
        full_controls = context["controls"]
        for key in ("p1", "a19"):
            for field in (
                "source_dir",
                "manifest_sha256",
                "results_sha256",
                "trace_inventory_sha256",
                "reader_trace_inventory_sha256",
                "request_and_response_traces_verified",
                "traces",
            ):
                if field in identity["controls"][key]:
                    require(
                        full_controls[key][field] == identity["controls"][key][field],
                        "Source traces changed",
                    )
    else:
        require(context["controls"] == identity["controls"], "Control provenance changed")
    anchors = [context["a19"][qid] for qid in selected]
    id_sha = content_hash(identity)

    def no_grade(*args):
        raise AssertionError("Audit attempted a new grade")

    cache = runner.ExactGradeCache(output, id_sha, no_grade, runner.grade_controls(context))
    reports = A20.a19.read(output / "ablation_summary.json")["variants"]
    all_rows, actual_rows, trace_reports = {}, [], {}
    for name, policy in identity["variants"].items():
        require(
            policy
            == {
                "initial": runner.INITIAL[name],
                "pipeline": ["a19", "p1"],
                "previous": runner.INITIAL[name],
            },
            "Cascade policy changed",
        )
        payload = A20.a19.read(output / name / f"{name}_results.json")
        rows = payload["results"]
        require(payload["gateway_configuration"] == identity, "Result identity differs")
        require(
            len(rows) == len(selected) and [r["question_id"] for r in rows] == selected,
            "Missing, duplicate or reordered result questions",
        )
        report = runner.summarize(anchors, rows, context["expected"])
        require(
            report == reports[name] == A20.a19.read(output / name / "comparison_summary.json"),
            "Summary is not reproducible",
        )
        require(payload["summary"] == report["candidate"], "Result metrics differ")
        require(
            A20.changes(anchors, rows) == A20.a19.read(output / name / "changed_cases.json"),
            "Changed cases differ",
        )
        expected_calls = {stage: Counter() for stage in ("a19", "p1")}
        for row in rows:
            qid = row["question_id"]
            initial = context["initial"][name][qid]
            require(
                all(
                    row[k] == initial[k]
                    for k in ("question", "sample_id", "ground_truth", "category")
                ),
                "Question/reference/category changed",
            )
            require(not runner.needs_retry(row), "Incomplete cascade")
            require(
                row["experiment_origin"] == "frozen_initial_answer_recomputed_cascade",
                "Wrong cascade provenance",
            )
            require(
                row["judge_reused"]
                == (
                    row["judge_reuse_source"].startswith("frozen:")
                    or row["judge_reuse_source"] == "a20_shared"
                ),
                "Judge reuse flag differs",
            )
            require(
                abs(row["f1"] - A20.evaluation.compute_f1(row["predicted"], row["ground_truth"]))
                < 1e-12,
                "Saved F1 differs from evaluator",
            )
            stem = hashlib.sha256(qid.encode()).hexdigest()
            require(
                A20.a19.checked_checkpoint(
                    output / name / "result_checkpoints" / f"{stem}.json", id_sha, qid
                )
                == row,
                "Result checkpoint differs",
            )
            stages = row["answer_diagnostics"]["stage_cascade"]
            require(
                stages["variant"] == name
                and stages["initial_answer_sha256"] == content_hash(initial["predicted"])
                and stages["previous_answer_sha256"] == content_hash(initial["predicted"]),
                "Wrong initial/previous answer",
            )
            candidate = initial["predicted"]
            system = context["systems"][initial["sample_id"]]
            for stage in ("a19", "p1"):
                result = stages[stage]
                require(
                    result["input_sha256"]
                    == runner.input_hash(stage, initial, candidate, system, context["profile"]),
                    "Stage consumed an incorrect upstream answer",
                )
                require(
                    A20.a19.checked_checkpoint(
                        output / name / "stage_checkpoints" / stage / f"{stem}.json", id_sha, qid
                    )
                    == result,
                    "Stage checkpoint differs",
                )
                if result["origin"] == "historical_exact_request_replay":
                    replay = runner.exact_replay(
                        stage, initial, candidate, system, context["profile"], context[stage][qid]
                    )
                    require(
                        replay == result,
                        "Historical reuse does not reconstruct the same request and output",
                    )
                else:
                    require(
                        result["origin"] == "new_generation"
                        and not result["reused_calls"]
                        and result["source_control"] is None,
                        "Unknown execution origin",
                    )
                    calls = (
                        A20.a19.checked_checkpoint(
                            output / name / "stage_calls" / stage / f"{stem}.json", id_sha, qid
                        )
                        or []
                    )
                    require(calls == result["new_calls"], "New call checkpoint differs")
                    answer, diag = runner.invoke(
                        stage,
                        initial,
                        candidate,
                        system,
                        context["profile"],
                        runner.mechanism.no_api_client(),
                        calls,
                    )
                    require(
                        answer == result["answer"] and diag == result["diagnostics"],
                        "Stage replay changed its decision",
                    )
                    require(
                        len(runner.stage_calls(stage, diag)) == len(calls), "Unused saved calls"
                    )
                    expected_calls[stage].update(runner.call_key(qid, c) for c in calls)
                field = "premise_guard" if stage == "a19" else "quality_review"
                require(
                    row["answer_diagnostics"][field] == result["diagnostics"],
                    "Diagnostic aliases differ",
                )
                candidate = result["answer"]
            require(candidate == row["predicted"], "Final answer did not come from this cascade")
            key = (qid, content_hash(row["predicted"]))
            all_rows[key] = row
            actual_rows.append(row)
        trace_reports[name] = {}
        for stage in ("a19", "p1"):
            actual, trace_report = reader_traces(
                output / name / "reader_traces" / stage,
                stage,
                context["profile"],
                set(selected),
                name,
            )
            require(
                actual == expected_calls[stage], "Physical Reader traces differ from stage calls"
            )
            trace_reports[name][stage] = trace_report
    new_grades, grade_report = judge_traces(output, all_rows, context["profile"])
    for row in actual_rows:
        key = content_hash(
            [row["question_id"], row["question"], row["ground_truth"], row["predicted"]]
        )
        saved_score = {k: row[k] for k in A20.SCORE_FIELDS if k != "f1"}
        require(
            all(type(row[k]) is int and row[k] in (0, 1) for k in A20.a19.paired.JUDGE_KEYS),
            "Nonbinary Judge score",
        )
        if key in cache.exact:
            score, origin = cache.exact[key]
            require(
                row["judge_reuse_source"] == origin and score == saved_score,
                "Frozen exact grade differs",
            )
        else:
            stored = A20.a19.checked_checkpoint(output / "judge_cache" / f"{key}.json", id_sha, key)
            require(stored == saved_score, "Shared grade checkpoint differs")
            if not str(row["ground_truth"]).strip() and A20.evaluation._is_refusal(
                row["predicted"]
            ):
                score = A20.fixed_judge(
                    row["question"],
                    row["ground_truth"],
                    row["predicted"],
                    runner.mechanism.no_api_client(),
                    context["profile"].judge_model,
                )
                require(score == saved_score, "Automatic refusal score changed")
                require(
                    row["judge_reuse_source"] in ("automatic_refusal", "a20_shared"),
                    "Incorrect automatic grade origin",
                )
            else:
                require(
                    new_grades.get((row["question_id"], content_hash(row["predicted"])))
                    == saved_score,
                    "New grade has no matching successful Judge response",
                )
                require(
                    row["judge_reuse_source"] in ("new_judge", "a20_shared"),
                    "Incorrect new grade origin",
                )
    return {
        "status": "passed",
        "questions_per_variant": len(selected),
        "output_rows": len(actual_rows),
        "identity_sha256": id_sha,
        "reader": trace_reports,
        "judge": grade_report,
        "source_hashes_stage_requests_and_exact_grades_verified": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=runner.DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = audit(args.output)
    atomic_write_json(args.output / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
