#!/usr/bin/env python3
"""Audit mechanism interventions, frozen proposal reuse, scores and new calls."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import run_propmem_mechanism_ablation as runner

from agents_memory.checkpoint import atomic_write_json, content_hash


def audit(output, data_file):
    a20 = runner.a20
    manifest = a20.a19.read(output / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Mechanism experiment is not complete")
    identity = manifest["identity"]
    if identity["experiment"] != "a20_mechanism_interventions":
        raise ValueError("Wrong experiment")
    for relative, sha in identity["code_sha256"].items():
        if a20.a19.sha(output / "runtime_code" / relative) != sha:
            raise ValueError(f"Frozen runtime changed: {relative}")
        if a20.a19.sha(runner.ROOT / relative) != sha:
            raise ValueError(f"Current runtime changed: {relative}")
    args = runner.parse_args(
        [
            "--source-dir",
            identity["source"]["source_dir"],
            "--p1-source-dir",
            identity["frozen_p1_source"]["source_dir"],
            "--output-dir",
            str(output),
            "--data-file",
            str(data_file),
        ]
    )
    anchors, parents, expected, systems, profile, provenance = a20.prepare(args)
    selected = set(identity["selection"])
    anchors = [r for r in anchors if r["question_id"] in selected]
    parents = [r for r in parents if r["question_id"] in selected]
    if len(anchors) != len(selected):
        raise ValueError("Selected source inventory mismatch")
    p1, replayed, frozen, verification = runner.read_frozen_p1(
        args.p1_source_dir, anchors, parents, systems, profile, provenance
    )
    if frozen != identity["frozen_p1_source"]:
        raise ValueError("Frozen P1 provenance mismatch")
    if a20.a19.read(output / "frozen_input_verification.json") != verification:
        raise ValueError("Saved frozen input verification differs")
    by_anchor = {r["question_id"]: r for r in anchors}
    by_parent = {r["question_id"]: r for r in parents}
    expected_calls, new_calls, score_origins = Counter(), Counter(), Counter()
    verified_rows = 0
    for name in identity["policies"]:
        payload = a20.a19.read(output / name / f"{name}_results.json")
        if payload["gateway_configuration"] != identity:
            raise ValueError("Result identity mismatch")
        rows = payload["results"]
        if len(rows) != len(selected) or {r["question_id"] for r in rows} != selected:
            raise ValueError("Missing or duplicate output questions")
        if payload["summary"] != a20.a19.paired.summarize(
            rows, [expected[r["question_id"]] for r in anchors]
        ):
            raise ValueError("Output summary mismatch")
        for row in rows:
            qid = row["question_id"]
            anchor, parent = by_anchor[qid], by_parent[qid]
            diag = row["answer_diagnostics"]["quality_review"]
            if a20.needs_retry(row):
                raise ValueError("Unfinished question")
            for key in ("question", "ground_truth", "category", "sample_id"):
                if row[key] != anchor[key]:
                    raise ValueError("Question/reference mismatch")
            if (
                abs(row["f1"] - a20.evaluation.compute_f1(row["predicted"], row["ground_truth"]))
                > 1e-12
            ):
                raise ValueError("F1 mismatch")
            origin = row["judge_reuse_source"]
            score_origins[origin] += 1
            if origin in ("a19", "a18", "p1"):
                old = {"a19": anchor, "a18": parent, "p1": p1[qid]}[origin]
                if row["predicted"] != old["predicted"] or any(
                    row[k] != old[k] for k in a20.SCORE_FIELDS
                ):
                    raise ValueError("Reused grade does not match the exact historical answer")
            else:
                key = content_hash([qid, row["question"], row["ground_truth"], row["predicted"]])
                saved = a20.a19.checked_checkpoint(
                    output / "judge_cache" / f"{key}.json", content_hash(identity), key
                )
                if saved is None or any(row[k] != v for k, v in saved.items()):
                    raise ValueError("New grade does not match its successful shared cache")
            if name == runner.NO_VERIFIER:
                answer, wanted = runner.frozen_no_verifier(anchor, replayed[qid])
                if row["predicted"] != answer or diag != wanted or diag["calls"]:
                    raise ValueError("Frozen proposal intervention differs from its fixed policy")
            elif name == runner.DIRECT:
                if anchor["predicted"] == parent["predicted"]:
                    answer, wanted = runner.reused_direct(replayed[qid])
                    if row["predicted"] != answer or diag != wanted:
                        raise ValueError("A18 direct reuse differs from rebuilt matching requests")
                else:
                    runner.replay_p1(parent, parent, systems[row["sample_id"]], profile, row)
            else:
                raise ValueError("Unknown intervention")
            for call in diag["calls"]:
                expected_calls[
                    (
                        name,
                        qid,
                        call["prompt_sha256"],
                        call["response_text"],
                        call["finish_reason"],
                        call["model"],
                    )
                ] += 1
            verified_rows += 1
        for path in (output / name / "reader_traces").glob("*.json.gz"):
            with gzip.open(path, "rt") as handle:
                trace = json.load(handle)
            req, response = trace["request"], trace["response"]
            wanted = a20.chat_completion_kwargs(
                model=profile.reader_model,
                messages=req["messages"],
                max_output_tokens=runner.POLICIES[runner.P1].review_policy.max_output_tokens,
                json_mode=True,
                temperature=profile.answer.temperature,
            )
            if req != wanted:
                raise ValueError("Reader request parameters mismatch")
            choice = response["choices"][0]
            new_calls[
                (
                    name,
                    trace["metadata"]["question_id"],
                    content_hash(req["messages"][0]["content"]),
                    choice["message"]["content"] or "",
                    choice["finish_reason"],
                    response["model"],
                )
            ] += 1
    if new_calls != expected_calls:
        raise ValueError("New Reader traces differ from completed per-question calls")
    judge_calls, judge_models = 0, Counter()
    for path in (output / "judge_traces").glob("*.json.gz"):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        req = trace["request"]
        if (
            req["model"] != profile.judge_model
            or req["max_completion_tokens"] != 512
            or "temperature" in req
            or req["response_format"] != {"type": "json_object"}
        ):
            raise ValueError("Judge request parameters mismatch")
        judge_calls += 1
        judge_models[trace["response"]["model"]] += 1
    result = {
        "status": "verified",
        "n_questions": len(selected),
        "variants": list(identity["policies"]),
        "verified_output_rows": verified_rows,
        "new_reader_calls": sum(new_calls.values()),
        "new_judge_calls": judge_calls,
        "judge_response_models": dict(judge_models),
        "score_origins": dict(score_origins),
        "frozen_source_and_runtime_hashes_match": True,
        "all_reused_prompts_rebuilt_and_verified": True,
        "frozen_proposals_not_regenerated": True,
        "tokens_used_for_selection": False,
    }
    atomic_write_json(output / "trace_verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-file", type=Path, default=runner.ROOT / "data/locomo10.json")
    args = parser.parse_args()
    print(json.dumps(audit(args.output.resolve(), args.data_file), indent=2))


if __name__ == "__main__":
    main()
