#!/usr/bin/env python3
"""Verify completed A20 scores, component composition, sources and captured requests."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import run_propmem_a20_reuse as a20

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem_premise_paths import POLICIES as PATH_POLICIES
from agents_memory.propmem_premise_paths import allowed_operations as path_operations
from agents_memory.propmem_premise_paths import policy_manifest as path_manifest


def audit(output):
    manifest = a20.a19.read(output / "manifest.json")
    assert manifest["status"] == "complete", "Run is not complete"
    identity = manifest["identity"]
    for relative, expected_sha in identity["code_sha256"].items():
        assert a20.a19.sha(output / "runtime_code" / relative) == expected_sha
        assert a20.a19.sha(a20.ROOT / relative) == expected_sha
    source = Path(identity["source"]["source_dir"])
    assert a20.a19.sha(source / "manifest.json") == identity["source"]["manifest_sha256"]
    source_file = source / f"{a20.a19.A19_NAME}_results.json"
    assert a20.a19.sha(source_file) == identity["source"]["results_sha256"]
    anchors = {row["question_id"]: row for row in a20.a19.read(source_file)["results"]}
    selected = set(identity["selection"])
    parents = {}
    path_run = identity["experiment"] == "a20_premise_path_ablation"
    if path_run:
        assert set(identity["policies"]) <= set(PATH_POLICIES)
        ancestor = identity["source"]["ancestor"]
        directory = Path(ancestor["source_dir"])
        assert a20.a19.sha(directory / "manifest.json") == ancestor["manifest_sha256"]
        parent_file = directory / f"{a20.a19.ANCHOR}_results.json"
        assert a20.a19.sha(parent_file) == ancestor["results_sha256"]
        parents = {row["question_id"]: row for row in a20.a19.read(parent_file)["results"]}
    variants = {}
    for name in identity["policies"]:
        if path_run:
            assert identity["policies"][name] == json.loads(
                json.dumps(path_manifest(PATH_POLICIES[name]))
            )
        payload = a20.a19.read(output / name / f"{name}_results.json")
        assert payload["gateway_configuration"] == identity
        rows = {row["question_id"]: row for row in payload["results"]}
        assert len(rows) == len(payload["results"]) and set(rows) == selected
        for qid, row in rows.items():
            assert not a20.needs_retry(row)
            assert row["question"] == anchors[qid]["question"]
            assert row["ground_truth"] == anchors[qid]["ground_truth"]
            assert (
                abs(row["f1"] - a20.evaluation.compute_f1(row["predicted"], row["ground_truth"]))
                < 1e-12
            )
            if row["predicted"] == anchors[qid]["predicted"]:
                assert all(row[key] == anchors[qid][key] for key in a20.SCORE_FIELDS)
            if path_run:
                policy = PATH_POLICIES[name]
                diag = row["answer_diagnostics"]["quality_review"]
                actions = path_operations(
                    row["question"], anchors[qid]["predicted"], parents[qid]["predicted"], policy
                )
                assert diag["variant"] == name and diag["allowed_operations"] == actions
                assert diag["path_ablation"]["enabled_operation"] == policy.operation
                assert diag["decision"] in ["KEEP", *actions]
                if not actions:
                    assert row["predicted"] == anchors[qid]["predicted"] and not diag["calls"]
                elif row["predicted"] != anchors[qid]["predicted"]:
                    assert diag["status"] == "accepted" and diag["decision"] == policy.operation
                    assert diag["verification_validation"]["valid"]
                    assert diag["verification_validation"]["accept"]
                    if policy.operation == "ABSTAIN":
                        assert row["predicted"] == "None"
                    else:
                        assert row["predicted"] == parents[qid]["predicted"]
                        assert all(row[key] == parents[qid][key] for key in a20.SCORE_FIELDS)
        expected = [anchors[qid] for qid in identity["selection"]]
        assert a20.a19.paired.summarize(list(rows.values()), expected) == payload["summary"]
        variants[name] = rows
    compositions = 0
    if set(a20.POLICIES) <= set(variants):
        for qid in selected:
            premise = variants[a20.PREMISE][qid]
            completion = variants[a20.COMPLETENESS][qid]
            combined = variants[a20.COMBINED][qid]
            pd = premise["answer_diagnostics"]["quality_review"]
            winner = (
                premise
                if pd["status"] == "accepted" and premise["predicted"] != anchors[qid]["predicted"]
                else completion
            )
            assert combined["predicted"] == winner["predicted"]
            assert all(combined[key] == winner[key] for key in a20.SCORE_FIELDS)
            compositions += 1
    request_models, response_models, stages = Counter(), Counter(), Counter()
    reader_calls = 0
    reader_variants = dict.fromkeys([a20.PREMISE, a20.COMPLETENESS, *variants])
    for name in reader_variants:
        if name == a20.COMBINED:
            continue
        traces = list((output / name / "reader_traces").glob("*.json.gz"))
        if name in variants:
            calls = [
                call
                for row in variants[name].values()
                for call in row["answer_diagnostics"]["quality_review"]["calls"]
            ]
            assert len(traces) == len(calls), "Duplicate or unaccounted successful Reader request"
            expected_calls = Counter(
                (call["prompt_sha256"], call["response_text"]) for call in calls
            )
        else:
            expected_calls = None
        actual_calls = Counter()
        for path in traces:
            with gzip.open(path, "rt") as handle:
                trace = json.load(handle)
            request, response = trace["request"], trace["response"]
            qid = trace["metadata"]["question_id"]
            assert qid in selected
            assert request["model"] == identity["profile"]["reader_model"]
            assert request["temperature"] == 0.1
            prompt = request["messages"][0]["content"]
            if "\n\nINPUT\n" in prompt:
                runtime_input = json.loads(prompt.rsplit("\n\nINPUT\n", 1)[1])
                stages["proposal"] += 1
            else:
                runtime_input = json.loads(prompt.rsplit("\n\nCHANGE TO VERIFY\n", 1)[1])
                stages["verification"] += 1
            assert not set(runtime_input) & {
                "ground_truth",
                "reference",
                "category",
                "judge",
                "f1",
                "question_id",
            }
            assert runtime_input["question"] == anchors[qid]["question"]
            if path_run:
                operation = PATH_POLICIES[name].operation
                assert (
                    request.get("max_completion_tokens", request.get("max_tokens"))
                    == identity["policies"][name]["max_output_tokens"]
                )
                if "enabled_operations" in runtime_input:
                    assert runtime_input["enabled_operations"] == [operation]
                else:
                    assert runtime_input["operation"] == operation
            if name in variants:
                original = prompt.split("\n\nORIGINAL RECORDS\n", 1)[1].split(
                    "\n\nFOCUSED ORIGINAL TURNS", 1
                )[0]
                assert (
                    content_hash(original)
                    == variants[name][qid]["answer_diagnostics"]["quality_review"][
                        "evidence_sha256"
                    ]
                )
            actual_calls[
                (content_hash(prompt), response["choices"][0]["message"]["content"] or "")
            ] += 1
            request_models[request["model"]] += 1
            response_models[response["model"]] += 1
            reader_calls += 1
        if expected_calls is not None:
            assert expected_calls == actual_calls
    judge_calls = 0
    for path in (output / "judge_traces").glob("*.json.gz"):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        request = trace["request"]
        assert request["model"] == identity["profile"]["judge_model"]
        assert request["max_completion_tokens"] == 512 and "temperature" not in request
        assert request["response_format"] == {"type": "json_object"}
        response_models[trace["response"]["model"]] += 1
        judge_calls += 1
    report = {
        "status": "verified",
        "n_questions": len(selected),
        "variants": list(variants),
        "frozen_code_and_source_hashes_match": True,
        "f1_recomputed_and_unchanged_answer_scores_preserved": True,
        "combined_answers_and_grades_match_fixed_component_priority": compositions,
        "path_ablation_rows_verified": len(selected) * len(variants) if path_run else 0,
        "reader_calls_match_saved_calls_without_duplicate_component_generation": reader_calls,
        "reader_stages": dict(stages),
        "actual_new_judge_calls": judge_calls,
        "request_reader_models": dict(request_models),
        "response_models": dict(response_models),
        "generation_input_has_no_reference_category_id_or_score": True,
        "tokens_used_for_selection": identity["selection_policy"]["tokens_in_selection"],
    }
    assert not report["tokens_used_for_selection"]
    atomic_write_json(output / "trace_verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for directory in args.run_dirs:
        print(json.dumps({"run_dir": str(directory), **audit(directory.resolve())}, indent=2))


if __name__ == "__main__":
    main()
