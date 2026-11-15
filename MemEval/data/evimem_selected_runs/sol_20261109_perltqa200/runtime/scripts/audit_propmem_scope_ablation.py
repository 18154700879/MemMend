#!/usr/bin/env python3
"""Offline audit of P1 evidence-scope interventions and frozen control reuse."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import run_propmem_scope_ablation as runner

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem_premise import source_catalog
from agents_memory.propmem_premise_paths import P1, POLICIES, allowed_operations
from agents_memory.propmem_scope_ablation import FOCUS, RETRIEVED, evidence_system, review_scope

A20 = runner.a20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def call_key(variant, qid, call):
    return (
        variant,
        qid,
        call["prompt_sha256"],
        call["response_text"],
        call["finish_reason"],
        call["model"],
        content_hash(call.get("usage")),
    )


def read_reader_traces(directory, variant, anchors, profile, displayed_records):
    actual, request_models, response_models, stages = Counter(), Counter(), Counter(), Counter()
    inventory = []
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        request, response = trace["request"], trace["response"]
        qid = trace["metadata"]["question_id"]
        require(qid in anchors, "Reader trace contains an unselected question")
        wanted = A20.chat_completion_kwargs(
            model=profile.reader_model,
            messages=request["messages"],
            max_output_tokens=POLICIES[P1].review_policy.max_output_tokens,
            json_mode=True,
            temperature=profile.answer.temperature,
        )
        require(request == wanted, "Reader trace request parameters mismatch")
        prompt = request["messages"][0]["content"]
        require(len(request["messages"]) == 1, "Reader received unexpected messages")
        records = prompt.split("\n\nORIGINAL RECORDS\n", 1)[1].split(
            "\n\nFOCUSED ORIGINAL TURNS", 1
        )[0]
        require(records == displayed_records[qid], "Reader trace shows the wrong source records")
        if "\n\nINPUT\n" in prompt:
            stage = "proposal"
            runtime_input = json.loads(prompt.rsplit("\n\nINPUT\n", 1)[1])
        else:
            stage = "verification"
            runtime_input = json.loads(prompt.rsplit("\n\nCHANGE TO VERIFY\n", 1)[1])
        require(runtime_input["question"] == anchors[qid]["question"], "Reader question mismatch")
        require(
            not set(runtime_input)
            & {"ground_truth", "reference", "category", "judge", "f1", "question_id"},
            "Evaluation metadata leaked to Reader",
        )
        if variant != FOCUS and variant != P1:
            focus = prompt.split("\n\nFOCUSED ORIGINAL TURNS ", 1)[1].split("\n", 1)[1]
            require(json.loads(focus.split("\n\n", 1)[0]) == [], "Disabled focus was nonempty")
        choice = response["choices"][0]
        actual[
            call_key(
                variant,
                qid,
                {
                    "prompt_sha256": content_hash(prompt),
                    "response_text": choice["message"]["content"] or "",
                    "finish_reason": choice["finish_reason"],
                    "model": response["model"],
                    "usage": response.get("usage"),
                },
            )
        ] += 1
        request_models[request["model"]] += 1
        response_models[response["model"]] += 1
        stages[stage] += 1
        inventory.append({"path": str(path), "sha256": A20.a19.sha(path)})
    return actual, {
        "calls": sum(actual.values()),
        "request_models": dict(request_models),
        "response_models": dict(response_models),
        "stages": dict(stages),
        "trace_inventory_sha256": content_hash(inventory),
    }


def read_judge_traces(output, rows_by_answer, anchors, profile):
    successful, request_models, response_models = {}, Counter(), Counter()
    calls, invalid = 0, 0
    inventory = []
    for path in sorted((output / "judge_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        request, response = trace["request"], trace["response"]
        qid = trace["metadata"]["question_id"]
        answer_hash = trace["metadata"]["answer_sha256"]
        require(
            (qid, answer_hash) in rows_by_answer, "Judge trace answer absent from final outputs"
        )
        row = rows_by_answer[(qid, answer_hash)]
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
        require(request == wanted, "Judge trace differs from the frozen complete request")
        require(row["question"] == anchors[qid]["question"], "Judge question differs from source")
        require("temperature" not in request, "GPT-5.2 Judge received temperature")
        choice = response["choices"][0]
        value = None
        try:
            value = json.loads(choice["message"]["content"])
        except (ValueError, TypeError):
            pass
        if (
            choice["finish_reason"] == "stop"
            and isinstance(value, dict)
            and all(
                type(value.get(k)) is int and value[k] in (0, 1)
                for k in ("relevant", "complete", "accurate")
            )
            and isinstance(value.get("explanation"), str)
        ):
            key = content_hash([qid, row["question"], row["ground_truth"], row["predicted"]])
            score = {
                **{f"judge_{k}": value[k] for k in ("relevant", "complete", "accurate")},
                "judge_explanation": value["explanation"],
                "judge_status": "ok",
            }
            require(
                key not in successful or successful[key] == score,
                "Same exact answer was successfully rejudged with a different result",
            )
            successful[key] = score
        else:
            invalid += 1
        calls += 1
        request_models[request["model"]] += 1
        response_models[response["model"]] += 1
        inventory.append({"path": str(path.relative_to(output)), "sha256": A20.a19.sha(path)})
    return successful, {
        "calls": calls,
        "invalid_or_incomplete_response_attempts": invalid,
        "successful_exact_answers": len(successful),
        "request_models": dict(request_models),
        "response_models": dict(response_models),
        "trace_inventory_sha256": content_hash(inventory),
    }


def audit(output, *, data_file=None, p1_dir=None, a3_results=None):
    output = Path(output).resolve()
    manifest = A20.a19.read(output / "manifest.json")
    require(manifest["status"] == "complete", "Scope run has not completed")
    identity = manifest["identity"]
    require(identity["experiment"] == "p1_evidence_scope_ablation", "Wrong experiment identity")
    for relative, digest in identity["code_sha256"].items():
        require(
            A20.a19.sha(output / "runtime_code" / relative) == digest,
            f"Frozen runtime file changed: {relative}",
        )
        require(
            A20.a19.sha(runner.ROOT / relative) == digest,
            f"Current inherited file changed: {relative}",
        )
    argv = [
        "--source-dir",
        identity["source"]["source_dir"],
        "--output-dir",
        str(output),
        "--data-file",
        str(data_file or runner.ROOT / "data/locomo10.json"),
        "--p1-dir",
        str(p1_dir or runner.DEFAULT_P1),
        "--a3-results",
        str(a3_results or runner.DEFAULT_A3),
    ]
    args = runner.parse_args(argv)
    anchors, previous, expected, systems, profile, provenance = A20.prepare(args)
    require(provenance == identity["source"], "A19/A18 source provenance differs")
    selected = identity["selection"]
    require(len(selected) == len(set(selected)), "Duplicate selected questions")
    selected_set = set(selected)
    anchors = [row for row in anchors if row["question_id"] in selected_set]
    previous = [row for row in previous if row["question_id"] in selected_set]
    require(len(anchors) == len(selected), "Selection missing from source")
    controls, shortlist, historical_replays, control_provenance = runner.load_controls(
        args, anchors, previous, systems, profile, provenance
    )
    require(control_provenance == identity["controls"], "P1/A3 control provenance differs")
    source_control_manifest = A20.a19.read(args.p1_dir / "manifest.json")["identity"]
    require(source_control_manifest["profile"] == identity["profile"], "P1 profile differs")
    by_anchor = {row["question_id"]: row for row in anchors}
    by_previous = {row["question_id"]: row for row in previous}
    original_records = {
        qid: systems[row["sample_id"]]._serialize_raw_sessions(
            sorted(
                systems[row["sample_id"]].raw_sessions.values(),
                key=lambda session: (session.session_index, session.session_id),
            )
        )
        for qid, row in by_anchor.items()
    }
    historical_calls = Counter(
        call_key(P1, qid, call) for qid in selected for call in historical_replays[qid]["calls"]
    )
    historical_actual, historical_trace_report = read_reader_traces(
        args.p1_dir / P1 / "reader_traces", P1, by_anchor, profile, original_records
    )
    require(historical_actual == historical_calls, "Historical P1 traces differ from frozen calls")
    rows_by_answer, variants, new_reader_reports = {}, {}, {}
    replay_count = 0
    accepted_citations = 0
    rejected_outside_scope_proposals = 0
    comparison_reports = A20.a19.read(output / "ablation_summary.json")["variants"]
    for name, policy in identity["variants"].items():
        require(policy == runner.scope_manifest(name), f"Scope policy mismatch: {name}")
        payload = A20.a19.read(output / name / f"{name}_results.json")
        require(payload["gateway_configuration"] == identity, "Output identity mismatch")
        rows = payload["results"]
        require(
            len(rows) == len(selected) and {row["question_id"] for row in rows} == selected_set,
            "Output questions missing or duplicated",
        )
        report = A20.summarize(anchors, rows, expected)
        require(report == comparison_reports[name], f"Top-level summary mismatch: {name}")
        require(
            report == A20.a19.read(output / name / "comparison_summary.json"),
            f"Per-variant summary mismatch: {name}",
        )
        require(payload["summary"] == report["candidate"], "Output metric summary mismatch")
        require(
            A20.changes(anchors, rows) == A20.a19.read(output / name / "changed_cases.json"),
            "Changed cases differ from actual paired outputs",
        )
        actual_expected_calls, displayed = Counter(), {}
        for row in rows:
            qid = row["question_id"]
            anchor, parent = by_anchor[qid], by_previous[qid]
            diag = row["answer_diagnostics"]["quality_review"]
            require(not A20.needs_retry(row), f"Unfinished output: {name}/{qid}")
            for key in ("question", "sample_id", "ground_truth", "category"):
                require(row[key] == anchor[key], f"Input mismatch: {name}/{qid}/{key}")
            require(
                abs(row["f1"] - A20.evaluation.compute_f1(row["predicted"], row["ground_truth"]))
                < 1e-12,
                "Per-question F1 mismatch",
            )
            require(
                diag["allowed_operations"]
                == allowed_operations(
                    row["question"], anchor["predicted"], parent["predicted"], POLICIES[P1]
                ),
                "P1 routing changed",
            )
            answer, rebuilt = review_scope(
                systems[row["sample_id"]],
                row["question"],
                anchor["predicted"],
                parent["predicted"],
                runner.forbidden_client(),
                profile.reader_model,
                profile.answer,
                name,
                shortlist[qid],
                prior_calls=diag["calls"],
            )
            require(rebuilt["status"] != "request_error", "Offline replay attempted an API call")
            wanted_diag = {**rebuilt}
            historical = name == FOCUS and not identity["fresh_control"]
            if historical:
                wanted_diag["historical_calls_reused"] = True
                require(
                    row["experiment_origin"] == "frozen_control_exact_prompt_replay",
                    "Historical control mislabeled",
                )
                require(row["predicted"] == controls[qid]["predicted"], "Historical answer changed")
            else:
                require(row["experiment_origin"] == "new_model_run", "Fresh run mislabeled")
            require(
                row["predicted"] == answer and diag == wanted_diag,
                f"Rebuilt prompt/calls/decision mismatch: {name}/{qid}",
            )
            selected_system = evidence_system(systems[row["sample_id"]], name, shortlist[qid])
            sessions = sorted(
                selected_system.raw_sessions.values(),
                key=lambda session: (session.session_index, session.session_id),
            )
            records = selected_system._serialize_raw_sessions(sessions)
            displayed[qid] = records
            catalog = source_catalog(sessions)
            if diag["calls"]:
                require(
                    diag["evidence_sha256"] == content_hash(records),
                    "Diagnostic evidence differs from shown records",
                )
                require(
                    diag["session_ids"] == [session.session_id for session in sessions],
                    "Diagnostic source scope differs",
                )
            for field in ("proposal_validation", "verification_validation"):
                validation = diag.get(field) or {}
                for evidence in validation.get("evidence", []):
                    require(
                        evidence == catalog.get(evidence["source_id"]),
                        "Resolved evidence points outside displayed source records",
                    )
                    accepted_citations += 1
            for source_id in (diag.get("proposal") or {}).get("evidence_ids", []):
                if name == RETRIEVED and source_id not in catalog:
                    rejected_outside_scope_proposals += 1
                    require(
                        not (diag.get("proposal_validation") or {}).get("valid"),
                        "A removed or nonexistent citation passed proposal validation",
                    )
            if row["predicted"] != anchor["predicted"]:
                require(
                    row["predicted"] == "None" and diag["decision"] == "ABSTAIN",
                    "Scope review performed an operation beyond P1",
                )
                require(
                    diag["verification_validation"]["accept"],
                    "Scope review accepted an unverified change",
                )
            if not historical:
                for call in diag["calls"]:
                    actual_expected_calls[call_key(name, qid, call)] += 1
            rows_by_answer[(qid, content_hash(row["predicted"]))] = row
            replay_count += 1
        actual, trace_report = read_reader_traces(
            output / name / "reader_traces", name, by_anchor, profile, displayed
        )
        require(actual == actual_expected_calls, f"Fresh traces differ from saved calls: {name}")
        new_reader_reports[name] = trace_report
        variants[name] = rows
    successful_judges, judge_trace_report = read_judge_traces(
        output, rows_by_answer, by_anchor, profile
    )
    origins, automatic = Counter(), 0
    identity_sha = content_hash(identity)
    for name, rows in variants.items():
        for row in rows:
            qid = row["question_id"]
            origin = row["judge_reuse_source"]
            origins[origin] += 1
            exact = [
                ("a19", by_anchor[qid]),
                ("a18", by_previous[qid]),
                ("p1_frozen", controls[qid]),
            ]
            if origin in ("a19", "a18", "p1_frozen", "exact_frozen_control"):
                matching = [
                    (label, old) for label, old in exact if old["predicted"] == row["predicted"]
                ]
                require(bool(matching), "Exact grade reused for an unseen answer")
                if origin != "exact_frozen_control":
                    matching = [(label, old) for label, old in matching if label == origin]
                require(bool(matching), "Wrong grade reuse source label")
                old = matching[0][1]
                require(
                    all(row[k] == old[k] for k in A20.SCORE_FIELDS), "Frozen answer grade changed"
                )
            else:
                key = content_hash([qid, row["question"], row["ground_truth"], row["predicted"]])
                cached = A20.a19.checked_checkpoint(
                    output / "judge_cache" / f"{key}.json", identity_sha, key
                )
                require(
                    cached is not None and all(row[k] == v for k, v in cached.items()),
                    "New score differs from its successful answer cache",
                )
                if not str(row["ground_truth"]).strip() and A20.evaluation._is_refusal(
                    row["predicted"]
                ):
                    wanted = A20.fixed_judge(
                        row["question"],
                        row["ground_truth"],
                        row["predicted"],
                        runner.forbidden_client(),
                        profile.judge_model,
                    )
                    require(cached == wanted, "Automatic refusal grade changed")
                    automatic += 1
                else:
                    require(
                        cached == successful_judges.get(key),
                        "Judge cache lacks its exact successful request/response",
                    )
    result = {
        "status": "verified",
        "n_questions": len(selected),
        "n_variants": len(variants),
        "verified_output_rows": replay_count,
        "new_reader_calls": sum(v["calls"] for v in new_reader_reports.values()),
        "historical_reader_calls_reused": historical_trace_report["calls"]
        if FOCUS in variants and not identity["fresh_control"]
        else 0,
        "reader_traces_by_variant": new_reader_reports,
        "historical_p1_trace_verification": historical_trace_report,
        "new_judge_calls": judge_trace_report["calls"],
        "judge_traces": judge_trace_report,
        "grade_origins": dict(origins),
        "automatic_refusal_outputs": automatic,
        "resolved_citations_checked_within_displayed_records": accepted_citations,
        "rejected_unavailable_retrieved_scope_proposal_citations": rejected_outside_scope_proposals,
        "frozen_code_and_input_hashes_match": True,
        "all_calls_prompts_responses_decisions_rebuilt_without_api": True,
        "scope_intervention_changes_only_records_and_focus": True,
        "f1_recomputed_and_exact_answer_scores_preserved": True,
        "control_uses_historical_sampling_not_a_new_repeat": not identity["fresh_control"],
        "historical_calls_in_control_summary_are_not_new_api_usage": True,
        "auditor_sha256": A20.a19.sha(Path(__file__)),
    }
    atomic_write_json(output / "audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-file", type=Path)
    parser.add_argument("--p1-dir", type=Path)
    parser.add_argument("--a3-results", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(
                args.output,
                data_file=args.data_file,
                p1_dir=args.p1_dir,
                a3_results=args.a3_results,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
