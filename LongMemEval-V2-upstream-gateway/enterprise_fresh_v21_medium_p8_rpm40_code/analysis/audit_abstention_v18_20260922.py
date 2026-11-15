#!/usr/bin/env python3
"""Independently audit a completed v18 run without network or model calls.

Rebuilds all jobs from frozen sources and the applied v17 baseline, checks
complete original task/AX text and image identities, current/new selection, score provenance and costs.
Routing counts are reconstructed, not assumed. Incomplete runs exit 2 and do
not create reports. Only separate analysis JSON/Markdown reports are written.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ANALYSIS = ROOT / "analysis"
DEFAULT_RUN = ROOT / "runs/abstention_v18_20260922"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v18_result_20260922"
METHOD = "abstention_complete_evidence_premise_check_v18"
PRIORITY = ["v17", "v13", "v11", "source", "v6", "v5"]

_spec = importlib.util.spec_from_file_location("_v18_audit_helpers", ANALYSIS / "audit_abstention_v14_20260921.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing v14 pure audit helpers")
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)
prior, common = helpers.prior, helpers.common
require, read, rows, digest, payload = common.require, common.read, common.rows, common.digest, common.payload


def reconstruct_context(run_dir, identity, stack):
    import run_abstention_v18 as runner
    for name in ("create_async_client", "load_credentials", "score_prediction"):
        stack.enter_context(patch.object(runner.engine, name, side_effect=common.AuditError(name + " forbidden in audit")))
    captured = []

    class Capture(runner.FrozenInput):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured.append(self)

    binding = identity["inputs"]["enterprise"]
    overlay = Path(binding["current_baseline"]["run_dir"]).resolve()
    helpers.shared_lock(stack, overlay)
    with patch.object(runner, "DEFAULT_OVERLAY", overlay), patch.object(runner.engine, "FrozenInput", Capture):
        with redirect_stdout(io.StringIO()):
            plan = runner.run(output_dir=run_dir, domains=("enterprise",), controls_per_domain=155,
                sources={"enterprise": Path(binding["source_run"])}, baselines={"enterprise": Path(binding["v11_run"])}, dry_run=True)
    require(len(captured) == 1 and plan["dry_run"] is True and plan["model_requests"] == 0
        and plan["run_fingerprint"] == payload(identity), "Offline runner reconstruction differs")
    require(captured[0].identity == binding, "Frozen input identity differs")
    return runner, captured[0]


def expected_cached_score(context, runner, qid, answer):
    """Independently reconstruct v17 priority before the frozen v13/v11 chain."""
    signature = runner.engine.judge_signature(context.args)
    settings = context.current_binding["reader_settings"]
    names = ("evaluator_model", "evaluator_reasoning_effort", "evaluator_max_completion_tokens", "evaluator_timeout_seconds")
    same = ({key: settings.get(key) for key in names} == {key: signature[key] for key in names}
        and context.current_binding["evaluator_base_url_sha256"] == payload(context.args.evaluator_base_url))
    if same:
        current = context.predictions[qid]
        if answer == current["answer"]:
            return current["score_bool"], "v17", context.current_root / "predictions.jsonl", context.current_files["predictions.jsonl"]
        cached = context.current_scores.get((qid, answer))
        if cached and cached[3] == payload(signature):
            return cached[0], "v17", cached[1], cached[2]
    previous = copy.copy(context)
    previous.predictions = context.v13_predictions
    return helpers.expected_cached_score(previous, runner, qid, answer)


def score_binding(row, kind, run_dir, qid, fingerprint, context, runner, expected_paths):
    answer, score = row[kind + "_answer"], row[kind + "_score"]
    if answer == row["baseline_answer"]:
        require(score == row["baseline_score"] and row[kind + "_score_origin"] == "v17_unchanged",
                "Unchanged current-v17 grade/origin differs")
        return
    output_hash = payload("\\boxed{" + answer + "}")
    path = run_dir / "score_checkpoints/enterprise" / qid / (output_hash + ".json")
    expected_paths.add(path)
    cached = read(path)
    require(cached["run_fingerprint"] == fingerprint and cached["domain"] == "enterprise"
        and cached["question_id"] == qid and cached["output_sha256"] == output_hash
        and cached["judge_sha256"] == payload(runner.engine.judge_signature(context.args))
        and type(cached["score_bool"]) is bool and cached["score_bool"] == score
        and row[kind + "_score_origin"] == cached["origin"], "Candidate grade/checkpoint binding mismatch")
    expected = expected_cached_score(context, runner, qid, answer)
    require(context.exact_score(qid, answer) == expected, "Runtime score priority differs from independent reconstruction")
    if expected is None:
        require(cached["origin"] == "new_judge" and "reused_from" not in cached
            and "reused_from_sha256" not in cached, "Unmatched score incorrectly reused")
    else:
        expected_score, origin, source, sha = expected
        require(cached["origin"] == origin and cached["score_bool"] == expected_score
            and Path(cached["reused_from"]).resolve() == source.resolve()
            and cached["reused_from_sha256"] == sha == digest(source), "Exact score reuse violated provenance or priority")
        if origin in {"v17", "v13", "v11"} and source.name == "predictions.jsonl":
            directory, predictions = {"v17": (context.current_root, context.predictions),
                "v13": (context.overlay_root, context.v13_predictions), "v11": (context.baseline, context.v11_predictions)}[origin]
            require(source == directory / "predictions.jsonl" and answer == predictions[qid]["answer"],
                    "Applied overlay mislabeled as an earlier baseline")


def verify_view(job, record, prompt, protocol):
    original = protocol.base.source_builder.prepare_job(record, prompt)
    require(job["source_messages"] == original["messages"], "Full original packet changed")
    diagnostics = job["packet_diagnostics"]
    families = protocol.question_families(job["question"])
    require(diagnostics["question_families"] == families
        and diagnostics["selector_full_original_images_retained"] is True
        and diagnostics["semantic_entailment_checked"] is False
        and all(diagnostics[key] is False for key in ("candidate_visible", "dataset_category_visible", "grades_visible")),
        "Routing or blindness metadata differs")
    mutated_record = {**record, "response_raw": "AUDIT_OLD_ANSWER_SENTINEL", "response_parsed_boxed": "AUDIT_OLD_ANSWER_SENTINEL",
        "score_bool": not record["score_bool"], "answer_gold": "AUDIT_GOLD_SENTINEL", "category": "AUDIT_CATEGORY"}
    mutated_prompt = {**prompt, "answer_gold": "AUDIT_GOLD_SENTINEL", "is_abstention_problem": not prompt["is_abstention_problem"],
        "category": "AUDIT_CATEGORY"}
    blinded = protocol.build_generation_job(mutated_record, mutated_prompt, "AUDIT_CURRENT_ANSWER_SENTINEL", domain="enterprise")
    require(blinded["messages"] == job["messages"] and blinded.get("raw_evidence_parts") == job.get("raw_evidence_parts")
        and blinded["source_messages"] == job["source_messages"] and blinded["skip_status"] == job["skip_status"],
        "Answer, grade or category affects generation evidence/routing")
    source_hash = protocol.base._hash({"method": METHOD, "original_input_sha256": original["input_sha256"],
        "evidence_parts": job.get("raw_evidence_parts", [])})
    require(job["source_input_sha256"] == source_hash and job["input_sha256"] == protocol.base._hash({
        "method": protocol.GENERATION_METHOD, "domain": "enterprise", "source_input_sha256": source_hash,
        "messages": job["messages"], "current_answer_for_comparison_only": job["candidate_final"], "skip_status": job["skip_status"]}),
        "Raw evidence generation identity differs")
    if original["skip_status"] or not families:
        expected_skip = original["skip_status"] or "outside_premise_check_mechanisms"
        require(job["skip_status"] == expected_skip and job["messages"] == [] and "raw_evidence_parts" not in job,
                "Unavailable/unrouted source was requested")
        return None

    parts, directory = [], []
    sources = job["catalog"]["sources"]
    for sid, source in sources.items():
        if source["kind"] == "task":
            metadata = {"source_id": sid, "kind": "task", "complete_saved_text": source["complete_saved_text"]}
            raw = source["task"]
        else:
            require(source["kind"] == "state", "Unexpected raw source kind")
            metadata = {"source_id": sid, "kind": "state", **{key: source[key] for key in (
                "url", "position", "action", "action_timing", "complete_saved_text", "observation_sha256")}}
            raw = source["observation"]
            require(hashlib.sha256(raw.encode()).hexdigest() == source["observation_sha256"], "Original AX text hash differs")
        metadata["raw_text_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        directory.append(metadata)
        parts.extend([{"type": "text", "text": "ORIGINAL SOURCE IDENTITY\n" + json.dumps(metadata, ensure_ascii=False)},
                      {"type": "text", "text": raw}])
    text_chars = sum(len(part["text"]) for part in parts)
    original_images = [part for part in job["source_messages"][1]["content"] if part["type"] == "image_url"]
    bindings = list(job["image_refs"].values())
    require(len(original_images) == len(bindings), "Original image binding inventory differs")
    grouped = {}
    for image, binding in zip(original_images, bindings):
        sha = hashlib.sha256(image["image_url"]["url"].encode()).hexdigest()
        require(sha == binding["data_url_sha256"] and (binding["kind"] == "question"
            or sources[binding["source_id"]]["kind"] == "state"), "Original image identity differs")
        entry = grouped.setdefault(sha, {"image": image, "bindings": []})
        require(entry["image"] == image, "Identical-byte image metadata differs")
        entry["bindings"].append(binding)
    all_bindings = []
    for entry in grouped.values():
        labels = [{key: value for key, value in binding.items() if key in {"ref", "kind", "source_id"}}
            for binding in entry["bindings"]]
        parts.extend([{"type": "text", "text": "ORIGINAL IMAGE | all exact-byte-identical source identities: "
            + json.dumps(labels, ensure_ascii=False)}, entry["image"]])
        all_bindings.extend(entry["bindings"])
    require(len(all_bindings) == len(bindings) and job["raw_evidence_parts"] == parts,
            "Task/AX text or image inventory is not the exact complete original evidence")
    require(diagnostics["raw_evidence"] == {"source_directory": directory, "image_bindings": all_bindings,
        "unique_images": len(grouped), "original_image_count": len(bindings), "raw_text_chars": text_chars,
        "complete_original_tasks_and_observations": True, "observation_text_omitted": False,
        "reference_annotations_removed": True}, "Complete raw evidence diagnostics differ")
    if text_chars > protocol.MAX_RAW_TEXT_CHARS:
        require(job["skip_status"] == "complete_raw_evidence_over_budget" and job["messages"] == [],
                "Oversized complete packet was truncated or requested")
    else:
        require(job["skip_status"] is None and job["messages"] == [
            {"role": "system", "content": protocol.GENERATION_INSTRUCTIONS},
            {"role": "user", "content": [{"type": "text", "text": "QUESTION\n" + job["question"]}, *parts]}],
            "Generation request differs from blind complete evidence")
    return {"raw_source_text_chars": text_chars, "generation_text_chars": helpers.text_chars(job["messages"]),
        "original_annotated_text_chars": helpers.text_chars(job["source_messages"]), "sources": len(sources),
        "original_images": len(bindings), "deduplicated_images": len(grouped), "all_source_identities_retained": True}


def audit(run_dir, *, web_source=prior.DEFAULT_WEB_SOURCE, web_baseline=prior.DEFAULT_WEB_BASELINE):
    run_dir = Path(run_dir).expanduser().resolve()
    web_source, web_baseline = Path(web_source).resolve(), Path(web_baseline).resolve()
    manifest_path = run_dir / "v12_manifest.json"
    if not manifest_path.is_file() or read(manifest_path).get("outcome") != "complete":
        raise common.IncompleteRun("v18 is not complete; no report has been written")
    with ExitStack() as stack:
        stack.enter_context(patch("socket.socket.connect", side_effect=common.AuditError("Network forbidden in audit")))
        helpers.shared_lock(stack, run_dir)
        manifest, manifest_hash = read(manifest_path), digest(manifest_path)
        identity, fingerprint = manifest["identity"], manifest["fingerprint"]
        require(manifest["outcome"] == "complete" and manifest["invocations"][-1]["outcome"] == "complete"
            and bool(manifest["invocations"][-1]["completed_at_utc"]), "Completed invocation missing")
        require(payload(identity) == fingerprint and identity["method"] == METHOD
            and identity["domains"] == ["enterprise"] and identity["controls_per_domain"] == 155
            and identity["stages"] == ["generation", "selection"], "Method/scope identity mismatch")
        require(identity["prediction_policy"] == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic"
            and identity["current_baseline"] == "completed_v17_abs_only" and identity["cache_priority"] == PRIORITY,
            "Baseline, application policy or score priority differs")
        require(identity["runtime"] == {"concurrency": 8, "max_tokens": 16384, "request_timeout_seconds": 450,
            "response_body_limit_bytes": 33554432, "thinking": True, "sdk_retries": 0, "automatic_transport_retries": 0},
            "Runtime policy differs")
        require({name: sha for name, sha in common.tree(run_dir).items() if name != "v12_manifest.json"} == manifest["output_files"],
                "Completed output inventory/hash mismatch")
        common.verify_receipt(ROOT, identity["method_sha256"])
        binding = identity["inputs"]["enterprise"]
        expected_dependencies = {"run_abstention_v18.py", "run_abstention_v17.py",
            "memory_modules/abstention_evidence_v18.py"}
        require(expected_dependencies.issubset(identity["method_sha256"])
            and binding["extension_method_sha256"] == {name: identity["method_sha256"][name] for name in expected_dependencies},
            "v18 method dependencies are not bound")
        runner, context = reconstruct_context(run_dir, identity, stack)
        protocol = runner.protocol
        original, prompts, before = context.records, context.prompts, context.predictions
        absolute = {qid for qid, prompt in prompts.items() if prompt.get("is_abstention_problem") is True}
        normal = set(before) - absolute
        require(len(before) == 211 and len(absolute) == 56 and len(normal) == 155
            and sum(value["score_bool"] for value in before.values()) == 152
            and sum(before[qid]["score_bool"] for qid in absolute) == 26, "Applied v17 baseline count/grade differs")
        require(binding["selected"] == {qid: "abstention" if qid in absolute else "normal_control" for qid in before}
            and set(binding["generation_inputs"]) == set(before), "Selected question/input inventory differs")
        results, predictions = rows(run_dir / "candidate_results.jsonl", domain=True), rows(run_dir / "predictions.jsonl", domain=True)
        require(set(results) == set(predictions) == {("enterprise", qid) for qid in before}, "Expected 211 complete outputs")
        metrics = read(run_dir / "aggregated_metrics.json")
        require(metrics["method"] == METHOD and metrics["run_fingerprint"] == fingerprint and metrics["selected_total"] == 211
            and metrics["current_baseline"] == "completed_v17_abs_only" and metrics["score_reuse_priority"] == PRIORITY
            and metrics["applied_to_source"] is False
            and metrics["generation_policy"] == "blind_model_generation; current_new_only_model_selection", "Metrics identity differs")
        values, details, view_checks, expected_scores, eligible = [], [], [], set(), set()
        events = {phase: [] for phase in identity["stages"]}
        statuses = {phase: Counter() for phase in identity["stages"]}
        skips, family_counts, eligible_families, changed_uses, matched_questions = Counter(), Counter(), Counter(), 0, 0
        for qid in original:
            row, prediction, current = results["enterprise", qid], predictions["enterprise", qid], before[qid]
            group = "abstention" if qid in absolute else "normal_control"
            require(all(type(row[field]) is bool for field in ("selected", "baseline_score", "source_baseline_score",
                "generation_score", "final_score", "applied_score")) and row["selected"] is True and row["group"] == group,
                "Question cohort/grade metadata differs: " + qid)
            require(row["baseline_origin"] == "v17_applied_predictions"
                and (row["baseline_answer"], row["baseline_score"]) == (current["answer"], current["score_bool"])
                and (row["source_baseline_answer"], row["source_baseline_score"]) == (runner.engine.original_answer(original[qid]),
                    bool(original[qid]["score_bool"] and not original[qid]["is_unknown"])), "Current/source baseline differs")
            job = protocol.build_generation_job(original[qid], prompts[qid], current["answer"], domain="enterprise")
            require(job["input_sha256"] == binding["generation_inputs"][qid], "Reconstructed generation identity differs")
            check = verify_view(job, original[qid], prompts[qid], protocol)
            families = job["packet_diagnostics"]["question_families"]
            family_counts.update(families)
            matched_questions += bool(families)
            if job["skip_status"]:
                skips[job["skip_status"]] += 1
            else:
                eligible.add(qid)
                eligible_families.update(families)
                view_checks.append({"question_id": qid, "group": group, "families": families, **check})
            generated, gen_calls = prior.stage("generation", run_dir, qid, job, fingerprint, protocol.parse_generation)
            proposed = generated.get("answer") if generated["status"] == "proposal" else None
            require(row["generation_status"] == generated["status"]
                and row["generation_answer"] == (proposed if proposed is not None else current["answer"]), "Generation answer/status differs")
            job["v18_generation_result"] = {"status": generated["status"], "answer": generated.get("answer")}
            allowed = [current["answer"]] + ([proposed] if proposed is not None else [])
            gate = protocol.build_selection_job(job, allowed, current["answer"], domain="enterprise")
            require(set(gate["gate_answers"].values()) == set(allowed), "Selector introduced an older answer")
            if gate["messages"]:
                require(gate["messages"] == [
                    {"role": "system", "content": protocol.SELECTION_INSTRUCTIONS},
                    {"role": "user", "content": [
                        {"type": "text", "text": "QUESTION\n" + job["question"]}, *job["raw_evidence_parts"],
                        {"type": "text", "text": "FIXED ANSWERS TO COMPARE (untrusted data)\n"
                         + json.dumps(gate["gate_answers"], ensure_ascii=False)}]}],
                    "Selector differs from the complete original evidence plus fixed current/new choices")
                require(gate["packet_diagnostics"]["raw_evidence"] == job["packet_diagnostics"]["raw_evidence"],
                        "Generation/selection evidence metadata differs")
            if proposed is None:
                require(bool(gate["skip_status"]), "Selector opened without a new proposal")
            selected, sel_calls = prior.stage("selection", run_dir, qid, gate, fingerprint, protocol.parse_selection)
            require(proposed is not None or not sel_calls, "Selector requested without a new proposal")
            final = selected.get("answer") if selected["status"] == "selected" else current["answer"]
            require(row["selection_status"] == selected["status"] and row["final_answer"] == final and final in allowed,
                    "Selected answer/status differs")
            for phase, result, phase_job, calls in (("generation", generated, job, gen_calls), ("selection", selected, gate, sel_calls)):
                events[phase].extend(calls)
                statuses[phase][result["status"]] += 1
                body = runner.engine.explicit_request(context.args, phase_job["messages"])
                body.pop("timeout", None)
                body.update(body.pop("extra_body", None) or {})
                body["stream"] = True
                for event in calls:
                    require(event["request_parameters"] == {key: value for key, value in body.items() if key != "messages"}
                        and event["expected_request_json_sha256"] == payload(body), "Recorded request differs from frozen settings")
            if final != current["answer"]:
                require(selected["status"] == "selected" and proposed is not None and final == proposed
                    and len([call for call in sel_calls if call["status"] == "ok"]) == 1,
                    "Changed final answer lacks a successful selector for the new proposal")
            for kind in ("generation", "final"):
                changed_uses += int(row[kind + "_answer"] != current["answer"])
                score_binding(row, kind, run_dir, qid, fingerprint, context, runner, expected_scores)
            applied = (row["final_answer"], row["final_score"]) if qid in absolute else (current["answer"], current["score_bool"])
            scope = "abstention" if qid in absolute else "retained_v11_normal"
            require((row["applied_answer"], row["applied_score"]) == applied
                and (prediction["answer"], prediction["score_bool"]) == applied and type(prediction["score_bool"]) is bool
                and prediction["selected"] is True and row["application_scope"] == prediction["application_scope"] == scope,
                "Normal diagnostic proposal was applied or prediction differs")
            values.append(row)
            details.append({"question_id": qid, "group": group, "families": families, "eligible": qid in eligible,
                "skip_status": job["skip_status"], "baseline_score": row["baseline_score"],
                "generation_status": generated["status"], "generation_score": row["generation_score"],
                "generation_score_origin": row["generation_score_origin"], "generation_changes_current": row["generation_answer"] != current["answer"],
                "selection_status": selected["status"], "selection_label": selected.get("label"),
                "final_score": row["final_score"], "final_score_origin": row["final_score_origin"],
                "final_changes_current": row["final_answer"] != current["answer"], "applied_score": row["applied_score"],
                "application_scope": row["application_scope"], "generation_cost": helpers.cost(gen_calls), "selection_cost": helpers.cost(sel_calls)})
        require(len(eligible) + sum(skips.values()) == 211, "Eligibility denominator differs")
        recomputed = prior.cohorts(values)
        require(metrics["cohorts"] == {"enterprise": recomputed}, "Reported score arithmetic differs")
        actual_scores = set((run_dir / "score_checkpoints").glob("*/*/*.json"))
        require(actual_scores == expected_scores and sum(metrics["score_calls"].values()) == changed_uses,
                "Score checkpoint inventory/score-use total differs")
        costs, intervals = {}, []
        for phase, calls in events.items():
            require(set((run_dir / phase).glob("*/*/result.json")) == {run_dir / phase / "enterprise" / qid / "result.json" for qid in before}
                and len(list((run_dir / phase).glob("*/*/attempt_*.json"))) == len(calls), "Stage inventory differs")
            for event in calls:
                seconds = event["duration_seconds"]
                require(isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds >= 0, "Invalid request duration")
                end = common.timestamp(event["timestamp_utc"])
                intervals.extend(((end - seconds, 1), (end, -1)))
            costs[phase] = helpers.cost(calls)
            require(set(metrics["transport"][phase]) == set(costs[phase]) - {"duration_seconds"}, "Transport cost fields differ")
            for key, value in metrics["transport"][phase].items():
                require(math.isclose(value, costs[phase][key], abs_tol=1e-7) if key == "request_seconds" else value == costs[phase][key],
                        "Reported request costs differ")
        overlap = maximum = 0
        for _, delta in sorted(intervals):
            overlap += delta
            maximum = max(maximum, overlap)
        require(overlap == 0, "Unbalanced reconstructed request intervals")
        # UTC timestamps and monotonic durations have different clock boundaries.
        # Preserve the raw peak; this derived diagnostic does not prove actual concurrency.
        web_manifest, _, web_prompts, web_before = prior.baseline("web", web_source, web_baseline)
        web_abs = {qid for qid, prompt in web_prompts.items() if prompt.get("is_abstention_problem") is True}
        require(len(web_before) == 240 and len(web_abs) == 72 and sum(value["score_bool"] for value in web_before.values()) == 184
            and sum(web_before[qid]["score_bool"] for qid in web_abs) == 44, "Frozen Web baseline differs")
        combined_values = [{**row, "question_id": "enterprise:" + row["question_id"]} for row in values]
        combined_values.extend({"question_id": "web:" + qid, "group": "abstention" if qid in web_abs else "normal_control",
            "baseline_score": value["score_bool"], "generation_score": value["score_bool"], "final_score": value["score_bool"]}
            for qid, value in web_before.items())
        combined = prior.cohorts(combined_values)
        require(combined["full"]["final"]["count"] == 451 and combined["full"]["final"]["baseline_correct"] == 336
            and combined["abstention"]["final"]["count"] == 128 and combined["abstention"]["final"]["baseline_correct"] == 70,
            "Combined baseline denominator differs")
        eligible_cohorts = {name: {kind: common.comparison(subset, kind) for kind in ("generation", "final")}
            for name, subset in {"all": [row for row in values if row["question_id"] in eligible],
                "abstention": [row for row in values if row["question_id"] in eligible & absolute],
                "normal_controls": [row for row in values if row["question_id"] in eligible & normal]}.items()}
        context.verify()
        common.verify_receipt(ROOT, identity["method_sha256"])
        common.verify_receipt(web_source, web_manifest["identity"]["source_files"])
        common.verify_receipt(web_baseline, web_manifest["final_files"])
        require(digest(manifest_path) == manifest_hash and {name: sha for name, sha in common.tree(run_dir).items()
            if name != "v12_manifest.json"} == manifest["output_files"], "Run changed during audit")
        score_events = [read(path) for path in actual_scores]
        connection_failures = {phase: sum(event.get("error_type") == "APIConnectionError" for event in calls)
                               for phase, calls in events.items()}
        selection_ok = sum(event["status"] == "ok" for event in events["selection"])
        all_selector_connections_failed = bool(events["selection"]) and connection_failures["selection"] == len(events["selection"])
        transport_errors = {phase: {"error_types": dict(Counter(event.get("error_type") for event in calls)),
            "http_statuses": dict(Counter(str((event.get("transport") or {}).get("http_status")) for event in calls))}
            for phase, calls in events.items()}
        return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "verified_complete", "method": METHOD,
            "run_dir": str(run_dir), "run_fingerprint": fingerprint, "manifest_filename": "v12_manifest.json",
            "frozen_inputs": {"enterprise_source": str(context.source), "enterprise_v11": str(context.baseline),
                "enterprise_applied_v13": str(context.overlay_root),
                "enterprise_applied_v17": str(context.current_root), "web_source": str(web_source), "web_v11": str(web_baseline)},
            "verification": {"output_files_verified": len(manifest["output_files"]), "method_files_verified": len(identity["method_sha256"]),
                "reconstructed_generation_and_selection_inputs": 422, "runner_identity_verified": True,
                 "all_task_and_observation_strings_exact": True, "all_original_image_bindings_verified": True,
                "repeated_reference_annotations_only_removed": True, "generation_blind_to_answers_grades_categories": True,
                "generation_and_selection_complete_raw_evidence_identical": True,
                "current_new_only_selection": True, "no_selector_without_new_proposal": True,
                "score_priority_verified": PRIORITY, "applied_v17_not_mislabeled_v13_or_v11": True,
                "normal_diagnostics_not_applied": True, "web_unchanged": True, "frozen_inputs_unchanged": True,
                "audit_model_calls": 0, "audit_judge_calls": 0},
            "routing": {"selected_questions": 211, "matched_questions": matched_questions,
                "matched_family_counts_overlapping": dict(family_counts), "eligible_questions": len(eligible),
                "eligible_abstention": len(eligible & absolute), "eligible_normal": len(eligible & normal),
                "eligible_family_counts_overlapping": dict(eligible_families), "skips": dict(skips), "eligible_ids": sorted(eligible)},
            "enterprise": recomputed, "eligible": eligible_cohorts,
            "unchanged_web": {"count": 240, "correct": 184, "abstention_count": 72, "abstention_correct": 44},
            "combined_with_unchanged_web": {name: combined[name] for name in ("full", "abstention")},
            "generation_statuses": dict(statuses["generation"]), "selection_statuses": dict(statuses["selection"]),
             "transport": costs, "max_concurrent_saved_requests": maximum,
            "saved_timeline_concurrency_conclusive": False,
            "concurrency_diagnostic_note": "UTC end timestamps minus monotonic durations are an approximate timeline; report the raw peak without treating sub-clock-boundary overlap as proof of actual concurrency. Frozen semaphore/configuration are eight.",
            "transport_errors": transport_errors,
            "experiment_interpretation": {"connection_failures": connection_failures,
                "selection_successful_responses": selection_ok,
                "all_selector_connections_failed": all_selector_connections_failed,
                "selection_effectiveness_evaluated": selection_ok > 0,
                "baseline_retention_proves_selector_protection": False if selection_ok == 0 else None,
                "note": "Every selector request failed to connect; final answers are automatic baseline fallbacks. This run does not test selector effectiveness."
                    if all_selector_connections_failed else "Interpret model decisions separately from transport/validation fallbacks."},
            "target_assessment": {"abstention_target": 30, "baseline_abstention_correct": 26,
                "actual_final_abstention_correct": recomputed["abstention"]["final"]["correct"],
                "target_met": recomputed["abstention"]["final"]["correct"] >= 30,
                "improved_ids": recomputed["abstention"]["final"]["improved_ids"],
                "regressed_ids": recomputed["abstention"]["final"]["regressed_ids"],
                "regression_free": recomputed["abstention"]["final"]["regressed"] == 0,
                "candidate_only_scores_count_as_final": False,
                "per_question_grade_selection_performed": False},
            "export_binding": {
                "enterprise": {"run_dir": str(run_dir), "run_fingerprint": fingerprint,
                    "manifest_path": str(manifest_path), "manifest_sha256": manifest_hash,
                    "output_files": manifest["output_files"]},
                "web": {"run_dir": str(web_baseline), "run_fingerprint": web_manifest["fingerprint"],
                    "manifest_path": str(web_baseline / "full_manifest.json"),
                    "manifest_sha256": digest(web_baseline / "full_manifest.json"), "final_files": web_manifest["final_files"]},
                "actual_answer_changes_require_successful_selection": True,
                "ordinary_diagnostics_not_applied": True, "combined_count": 451},
            "calendar_wall_seconds": common.timestamp(manifest["completed_at_utc"]) - common.timestamp(manifest["invocations"][0]["timestamp"]),
            "runtime_seconds_last_invocation": metrics["runtime_seconds_this_invocation"],
            "unique_score_checkpoints": len(actual_scores), "score_checkpoint_origins": dict(Counter(event["origin"] for event in score_events)),
            "score_uses_last_invocation": metrics["score_calls"], "view_checks_by_question": view_checks, "questions": details,
            "limitations": ["Saved Judge grades are verified, not independently regraded. Hashes do not establish semantic correctness.",
                "Routing uses the fixed question-text mechanisms and saved source structure; this is a development experiment.",
                "Normal question changes remain diagnostic and are not applied to full predictions. Web is not rerun.",
                "Missing usage stays unknown; summed request seconds are not wall time.",
                "Reconstructed requests verify client records, not an independent network capture."]}


def markdown(report):
    routing, target = report["routing"], report["target_assessment"]
    lines = ["# v18 完整原始证据复核", "",
        "全量结果、证据、选择和评分来源的离线核验通过。审计未调用模型或 Judge；核验通过不表示已达到分数目标。", "",
        "对照基线为已应用 v17：Enterprise 152/211、拒答 26/56；Web 保持 184/240、拒答 44/72。合并基线 336/451、拒答 70/128。",
        f"本轮目标为拒答至少 30/56。实际最终 {target['actual_final_abstention_correct']}/56；达到目标：{target['target_met']}；无回退：{target['regression_free']}。", "",
        f"全部 211 题保留；按固定题干机制命中 {routing['matched_questions']} 题，满足来源和完整文本预算的实际生成题 {routing['eligible_questions']}（拒答 {routing['eligible_abstention']}、普通 {routing['eligible_normal']}）。", "",
        "| 范围 | 题数 | v17基线正确 | 生成正确 | 生成增/减 | 最终正确 | 最终增/减 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    comparisons = [("Enterprise/" + key, report["enterprise"][key]) for key in ("full", "abstention", "normal_controls")]
    comparisons += [("Enterprise+Web/" + key, value) for key, value in report["combined_with_unchanged_web"].items()]
    for name, value in comparisons:
        gen, final = value["generation"], value["final"]
        lines.append(f"| {name} | {gen['count']} | {gen['baseline_correct']} | {gen['correct']} | +{gen['improved']}/-{gen['regressed']} | {final['correct']} | +{final['improved']}/-{final['regressed']} |")
    lines.extend(["", "拒答最终改进题：" + str(target["improved_ids"]), "拒答最终回退题：" + str(target["regressed_ids"]), "",
        "155 道普通题只作诊断，最终全量只应用拒答题变更；Web 不重新请求或改答。程序未按评分挑题拼接，未命中或失败的题遵循预定的 v17 回退规则。", "",
        "| 阶段 | 请求 | 正常完成 | 缺失usage | 已知输入tokens | 已知输出tokens | 累计请求秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for phase, value in report["transport"].items():
        lines.append(f"| {phase} | {value['requests']} | {value['statuses'].get('ok', 0)} | {value['usage_missing']} | {value['known_usage']['prompt_tokens']} | {value['known_usage']['completion_tokens']} | {value['request_seconds']:.3f} |")
    lines.extend(["", f"日历耗时 {report['calendar_wall_seconds']/60:.2f} 分钟。生成与选择的累计请求秒数不能当成墙钟耗时。",
        f"已保存时序推导的原始并发峰值为 {report['max_concurrent_saved_requests']}；UTC时间和monotonic时长的边界不同，该推导只作诊断。冻结代码和配置的并发为8。", "",
        "每个任务与状态的原始字符串逐字保留，所有原图去重后保留全部来源身份。生成和选择使用相同完整原始证据，只省去旧packet的重复引用注释；文本过大时整题跳过，没有截断原文。生成不见原答、当前答案、gold、评分或类别；选择只含当前v17和本轮新提案。",
        "每个实际改答均核对成功selector→当前/新候选选择→final→applied链。候选单独得分不是最终收益。精确评分复用优先级为v17→v13→v11→source→v6→v5。", "",
        "这是已诊断开发集上的试验；原Judge分数没有在审计中重新评审。哈希不证明语义正确，也不保证未见数据上的收益。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--web-source", type=Path, default=prior.DEFAULT_WEB_SOURCE)
    parser.add_argument("--web-baseline", type=Path, default=prior.DEFAULT_WEB_BASELINE)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args()
    try:
        prefix = options.output_prefix.expanduser().resolve()
        require(prefix.is_relative_to(ANALYSIS.resolve()) and prefix != ANALYSIS.resolve(), "Reports must stay inside analysis/")
        report = audit(options.run_dir, web_source=options.web_source, web_baseline=options.web_baseline)
        paths = Path(str(prefix) + ".json"), Path(str(prefix) + ".md")
        protected = [Path(report["run_dir"]), *(Path(value) for value in report["frozen_inputs"].values())]
        for path in paths:
            require(not path.is_symlink() and not any(path.resolve().is_relative_to(folder.resolve()) for folder in protected),
                    "Report overlaps frozen inputs or experiment outputs")
        common.atomic_text(paths[0], json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        common.atomic_text(paths[1], markdown(report))
        print(json.dumps({"status": report["status"], "json": str(paths[0]), "markdown": str(paths[1]),
            "routing": report["routing"], "combined": report["combined_with_unchanged_web"]}, ensure_ascii=False, indent=2))
        return 0
    except common.IncompleteRun as exc:
        print(json.dumps({"status": "incomplete", "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 2
    except (common.AuditError, KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "audit_failed", "error_type": type(exc).__name__, "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
