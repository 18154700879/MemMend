#!/usr/bin/env python3
"""Independently audit a completed v16 run without network or model calls.

Rebuilds all jobs from frozen sources and the applied v13 baseline, checks
deterministic proposals, exact quotes and images, current/new selection, score provenance and costs.
Routing counts are reconstructed, not assumed. Incomplete runs exit 2 and do
not create reports. Only separate analysis JSON/Markdown reports are written.
"""
from __future__ import annotations

import argparse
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
DEFAULT_RUN = ROOT / "runs/abstention_v16_20260922"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v16_result_20260922"
METHOD = "abstention_recorded_sort_components_v16"

_spec = importlib.util.spec_from_file_location("_v16_audit_helpers", ANALYSIS / "audit_abstention_v14_20260921.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing v14 pure audit helpers")
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)
prior, common = helpers.prior, helpers.common
require, read, rows, digest, payload = common.require, common.read, common.rows, common.digest, common.payload


def reconstruct_context(run_dir, identity, stack):
    import run_abstention_v16 as runner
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


def program_stage(run_dir, qid, job, fingerprint):
    """Verify the actual zero-HTTP stage without manufacturing model events."""
    directory = run_dir / "generation" / "enterprise" / qid
    result = read(directory / "result.json")
    require(not list(directory.glob("attempt_*.json")), "Program generation has HTTP attempts")
    expected = {"run_fingerprint": fingerprint, "domain": "enterprise", "phase": "generation",
        "question_id": qid, "input_sha256": job["input_sha256"],
        "generation_kind": "deterministic_recorded_sort_candidate", "model_request": False}
    if job["skip_status"]:
        expected.update(status="skipped", answer=None, skip_status=job["skip_status"])
    else:
        proposal = job["program_sort_candidate"]
        require(proposal["status"] == "candidate", "Eligible program generation has no candidate")
        expected.update(status="kept" if proposal["answer"] == job["candidate_final"] else "proposal",
            answer=proposal["answer"], program_proof=proposal["proof"],
            program_proof_sha256=proposal["proof_sha256"])
    require(set(result) == set(expected) | {"timestamp_utc"}
        and all(result[key] == value for key, value in expected.items()), "Program result differs from its bound proposal")
    common.timestamp(result["timestamp_utc"])
    return result, []


def verify_view(job, record, prompt, protocol):
    from memory_modules.condition_evidence import resolve
    from memory_modules.abstention_sort_candidates import build_sort_candidate
    original_job = protocol.base.source_builder.prepare_job(record, prompt)
    require(job["source_messages"] == original_job["messages"], "Full original selector packet changed")
    require(job["messages"] == [], "Program generation has model messages")
    diagnostics = job["packet_diagnostics"]
    require(diagnostics["generation_model_calls"] == 0
        and diagnostics["full_packet_selection_required"] is True
        and diagnostics["semantic_entailment_checked"] is False, "Program/selection boundary differs")
    require(all(diagnostics[key] is False for key in ("candidate_visible", "dataset_category_visible", "grades_visible")),
            "Generation metadata declares answer/grade leakage")
    proposal = job["program_sort_candidate"]
    if original_job["skip_status"]:
        require(proposal is None and job["skip_status"] == original_job["skip_status"], "Source skip differs")
    else:
        require(proposal == build_sort_candidate(record, prompt), "Rebuilt program candidate differs")
        require(proposal["proof_sha256"] == protocol.base._hash({key: value for key, value in proposal.items()
            if key != "proof_sha256"}), "Whole proposal/proof binding differs")
    source_hash = protocol.base._hash({"method": METHOD, "original_input_sha256": original_job["input_sha256"],
        "program_candidate": proposal})
    require(job["source_input_sha256"] == source_hash
        and job["input_sha256"] == protocol.base._hash({"method": protocol.GENERATION_METHOD, "domain": "enterprise",
            "source_input_sha256": source_hash, "current_answer_for_comparison_only": job["candidate_final"],
            "skip_status": job["skip_status"]}), "Program input identity differs")
    mutated_record = {**record, "response_raw": "AUDIT_OLD_ANSWER_SENTINEL", "response_parsed_boxed": "AUDIT_OLD_ANSWER_SENTINEL",
                      "score_bool": not record["score_bool"]}
    mutated_prompt = {**prompt, "answer_gold": "AUDIT_GOLD_SENTINEL", "is_abstention_problem": not prompt["is_abstention_problem"]}
    blinded = protocol.build_generation_job(mutated_record, mutated_prompt, "AUDIT_CURRENT_ANSWER_SENTINEL", domain="enterprise")
    # The inherited source hash also binds the program-owned historical-answer
    # comparison receipt. Its hash can change while the visible source packet
    # and deterministic proposal stay exactly invariant.
    require(blinded["program_sort_candidate"] == proposal
        and blinded["source_messages"] == job["source_messages"] and blinded["messages"] == [],
        "Old/current answer, grade or category affects the proposal or evidence")
    if job["skip_status"]:
        return None
    proof = proposal["proof"]
    sources = job["catalog"]["sources"]
    state_ids = [sid for sid, source in sources.items() if source["kind"] == "state"]
    require(proposal["status"] == "candidate" and proposal["source_ids"] == state_ids == proof["considered_source_ids"]
        and [source["source_id"] for source in proof["sources"]] == state_ids,
        "Program omitted a recorded state")
    require(proof["requires_full_packet_selection"] is True and proof["semantic_answer_correctness_checked"] is False
        and proof["global_absence_inferred"] is False and proof["original_packet_preserved"] is True,
        "Program proof overstates semantic scope")

    def witnesses(value, sid):
        count = 0
        if isinstance(value, list):
            return sum(witnesses(item, sid) for item in value)
        if isinstance(value, dict):
            if "refs" in value:
                require(set(value) == {"refs", "quotes"} and value["refs"] == [q["ref"] for q in value["quotes"]],
                        "Program quote/reference inventory differs")
                for quoted in value["quotes"]:
                    original = resolve(quoted["ref"], job["catalog"], job["reference_index"])
                    require(original is not None and original["source_id"] == sid and original["field"] == "observation"
                        and original["quote"] == quoted["quote"], "Program quote is not bound to exact source text")
                return len(value["refs"])
            return sum(witnesses(item, sid) for item in value.values())
        return count

    quote_count = 0
    for observed in proof["sources"]:
        sid = observed["source_id"]
        source, component = sources[sid], observed["component"]
        require(source["complete_saved_text"] is True
            and all(observed[key] == source[key] for key in ("url", "position", "trajectory_id"))
            and observed["complete_extraction_of_recorded_component"] is True and observed["complete_page"] is False
            and observed["condition_number_used_as_ordinal"] is False
            and observed["picker_count"] == observed["paired_sort_row_count"] == 1,
            "Recorded component scope or source identity differs")
        lines = source["observation"].splitlines(keepends=True)
        require(1 <= component["start_line"] <= component["end_line"] <= len(lines)
            and observed["recorded_component_sha256"] == protocol.base._hash(
                lines[component["start_line"] - 1:component["end_line"]]),
            "Recorded component hash is not an exact source slice")
        quote_count += witnesses(observed, sid)
    images = [part for part in job["source_messages"][1]["content"] if part["type"] == "image_url"]
    bindings = list(job["image_refs"].values())
    require(len(images) == len(bindings) and proof["image_bindings"] == [
        {key: value for key, value in binding.items() if key != "ref"} for binding in bindings],
        "Program proof image inventory differs")
    for image, binding in zip(images, bindings):
        require(hashlib.sha256(image["image_url"]["url"].encode()).hexdigest() == binding["data_url_sha256"],
                "Original image identity differs")
    require(set(state_ids).issubset({binding["source_id"] for binding in bindings if binding["kind"] == "source"}),
            "Recorded source lacks original image")
    return {"program_model_requests": 0, "generation_text_chars": 0,
        "full_source_text_chars": helpers.text_chars(job["source_messages"]),
        "quote_references_including_repeated_witnesses": quote_count, "recorded_sources": len(state_ids),
        "full_original_images": len(images), "proof_sha256": proposal["proof_sha256"]}


def audit(run_dir, *, web_source=prior.DEFAULT_WEB_SOURCE, web_baseline=prior.DEFAULT_WEB_BASELINE):
    run_dir = Path(run_dir).expanduser().resolve()
    web_source, web_baseline = Path(web_source).resolve(), Path(web_baseline).resolve()
    manifest_path = run_dir / "v12_manifest.json"
    if not manifest_path.is_file() or read(manifest_path).get("outcome") != "complete":
        raise common.IncompleteRun("v16 is not complete; no report has been written")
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
            and identity["current_baseline"] == "completed_v13_abs_only" and identity["cache_priority"] == helpers.PRIORITY,
            "Baseline, application policy or score priority differs")
        require(identity["runtime"] == {"concurrency": 8, "max_tokens": 16384, "request_timeout_seconds": 450,
            "response_body_limit_bytes": 33554432, "thinking": True, "sdk_retries": 0, "automatic_transport_retries": 0},
            "Runtime policy differs")
        require({name: sha for name, sha in common.tree(run_dir).items() if name != "v12_manifest.json"} == manifest["output_files"],
                "Completed output inventory/hash mismatch")
        common.verify_receipt(ROOT, identity["method_sha256"])
        binding = identity["inputs"]["enterprise"]
        expected_dependencies = {"run_abstention_v16.py", "run_abstention_v13.py", "run_abstention_v12.py",
            "memory_modules/abstention_evidence_v16.py", "memory_modules/abstention_state_index.py",
            "memory_modules/abstention_evidence_v14.py", "memory_modules/abstention_single_state_index.py", "memory_modules/abstention_sort_candidates.py"}
        require(expected_dependencies.issubset(identity["method_sha256"])
            and binding["extension_method_sha256"] == {name: identity["method_sha256"][name] for name in expected_dependencies},
            "Program-sort method dependencies are not bound")
        runner, context = reconstruct_context(run_dir, identity, stack)
        protocol = runner.protocol
        original, prompts, before = context.records, context.prompts, context.predictions
        absolute = {qid for qid, prompt in prompts.items() if prompt.get("is_abstention_problem") is True}
        normal = set(before) - absolute
        require(len(before) == 211 and len(absolute) == 56 and len(normal) == 155
            and sum(value["score_bool"] for value in before.values()) == 151
            and sum(before[qid]["score_bool"] for qid in absolute) == 25, "Applied v13 baseline count/grade differs")
        require(binding["selected"] == {qid: "abstention" if qid in absolute else "normal_control" for qid in before}
            and set(binding["generation_inputs"]) == set(before), "Selected question/input inventory differs")
        results, predictions = rows(run_dir / "candidate_results.jsonl", domain=True), rows(run_dir / "predictions.jsonl", domain=True)
        require(set(results) == set(predictions) == {("enterprise", qid) for qid in before}, "Expected 211 complete outputs")
        metrics = read(run_dir / "aggregated_metrics.json")
        require(metrics["method"] == METHOD and metrics["run_fingerprint"] == fingerprint and metrics["selected_total"] == 211
            and metrics["current_baseline"] == "completed_v13_abs_only" and metrics["score_reuse_priority"] == helpers.PRIORITY
            and metrics["applied_to_source"] is False
            and metrics["generation_policy"] == "program_sort_candidate_no_model_call; all_alternatives_require_full_packet_model_selection",
            "Metrics identity differs")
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
            require(row["baseline_origin"] == "v13_applied_predictions"
                and (row["baseline_answer"], row["baseline_score"]) == (current["answer"], current["score_bool"])
                and (row["source_baseline_answer"], row["source_baseline_score"]) == (runner.engine.original_answer(original[qid]),
                    bool(original[qid]["score_bool"] and not original[qid]["is_unknown"])), "Current/source baseline differs")
            job = protocol.build_generation_job(original[qid], prompts[qid], current["answer"], domain="enterprise")
            require(job["input_sha256"] == binding["generation_inputs"][qid], "Reconstructed generation identity differs")
            check = verify_view(job, original[qid], prompts[qid], protocol)
            contract = (job["program_sort_candidate"] or {}).get("proof", {}).get("contract")
            families = ["recorded_sort_default"] if contract else []
            family_counts.update(families)
            matched_questions += bool(families)
            if job["skip_status"]:
                skips[job["skip_status"]] += 1
            else:
                eligible.add(qid)
                eligible_families.update(families)
                view_checks.append({"question_id": qid, "group": group, "families": families, **check})
            generated, gen_calls = program_stage(run_dir, qid, job, fingerprint)
            proposed = generated.get("answer") if generated["status"] == "proposal" else None
            require(row["generation_status"] == generated["status"]
                and row["generation_answer"] == (proposed if proposed is not None else current["answer"]), "Generation answer/status differs")
            job["v16_generation_result"] = {"status": generated["status"], "answer": generated.get("answer")}
            allowed = [current["answer"]] + ([proposed] if proposed is not None else [])
            gate = protocol.build_selection_job(job, allowed, current["answer"], domain="enterprise")
            require(set(gate["gate_answers"].values()) == set(allowed), "Selector introduced an older answer")
            if gate["messages"]:
                require(gate["messages"][1]["content"][:-1] == job["source_messages"][1]["content"], "Selector lost full original text/images")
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
                if not calls:
                    continue
                require(phase == "selection", "Program generation unexpectedly has model calls")
                body = runner.engine.explicit_request(context.args, phase_job["messages"])
                body.pop("timeout", None)
                body.update(body.pop("extra_body", None) or {})
                body["stream"] = True
                for event in calls:
                    require(event["request_parameters"] == {key: value for key, value in body.items() if key != "messages"}
                        and event["expected_request_json_sha256"] == payload(body), "Recorded request differs from frozen settings")
            for kind in ("generation", "final"):
                changed_uses += int(row[kind + "_answer"] != current["answer"])
                helpers.score_binding(row, kind, run_dir, qid, fingerprint, context, runner, expected_scores)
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
        require(len(eligible) == 2 and len(eligible & absolute) == len(eligible & normal) == 1
            and statuses["generation"] == {"skipped": 209, "kept": 1, "proposal": 1}
            and statuses["selection"] == {"skipped": 210, "failed": 1},
            "Observed routing/result inventory differs from this bounded v16 report")
        require(recomputed["abstention"]["generation"]["correct"] == 26
            and recomputed["abstention"]["generation"]["improved"] == 1
            and recomputed["abstention"]["generation"]["regressed"] == 0
            and recomputed["abstention"]["final"]["correct"] == 25
            and recomputed["abstention"]["final"]["improved"] == recomputed["abstention"]["final"]["regressed"] == 0,
            "Potential-only candidate improvement differs")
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
        require(maximum <= 8 and overlap == 0, "Saved request overlap exceeds runtime concurrency")
        web_manifest, _, web_prompts, web_before = prior.baseline("web", web_source, web_baseline)
        web_abs = {qid for qid, prompt in web_prompts.items() if prompt.get("is_abstention_problem") is True}
        require(len(web_before) == 240 and len(web_abs) == 72 and sum(value["score_bool"] for value in web_before.values()) == 184
            and sum(web_before[qid]["score_bool"] for qid in web_abs) == 44, "Frozen Web baseline differs")
        combined_values = [{**row, "question_id": "enterprise:" + row["question_id"]} for row in values]
        combined_values.extend({"question_id": "web:" + qid, "group": "abstention" if qid in web_abs else "normal_control",
            "baseline_score": value["score_bool"], "generation_score": value["score_bool"], "final_score": value["score_bool"]}
            for qid, value in web_before.items())
        combined = prior.cohorts(combined_values)
        require(combined["full"]["final"]["count"] == 451 and combined["full"]["final"]["baseline_correct"] == 335
            and combined["abstention"]["final"]["count"] == 128 and combined["abstention"]["final"]["baseline_correct"] == 69,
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
        require(events["generation"] == [] and len(events["selection"]) == 1,
                "Expected zero generation calls and one selector")
        only_selection = events["selection"][0]
        require(only_selection["status"] == "output_token_limit" and only_selection["finish_reason"] == "length"
            and only_selection["usage"]["completion_tokens"] == 16384 and only_selection["response_raw"] == ""
            and only_selection["transport"]["complete"] is False
            and only_selection["transport"]["done_marker"] is True
            and only_selection["transport"]["content_chars"] == 0,
            "Sole selector did not have the documented length-limited empty final response")
        all_selector_connections_failed = bool(events["selection"]) and connection_failures["selection"] == len(events["selection"])
        transport_errors = {phase: {"error_types": dict(Counter(event.get("error_type") for event in calls)),
            "http_statuses": dict(Counter(str((event.get("transport") or {}).get("http_status")) for event in calls))}
            for phase, calls in events.items()}
        return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "verified_complete", "method": METHOD,
            "run_dir": str(run_dir), "run_fingerprint": fingerprint, "manifest_filename": "v12_manifest.json",
            "frozen_inputs": {"enterprise_source": str(context.source), "enterprise_v11": str(context.baseline),
                "enterprise_applied_v13": str(context.overlay_root), "web_source": str(web_source), "web_v11": str(web_baseline)},
            "verification": {"output_files_verified": len(manifest["output_files"]), "method_files_verified": len(identity["method_sha256"]),
                "reconstructed_generation_and_selection_inputs": 422, "runner_identity_verified": True,
                "program_proof_quotes_components_sources_and_images_verified": True,
                "program_generation_has_zero_model_requests": True,
                "proposal_independent_of_answers_grades_categories": True, "full_selector_packet_preserved": True,
                "current_new_only_selection": True, "no_selector_without_new_proposal": True,
                "score_priority_verified": helpers.PRIORITY, "applied_v13_not_mislabeled_v11": True,
                "normal_diagnostics_not_applied": True, "web_unchanged": True, "frozen_inputs_unchanged": True,
                "audit_model_calls": 0, "audit_judge_calls": 0},
            "routing": {"selected_questions": 211, "matched_questions": matched_questions,
                "matched_contract_counts": dict(family_counts), "eligible_questions": len(eligible),
                "eligible_abstention": len(eligible & absolute), "eligible_normal": len(eligible & normal),
                "eligible_contract_counts": dict(eligible_families), "skips": dict(skips), "eligible_ids": sorted(eligible)},
            "enterprise": recomputed, "eligible": eligible_cohorts,
            "unchanged_web": {"count": 240, "correct": 184, "abstention_count": 72, "abstention_correct": 44},
            "combined_with_unchanged_web": {name: combined[name] for name in ("full", "abstention")},
            "generation_statuses": dict(statuses["generation"]), "selection_statuses": dict(statuses["selection"]),
            "transport": costs, "max_concurrent_saved_requests": maximum,
            "transport_errors": transport_errors,
            "experiment_interpretation": {"candidate_improvement_is_potential_only": True,
                "candidate_score_improved_ids": recomputed["abstention"]["generation"]["improved_ids"],
                "final_improved_ids": recomputed["abstention"]["final"]["improved_ids"],
                "connection_failures": connection_failures,
                "selection_successful_responses": selection_ok,
                "all_selector_connections_failed": all_selector_connections_failed,
                "selection_effectiveness_evaluated": selection_ok > 0,
                "baseline_retention_proves_selector_protection": False if selection_ok == 0 else None,
                "note": "The sole full-packet selector exhausted its output budget without final content. The candidate-only gain is not applied; unchanged final results are failure fallbacks, not semantic confirmation."},
            "calendar_wall_seconds": common.timestamp(manifest["completed_at_utc"]) - common.timestamp(manifest["invocations"][0]["timestamp"]),
            "runtime_seconds_last_invocation": metrics["runtime_seconds_this_invocation"],
            "unique_score_checkpoints": len(actual_scores), "score_checkpoint_origins": dict(Counter(event["origin"] for event in score_events)),
            "score_uses_last_invocation": metrics["score_calls"], "view_checks_by_question": view_checks, "questions": details,
            "limitations": ["Saved Judge grades are verified, not independently regraded. Hashes do not establish semantic correctness.",
                "Routing uses a narrow question contract and saved source structure; this is a development experiment.",
                "Frozen v16 has known renderer/filter-row guard gaps addressed only in later versions; proof hashes do not certify all unseen UI structures.",
                "Normal question changes remain diagnostic and are not applied to full predictions. Web is not rerun.",
                "Missing usage stays unknown; summed request seconds are not wall time.",
                "Reconstructed requests verify client records, not an independent network capture."]}


def markdown(report):
    lines = ["# v16 程序排序候选试验核验", "",
        "离线完整性、程序证据、请求、选择、分数来源和算术核验通过；审计未调用模型或 Judge。", "",
        "生成阶段为确定性程序，211 题没有生成模型请求。2 题符合条件：1 道普通题候选等于当前答案，1 道拒答题产生新候选。", "",
        "唯一的新候选经过原 Judge 得分为正确，但完整原包选择请求在 16,384 tokens 处截断，没有最终回答。该候选的 +1 只是潜在收益，未形成有效选择或实际改答。最终保持已采用的 v13；不能把失败回退称为选择器确认。", "",
        "| 范围 | 题数 | 基线正确 | 候选直接计分 | 候选增/减 | 实际最终正确 | 最终增/减 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    comparisons = [("Enterprise/" + key, report["enterprise"][key]) for key in ("full", "abstention", "normal_controls")]
    comparisons += [("Enterprise+Web/" + key, value) for key, value in report["combined_with_unchanged_web"].items()]
    for name, value in comparisons:
        gen, final = value["generation"], value["final"]
        lines.append(f"| {name} | {gen['count']} | {gen['baseline_correct']} | {gen['correct']} | +{gen['improved']}/-{gen['regressed']} | {final['correct']} | +{final['improved']}/-{final['regressed']} |")
    lines.extend(["", "155 道普通题只作诊断；全量只允许应用拒答题变更。Web 保持冻结。", "",
        "| 阶段 | 请求 | 正常完成 | 缺失 usage | 输入 tokens | 输出 tokens | 累计请求秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for phase, value in report["transport"].items():
        lines.append(f"| {phase} | {value['requests']} | {value['statuses'].get('ok', 0)} | {value['usage_missing']} | {value['known_usage']['prompt_tokens']} | {value['known_usage']['completion_tokens']} | {value['request_seconds']:.3f} |")
    lines.extend(["", f"完整试验日历耗时 {report['calendar_wall_seconds']/60:.2f} 分钟；这不是完成 211 道独立模型回答的时间。", "",
        "程序逐项重建全部来源的组件、原句及图像哈希；不把局部记录当作完整应用能力，也不把 Condition 编号当排序行序号。反事实输入检查确认题目类别、原答、当前答案和分数不改变程序提案。",
        "完整选择器保留原始任务、原文和所有原图；选择只能使用当前 v13 与本轮新提案。", "",
        "精确分数复用优先级为 v13→v11→source→v6→v5；原 Judge 的已保存分数未重新评审。JSON 保留逐题证明摘要、分数来源与费用。", "",
        "冻结 v16 的规则仍有已知边界：未知的非 combobox 排序输入、嵌套 filter row 归属需要更严格的 guard。已用独立后续版本处理；本审计不修改冻结规则，也不将哈希核验解释为普遍语义正确。", ""])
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
