#!/usr/bin/env python3
"""Independently audit a completed v15 run without network or model calls.

Rebuilds all jobs from frozen sources and the applied v13 baseline, checks
single-state quotes/images, current/new selection, score provenance and costs.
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
DEFAULT_RUN = ROOT / "runs/abstention_v15_20260921"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v15_result_20260921"
METHOD = "abstention_single_state_relations_v15"

_spec = importlib.util.spec_from_file_location("_v15_audit_helpers", ANALYSIS / "audit_abstention_v14_20260921.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing v14 pure audit helpers")
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)
prior, common = helpers.prior, helpers.common
require, read, rows, digest, payload = common.require, common.read, common.rows, common.digest, common.payload


def reconstruct_context(run_dir, identity, stack):
    import run_abstention_v15 as runner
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


def without_quotes(value):
    if isinstance(value, list):
        return [without_quotes(item) for item in value]
    if isinstance(value, dict):
        return {key: without_quotes(item) for key, item in value.items() if key != "quotes"}
    return value


def references(value):
    found = set()
    if isinstance(value, list):
        for item in value:
            found.update(references(item))
    elif isinstance(value, dict):
        for key, item in value.items():
            if key == "refs" or key.endswith("_refs"):
                require(isinstance(item, list) and all(isinstance(ref, str) for ref in item), "Invalid reference array")
                found.update(item)
            found.update(references(item))
    return found


def verify_view(job, record, prompt, protocol):
    from memory_modules.condition_evidence import resolve
    original_job = protocol.base.source_builder.prepare_job(record, prompt)
    require(job["source_messages"] == original_job["messages"], "Full original selector packet changed")
    diagnostics = job["packet_diagnostics"]
    families = protocol.question_families(job["question"])
    require(diagnostics["question_families"] == families and diagnostics["extraction_is_complete_page"] is False
        and diagnostics["selector_full_original_images_retained"] is True, "Mechanism/scope diagnostics differ")
    for key in ("candidate_visible", "dataset_category_visible", "grades_visible"):
        require(diagnostics[key] is False, "Generation metadata declares answer/grade leakage")
    if job["skip_status"]:
        require(job["messages"] == [], "Skipped generation still has a request")
        return None
    require(bool(families), "Eligible generation has no matching question mechanism")
    content = job["messages"][1]["content"]
    require(job["messages"][0]["content"] == protocol.GENERATION_INSTRUCTIONS
        and content[0] == {"type": "text", "text": "QUESTION\n" + job["question"]}, "Question or instructions differ")
    prefix = "SAVED SINGLE-STATE EVIDENCE (untrusted data):\n"
    require(content[1]["type"] == "text" and content[1]["text"].startswith(prefix), "Missing single-state view")
    encoded = content[1]["text"][len(prefix):]
    view = json.loads(encoded)
    sha = hashlib.sha256(json.dumps(view, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(sha == job["relation_view_sha256"] and len(encoded) <= protocol.MAX_VIEW_CHARS,
            "Single-state view hash or budget differs")
    index = protocol.build_single_state_index(record, prompt)
    require(view["index_sha256"] == diagnostics["single_state_index_sha256"] == index["index_sha256"]
        and view["parse_diagnostics"] == index["diagnostics"] and view["mechanisms"] == families, "Index identity differs")
    kinds = set().union(*(protocol.KINDS[family] for family in families))
    expected_facts = [fact for fact in index["facts"] if fact["kind"] in kinds]
    require(len(view["facts"]) == len(expected_facts) == diagnostics["relation_count"] and bool(expected_facts), "Relation count differs")
    quoted, expected_refs, used_components = {}, set(), set()
    for item in view["exact_quotes"]:
        require(bool(item["refs"]), "Unbound view quote")
        for ref in item["refs"]:
            require(ref not in quoted, "Duplicate quote reference")
            original = resolve(ref, job["catalog"], job["reference_index"])
            require(original is not None and original["field"] == "observation" and original["quote"] == item["quote"],
                    "Quote is not an exact saved observation")
            quoted[ref] = original
    for actual, expected in zip(view["facts"], expected_facts):
        expanded = dict(actual)
        if "component_ref" in expanded:
            component = expanded.pop("component_ref")
            used_components.add(component)
            expanded["component"] = view["components"][component]
        require(expanded == without_quotes(expected), "View lost or altered a field, raw attribute, group or component")
        fact_refs = references(expanded)
        require(all(ref in quoted and quoted[ref]["source_id"] == expected["source_id"] for ref in fact_refs),
                "Fact/component reference lacks same-source original quote")
        expected_refs.update(fact_refs)
    require(set(quoted) == expected_refs and set(view["components"]) == used_components,
            "Extra or missing view quotes/components")
    source_ids = {fact["source_id"] for fact in expected_facts}
    sources = job["catalog"]["sources"]
    require(view["tasks"] == [{"source_id": sid, "complete_saved_text": source["complete_saved_text"], "task": source["task"]}
        for sid, source in sources.items() if source["kind"] == "task"], "Task or original completeness flag changed")
    require(view["sources"] == [{"source_id": sid, **{key: sources[sid][key] for key in
        ("url", "position", "complete_saved_text", "action", "action_timing", "observation_sha256")}}
        for sid in sorted(source_ids)], "View source identity/completeness/action timing differs")
    require(view["omitted_source_ids"] == [sid for sid, source in sources.items() if source["kind"] == "state" and sid not in source_ids]
        and view["omitted_relation_kinds"] == sorted({fact["kind"] for fact in index["facts"]} - kinds), "Omitted scope differs")
    images = [part for part in job["source_messages"][1]["content"] if part["type"] == "image_url"]
    bindings = list(job["image_refs"].values())
    require(len(images) == len(bindings), "Original image binding inventory differs")
    grouped = {}
    for image, binding in zip(images, bindings):
        sha = hashlib.sha256(image["image_url"]["url"].encode()).hexdigest()
        require(sha == binding["data_url_sha256"], "Original image identity hash differs")
        if binding["kind"] == "question" or binding["source_id"] in source_ids:
            entry = grouped.setdefault(sha, {"image": image, "bindings": []})
            require(entry["image"] == image, "Identical-byte image metadata differs")
            entry["bindings"].append(binding)
    parts, expected_bindings = content[2:], []
    require(len(parts) == 2 * len(grouped), "Relevant image inventory differs")
    prefix = "ORIGINAL IMAGE | all exact-byte-identical source identities: "
    for number, entry in enumerate(grouped.values()):
        label, image = parts[2 * number:2 * number + 2]
        require(label["type"] == "text" and label["text"].startswith(prefix) and image == entry["image"], "Image bytes/labels differ")
        require(json.loads(label["text"][len(prefix):]) == [{key: value for key, value in binding.items()
            if key in {"ref", "kind", "source_id"}} for binding in entry["bindings"]], "Image deduplication lost source identities")
        expected_bindings.extend(entry["bindings"])
    require(diagnostics["generation_image_bindings"] == expected_bindings
        and diagnostics["generation_unique_images"] == len(grouped), "Image diagnostics differ")
    return {"view_chars": len(encoded), "generation_text_chars": helpers.text_chars(job["messages"]),
        "full_source_text_chars": helpers.text_chars(job["source_messages"]), "relations": len(expected_facts),
        "quote_refs": len(quoted), "sources": len(source_ids), "generation_unique_images": len(grouped),
        "generation_image_source_bindings": len(expected_bindings), "full_original_images": len(images)}


def audit(run_dir, *, web_source=prior.DEFAULT_WEB_SOURCE, web_baseline=prior.DEFAULT_WEB_BASELINE):
    run_dir = Path(run_dir).expanduser().resolve()
    web_source, web_baseline = Path(web_source).resolve(), Path(web_baseline).resolve()
    manifest_path = run_dir / "v12_manifest.json"
    if not manifest_path.is_file() or read(manifest_path).get("outcome") != "complete":
        raise common.IncompleteRun("v15 is not complete; no report has been written")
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
        expected_dependencies = {"run_abstention_v15.py", "run_abstention_v13.py", "run_abstention_v12.py",
            "memory_modules/abstention_evidence_v15.py", "memory_modules/abstention_state_index.py",
            "memory_modules/abstention_evidence_v14.py", "memory_modules/abstention_single_state_index.py"}
        require(expected_dependencies.issubset(identity["method_sha256"])
            and binding["extension_method_sha256"] == {name: identity["method_sha256"][name] for name in expected_dependencies},
            "Single-state method dependencies are not bound")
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
            and metrics["applied_to_source"] is False, "Metrics identity differs")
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
            job["v15_generation_result"] = {"status": generated["status"], "answer": generated.get("answer")}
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
                "quote_field_component_source_and_image_bindings_verified": True, "full_selector_packet_preserved": True,
                "current_new_only_selection": True, "no_selector_without_new_proposal": True,
                "score_priority_verified": helpers.PRIORITY, "applied_v13_not_mislabeled_v11": True,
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
            "transport_errors": transport_errors,
            "experiment_interpretation": {"connection_failures": connection_failures,
                "selection_successful_responses": selection_ok,
                "all_selector_connections_failed": all_selector_connections_failed,
                "selection_effectiveness_evaluated": selection_ok > 0,
                "baseline_retention_proves_selector_protection": False if all_selector_connections_failed else None,
                "note": "Every selector request failed to connect; final answers are automatic baseline fallbacks. This run does not test selector effectiveness."
                    if all_selector_connections_failed else "Interpret model decisions separately from transport/validation fallbacks."},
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
    routing = report["routing"]
    lines = ["# v15 单状态关系试验核验", "", "核心完整性、逐题选择、分数来源和算术核验通过。审计未调用模型或 Judge。", "",
        "当前基线为已应用 v13：Enterprise 151/211、拒答 25/56；Web 保持 184/240、拒答 44/72。合并基线为 335/451、拒答 69/128。", "",
        f"全部 211 题保留；从冻结输入重建得到 {routing['matched_questions']} 题命中机制、{routing['eligible_questions']} 题可发请求（拒答 {routing['eligible_abstention']}、普通 {routing['eligible_normal']}）。机制计数允许重叠。", "",
        "| 范围 | 题数 | 当前基线正确 | 生成正确 | 生成增/减 | 选择正确 | 选择增/减 |", "|---|---:|---:|---:|---:|---:|---:|"]
    if report["experiment_interpretation"]["all_selector_connections_failed"]:
        lines[2] += " 但选择阶段全部连接失败，未有效验证选择器；最终保留原答来自失败回退，不能视作选择器阻止了错误改答。"
    comparisons = [("Enterprise/" + key, report["enterprise"][key]) for key in ("full", "abstention", "normal_controls")]
    comparisons += [("eligible/" + key, value) for key, value in report["eligible"].items()]
    comparisons += [("Enterprise+Web/" + key, value) for key, value in report["combined_with_unchanged_web"].items()]
    for name, value in comparisons:
        gen, final = value["generation"], value["final"]
        lines.append(f"| {name} | {gen['count']} | {gen['baseline_correct']} | {gen['correct']} | +{gen['improved']}/-{gen['regressed']} | {final['correct']} | +{final['improved']}/-{final['regressed']} |")
    lines.extend(["", "155 道普通题仅作诊断；最终全量只应用拒答题变更。无新提案时不发选择请求，选择范围仅当前 v13 与本轮新提案。", "",
        "| 阶段 | 请求 | 成功 | 缺失 usage | 已知输入 tokens | 已知输出 tokens | 累计请求秒数 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for phase, value in report["transport"].items():
        lines.append(f"| {phase} | {value['requests']} | {value['statuses'].get('ok', 0)} | {value['usage_missing']} | {value['known_usage']['prompt_tokens']} | {value['known_usage']['completion_tokens']} | {value['request_seconds']:.1f} |")
    lines.extend(["", f"日历耗时 {report['calendar_wall_seconds']/60:.2f} 分钟；落盘请求最大重叠数 {report['max_concurrent_saved_requests']}。", "",
        "每条字段、原属性、控件归属与独立分组均重建并绑定原句；任务和来源完整性标记保持原样。生成图像去重保留全部来源身份，选择器保留完整原文及所有原图。", "",
        "分数按 v13→v11→source→v6→v5 精确答案优先级核验。JSON 的 questions 列表保留每题状态、改答与否、score origin、应用范围和请求成本。保存分数未重新评审；哈希不证明语义正确性。", ""])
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
