#!/usr/bin/env python3
"""Audit completed v14 outputs offline against the applied v13 baseline.

The runner retains the compatibility filename v12_manifest.json. This audit
blocks network, model, credential and Judge entry points. It reconstructs both
stages, independently checks compact evidence and score provenance, and writes
separate reports only after every check passes. An incomplete run exits 2.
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
import re
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ANALYSIS = ROOT / "analysis"
DEFAULT_RUN = ROOT / "runs/abstention_v14_20260921"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v14_result_20260921"
METHOD = "abstention_compact_evidence_v14"
PRIOR_METHOD = "abstention_state_comparison_v13"
PRIORITY = ["v13", "v11", "source", "v6", "v5"]

_spec = importlib.util.spec_from_file_location("_v14_audit_prior", ANALYSIS / "audit_abstention_v13_20260921.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing v13 pure audit helpers")
prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior)
common = prior.common
require, read, rows, digest, payload = common.require, common.read, common.rows, common.digest, common.payload


def shared_lock(stack, directory):
    path = directory.parent / (directory.name + ".lock")
    if path.exists():
        import fcntl
        require(path.is_file() and not path.is_symlink(), "Invalid experiment lock")
        lock = stack.enter_context(path.open("rb"))
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise common.IncompleteRun("An experiment still holds its output lock") from exc


def reconstruct_context(run_dir, identity, stack):
    """Validate the frozen overlay and the complete runner identity, read only."""
    import run_abstention_v14 as runner
    forbidden = common.AuditError("Model, credentials and Judge calls are forbidden in this audit")
    for name in ("create_async_client", "load_credentials", "score_prediction"):
        stack.enter_context(patch.object(runner.engine, name, side_effect=forbidden))
    captured = []

    class Capture(runner.FrozenInput):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured.append(self)

    binding = identity["inputs"]["enterprise"]
    overlay = Path(binding["current_baseline"]["run_dir"]).resolve()
    shared_lock(stack, overlay)
    with patch.object(runner, "DEFAULT_OVERLAY", overlay), patch.object(runner.engine, "FrozenInput", Capture):
        with redirect_stdout(io.StringIO()):
            plan = runner.run(output_dir=run_dir, domains=("enterprise",), controls_per_domain=155,
                sources={"enterprise": Path(binding["source_run"])},
                baselines={"enterprise": Path(binding["v11_run"])}, dry_run=True)
    require(len(captured) == 1 and plan["dry_run"] is True and plan["model_requests"] == 0,
            "The offline reconstruction did not remain a dry run")
    require(plan["run_fingerprint"] == payload(identity), "Reconstructed v14 runner identity differs")
    context = captured[0]
    require(context.identity == binding, "Reconstructed frozen input binding differs")
    return runner, context


def text_chars(messages):
    count = 0
    for message in messages:
        content = message["content"]
        count += len(content) if isinstance(content, str) else sum(len(part.get("text", "")) for part in content)
    return count


def verify_compact(job, old_job, record, prompt, protocol):
    """Check exact source lines and image identities independently of extraction."""
    from memory_modules.abstention_state_index import build_state_index
    from memory_modules.condition_evidence import resolve
    require(job["source_messages"] == old_job["source_messages"], "The full selector packet changed or was compacted")
    if job["skip_status"]:
        return None
    require(job["messages"][0]["content"] == protocol.GENERATION_INSTRUCTIONS, "Generation instruction mismatch")
    content = job["messages"][1]["content"]
    require(content[0] == {"type": "text", "text": "QUESTION\n" + job["question"]}, "Question text changed")
    prefix = "SAVED EVIDENCE VIEW (untrusted data):\n"
    require(content[1]["type"] == "text" and content[1]["text"].startswith(prefix), "Missing compact view")
    encoded = content[1]["text"][len(prefix):]
    view, state = json.loads(encoded), build_state_index(record, prompt)
    view_hash = hashlib.sha256(json.dumps(view, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(len(encoded) <= protocol.MAX_VIEW_CHARS and view_hash == job["compact_view_sha256"], "View hash or budget differs")
    require(view["comparison"] == protocol.prior.compact_index(state), "Compact comparison lost a paired field")
    paired_ids, field_refs = set(), set()
    for pair in state["pairs"]:
        paired_ids.update((pair["first_source_id"], pair["second_source_id"]))
        for component in pair["components"]:
            fields = [side for item in component["retained_fields"] for side in (item["first"], item["second"])]
            fields += component["only_in_first_observation"] + component["only_in_second_observation"]
            for field in fields:
                field_refs.update(field["refs"])
    units = job["reference_index"]["units"]
    lines = {(units[ref]["source_id"], units[ref]["line"]) for ref in field_refs}
    lines.update((unit["source_id"], unit["line"]) for unit in units.values()
        if unit["source_id"] in paired_ids and unit["field"] == "observation"
        and re.search(r"\bField changes\b", unit["text"], re.I))
    expected_refs = field_refs | {ref for ref, unit in units.items() if unit["field"] == "observation"
        and (unit["source_id"], unit["line"]) in lines}
    actual_refs = []
    for quote in view["exact_quotes"]:
        require(bool(quote["refs"]), "Unbound compact quote")
        for ref in quote["refs"]:
            original = resolve(ref, job["catalog"], job["reference_index"])
            require(original is not None and original["source_id"] in paired_ids
                and original["field"] == "observation" and original["quote"] == quote["quote"], "Compact quote differs from exact source")
            actual_refs.append(ref)
    require(len(actual_refs) == len(set(actual_refs)) and set(actual_refs) == expected_refs,
            "Paired fields, unchanged values, change history or full-line chunks were dropped")
    sources = job["catalog"]["sources"]
    require(view["tasks"] == [{"source_id": sid, "complete_saved_text": source["complete_saved_text"], "task": source["task"]}
        for sid, source in sources.items() if source["kind"] == "task"], "Original task or completeness flag changed")
    require(view["source_directory"] == [{"source_id": sid, **{key: sources[sid][key]
        for key in ("position", "url", "action", "action_timing", "observation_sha256")}} for sid in sorted(paired_ids)],
        "Compact source identity or action timing changed")
    require(view["omitted_state_ids"] == [sid for sid, source in sources.items()
        if source["kind"] == "state" and sid not in paired_ids], "Omitted states not declared exactly")
    full_images = [part for part in job["source_messages"][1]["content"] if part["type"] == "image_url"]
    bindings = list(job["image_refs"].values())
    require(len(full_images) == len(bindings), "Full image inventory is unbound")
    grouped = {}
    for image, binding in zip(full_images, bindings):
        sha = hashlib.sha256(image["image_url"]["url"].encode()).hexdigest()
        require(sha == binding["data_url_sha256"], "Original image binding hash differs")
        if binding["kind"] == "question" or binding["source_id"] in paired_ids:
            item = grouped.setdefault(sha, {"image": image, "bindings": []})
            require(item["image"] == image, "Identical-byte images differ in request metadata")
            item["bindings"].append(binding)
    image_parts = content[2:]
    require(len(image_parts) == 2 * len(grouped), "Paired screenshot inventory differs")
    expected_bindings = []
    for index, item in enumerate(grouped.values()):
        label, image = image_parts[2 * index:2 * index + 2]
        prefix = "ORIGINAL IMAGE | all exact-byte-identical source identities: "
        require(label["type"] == "text" and label["text"].startswith(prefix) and image == item["image"],
                "Paired screenshot bytes or label changed")
        require(json.loads(label["text"][len(prefix):]) == [{key: value for key, value in binding.items()
            if key in {"ref", "kind", "source_id"}} for binding in item["bindings"]], "Image deduplication lost source identities")
        expected_bindings.extend(item["bindings"])
    diagnostics = job["packet_diagnostics"]
    require(diagnostics["generation_image_bindings"] == expected_bindings
        and diagnostics["generation_unique_images"] == len(grouped)
        and diagnostics["selector_full_original_images_retained"] is True
        and diagnostics["extraction_is_complete_page"] is False, "Compact image/scope diagnostics differ")
    for key in ("candidate_visible", "dataset_category_visible", "grades_visible", "current_answer_visible_in_generation"):
        require(diagnostics[key] is False, "Blind generation exposes answer or grade metadata")
    mutated_record = {**record, "response_raw": "AUDIT_OLD_ANSWER_SENTINEL", "response_parsed_boxed": "AUDIT_OLD_ANSWER_SENTINEL",
                      "score_bool": not record["score_bool"]}
    mutated_prompt = {**prompt, "answer_gold": "AUDIT_GOLD_SENTINEL", "is_abstention_problem": not prompt["is_abstention_problem"]}
    blinded = protocol.build_generation_job(mutated_record, mutated_prompt, "AUDIT_CURRENT_ANSWER_SENTINEL", domain="enterprise")
    require(blinded["messages"] == job["messages"], "Gold/category/old/current answer affects generation input")
    return {"v13_text_chars": text_chars(old_job["messages"]), "v14_text_chars": text_chars(job["messages"]),
        "v14_view_chars": len(encoded), "exact_quote_refs": len(actual_refs), "paired_sources": len(paired_ids),
        "v13_images": len(full_images), "v14_unique_images": len(grouped), "v14_image_source_bindings": len(expected_bindings)}


def expected_cached_score(context, runner, qid, answer):
    """Recompute cache precedence without relying on context.exact_score."""
    signature = runner.engine.judge_signature(context.args)
    names = ("evaluator_model", "evaluator_reasoning_effort", "evaluator_max_completion_tokens", "evaluator_timeout_seconds")

    def same(settings, url_sha):
        return ({key: settings.get(key) for key in names} == {key: signature[key] for key in names}
                and url_sha == payload(context.args.evaluator_base_url))

    if same(context.overlay_binding["reader_settings"], context.overlay_binding["evaluator_base_url_sha256"]):
        current = context.predictions[qid]
        if answer == current["answer"]:
            return current["score_bool"], "v13", context.overlay_root / "predictions.jsonl", context.overlay_files["predictions.jsonl"]
        cached = context.overlay_scores.get((qid, answer))
        if cached and cached[3] == payload(signature):
            return cached[0], "v13", cached[1], cached[2]
    settings = context.snapshots["v5"].identity["settings"]
    old = context.v11_predictions[qid]
    if answer == old["answer"] and same(settings, settings["evaluator_base_url_sha256"]):
        path = context.baseline / "predictions.jsonl"
        return old["score_bool"], "v11", path, context.bound[path]
    if answer == runner.engine.original_answer(context.records[qid]) and runner.engine.judge_signature(
            runner.engine.reader_args(context.saved_args)) == signature:
        path = context.source / "per_question.jsonl"
        return bool(context.records[qid]["score_bool"] and not context.records[qid]["is_unknown"]), "source", path, context.source_files[path.name]
    for name in ("v6", "v5"):
        snapshot = context.snapshots[name]
        settings, review = snapshot.identity["settings"], snapshot.reviews[qid]
        if not same(settings, settings["evaluator_base_url_sha256"]) or review.get("status") != "correction_proposed" or review.get("candidate_answer") != answer:
            continue
        path = snapshot.directory / "score_checkpoints" / (qid + ".json")
        cached = read(path)
        require(path in context.bound and cached["question_id"] == qid
            and cached["run_fingerprint"] == snapshot.fingerprint
            and cached["output_sha256"] == payload("\\boxed{" + answer + "}")
            and type(cached["score_bool"]) is bool, "Older exact-score binding differs")
        return cached["score_bool"], name, path, context.bound[path]
    return None


def score_binding(row, kind, run_dir, qid, fingerprint, context, runner, expected_paths):
    answer, score = row[kind + "_answer"], row[kind + "_score"]
    if answer == row["baseline_answer"]:
        require(score == row["baseline_score"] and row[kind + "_score_origin"] == "v13_unchanged",
                "Unchanged current-v13 answer grade/origin differs")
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
    require(context.exact_score(qid, answer) == expected, "Runtime score-cache priority differs from independent reconstruction")
    if expected is None:
        require(cached["origin"] == "new_judge" and "reused_from" not in cached
            and "reused_from_sha256" not in cached, "New Judge grade mislabeled as cache reuse")
    else:
        expected_score, origin, source, sha = expected
        require(cached["origin"] == origin and cached["score_bool"] == expected_score
            and Path(cached["reused_from"]).resolve() == source.resolve()
            and cached["reused_from_sha256"] == sha == digest(source), "Exact score reuse violated provenance or priority")
        if origin == "v11":
            require(answer == context.v11_predictions[qid]["answer"] and source == context.baseline / "predictions.jsonl",
                    "Applied v13 answer incorrectly labeled as v11")


def cost(calls):
    return {"requests": len(calls), "statuses": dict(Counter(event["status"] for event in calls)),
        "request_seconds": sum(event["duration_seconds"] for event in calls),
        "usage_missing": sum(event.get("usage") is None for event in calls),
        "known_usage": {key: sum((event.get("usage") or {}).get(key, 0) for event in calls)
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "duration_seconds": common.percentiles([event["duration_seconds"] for event in calls])}


def compare_costs(old_calls, new_calls):
    before, after = cost(old_calls), cost(new_calls)
    return {"v13": before, "v14": after,
        "request_seconds_change": after["request_seconds"] - before["request_seconds"],
        "request_seconds_ratio": after["request_seconds"] / before["request_seconds"] if before["request_seconds"] else None,
        "known_usage_change": {key: after["known_usage"][key] - before["known_usage"][key] for key in before["known_usage"]}}


def audit(run_dir, *, web_source=prior.DEFAULT_WEB_SOURCE, web_baseline=prior.DEFAULT_WEB_BASELINE):
    run_dir = Path(run_dir).expanduser().resolve()
    web_source, web_baseline = Path(web_source).resolve(), Path(web_baseline).resolve()
    manifest_path = run_dir / "v12_manifest.json"
    if not manifest_path.is_file() or read(manifest_path).get("outcome") != "complete":
        raise common.IncompleteRun("v14 is not complete; no report has been written")
    with ExitStack() as stack:
        stack.enter_context(patch("socket.socket.connect", side_effect=common.AuditError("Network is forbidden in this audit")))
        shared_lock(stack, run_dir)
        manifest, manifest_hash = read(manifest_path), digest(manifest_path)
        require(manifest["outcome"] == "complete" and manifest["invocations"][-1]["outcome"] == "complete"
            and bool(manifest["invocations"][-1]["completed_at_utc"]), "Run completion changed or is unbound")
        identity, fingerprint = manifest["identity"], manifest["fingerprint"]
        require(payload(identity) == fingerprint and identity["method"] == METHOD, "v14 method identity mismatch")
        require(identity["domains"] == ["enterprise"] and identity["controls_per_domain"] == 155
            and identity["stages"] == ["generation", "selection"], "Unexpected experiment scope")
        require(identity["prediction_policy"] == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic"
            and identity["current_baseline"] == "completed_v13_abs_only" and identity["cache_priority"] == PRIORITY,
            "Current baseline, cache priority or application policy differs")
        require(identity["runtime"] == {"concurrency": 8, "max_tokens": 16384, "request_timeout_seconds": 450,
            "response_body_limit_bytes": 33554432, "thinking": True, "sdk_retries": 0, "automatic_transport_retries": 0},
            "Runtime policy differs")
        require({name: sha for name, sha in common.tree(run_dir).items() if name != "v12_manifest.json"}
            == manifest["output_files"], "Completed output inventory/hash mismatch")
        extension = {"run_abstention_v14.py", "run_abstention_v13.py", "run_abstention_v12.py",
                     "memory_modules/abstention_evidence_v14.py", "memory_modules/abstention_state_index.py"}
        require(extension.issubset(identity["method_sha256"]), "Missing frozen method dependency")
        common.verify_receipt(ROOT, identity["method_sha256"])
        binding = identity["inputs"]["enterprise"]
        require(binding["extension_method_sha256"] == {name: identity["method_sha256"][name] for name in extension},
                "Extension input and method hashes differ")
        runner, context = reconstruct_context(run_dir, identity, stack)
        protocol = runner.protocol
        original, prompts, before = context.records, context.prompts, context.predictions
        source, old_dir, overlay = context.source, context.baseline, context.overlay_root
        absolute = {qid for qid, prompt in prompts.items() if prompt.get("is_abstention_problem") is True}
        normal = set(before) - absolute
        require(len(before) == 211 and len(absolute) == 56 and len(normal) == 155, "Enterprise cohort count mismatch")
        require(sum(value["score_bool"] for value in before.values()) == 151
            and sum(before[qid]["score_bool"] for qid in absolute) == 25, "Applied v13 baseline must be 151/211 and 25/56")
        require(binding["current_baseline"]["method"] == PRIOR_METHOD
            and binding["current_baseline"]["score_reuse_priority"] == PRIORITY
            and binding["selected"] == {qid: "abstention" if qid in absolute else "normal_control" for qid in before}
            and set(binding["generation_inputs"]) == set(before), "Current overlay or selected inventory differs")
        results, predictions = rows(run_dir / "candidate_results.jsonl", domain=True), rows(run_dir / "predictions.jsonl", domain=True)
        require(set(results) == set(predictions) == {("enterprise", qid) for qid in before}, "Expected exactly 211 Enterprise outputs")
        metrics = read(run_dir / "aggregated_metrics.json")
        require(metrics["method"] == METHOD and metrics["run_fingerprint"] == fingerprint and metrics["selected_total"] == 211
            and metrics["current_baseline"] == "completed_v13_abs_only" and metrics["score_reuse_priority"] == PRIORITY
            and metrics["applied_to_source"] is False, "Metrics identity/baseline differs")
        eligible, values, expected_scores = set(), [], set()
        events, old_events = {phase: [] for phase in identity["stages"]}, {phase: [] for phase in identity["stages"]}
        statuses = {phase: Counter() for phase in identity["stages"]}
        skips, compact, paired_rows, changed_uses = Counter(), [], [], 0
        old_fingerprint = context.overlay_fingerprint
        for qid in original:
            row, prediction, current = results["enterprise", qid], predictions["enterprise", qid], before[qid]
            group = "abstention" if qid in absolute else "normal_control"
            require(all(type(row[field]) is bool for field in ("selected", "baseline_score", "source_baseline_score",
                "generation_score", "final_score", "applied_score")) and row["selected"] is True and row["group"] == group,
                "Question grade/cohort metadata differs: " + qid)
            require(row["baseline_origin"] == "v13_applied_predictions"
                and (row["baseline_answer"], row["baseline_score"]) == (current["answer"], current["score_bool"]),
                "Question does not start from applied v13: " + qid)
            require((row["source_baseline_answer"], row["source_baseline_score"]) == (
                runner.engine.original_answer(original[qid]), bool(original[qid]["score_bool"] and not original[qid]["is_unknown"])),
                "Source answer/grade changed")
            job = protocol.build_generation_job(original[qid], prompts[qid], current["answer"], domain="enterprise")
            old_job = protocol.prior.build_generation_job(original[qid], prompts[qid], context.v11_predictions[qid]["answer"], domain="enterprise")
            require(job["input_sha256"] == binding["generation_inputs"][qid], "Generation identity differs: " + qid)
            view_check = verify_compact(job, old_job, original[qid], prompts[qid], protocol)
            if job["skip_status"]:
                skips[job["skip_status"]] += 1
            else:
                eligible.add(qid)
                compact.append({"question_id": qid, "group": group, **view_check})
            generated, calls = prior.stage("generation", run_dir, qid, job, fingerprint, protocol.parse_generation)
            events["generation"].extend(calls)
            statuses["generation"][generated["status"]] += 1
            proposed = generated.get("answer") if generated["status"] == "proposal" else None
            require(row["generation_status"] == generated["status"]
                and row["generation_answer"] == (proposed if proposed is not None else current["answer"]), "Generation checkpoint differs")
            job["v14_generation_result"] = {"status": generated["status"], "answer": generated.get("answer")}
            allowed = [current["answer"]] + ([proposed] if proposed is not None else [])
            gate = protocol.build_selection_job(job, allowed, current["answer"], domain="enterprise")
            require(set(gate["gate_answers"].values()) == set(allowed), "Selector introduced an older answer")
            if gate["messages"]:
                require(gate["messages"][1]["content"][:-1] == job["source_messages"][1]["content"],
                        "Selector lost original text or an image")
            if proposed is None:
                require(bool(gate["skip_status"]), "Selector opened without a new proposal")
            selected, selection_calls = prior.stage("selection", run_dir, qid, gate, fingerprint, protocol.parse_selection)
            require(proposed is not None or not selection_calls, "Selector requested without a new proposal")
            events["selection"].extend(selection_calls)
            statuses["selection"][selected["status"]] += 1
            answer = selected.get("answer") if selected["status"] == "selected" else current["answer"]
            require(row["selection_status"] == selected["status"] and row["final_answer"] == answer and answer in allowed,
                    "Selector answer/status differs")
            for phase, phase_job, phase_calls in (("generation", job, calls), ("selection", gate, selection_calls)):
                expected_request = runner.engine.explicit_request(context.args, phase_job["messages"])
                expected_request.pop("timeout", None)
                expected_request.update(expected_request.pop("extra_body", None) or {})
                expected_request["stream"] = True
                for event in phase_calls:
                    require(event["request_parameters"] == {key: value for key, value in expected_request.items() if key != "messages"}
                        and event["expected_request_json_sha256"] == payload(expected_request), "Recorded request differs from frozen settings")
            for kind in ("generation", "final"):
                changed_uses += int(row[kind + "_answer"] != current["answer"])
                score_binding(row, kind, run_dir, qid, fingerprint, context, runner, expected_scores)
            applied = (row["final_answer"], row["final_score"]) if qid in absolute else (current["answer"], current["score_bool"])
            scope = "abstention" if qid in absolute else "retained_v11_normal"
            require((row["applied_answer"], row["applied_score"]) == applied
                and (prediction["answer"], prediction["score_bool"]) == applied
                and type(prediction["score_bool"]) is bool and prediction["selected"] is True
                and row["application_scope"] == prediction["application_scope"] == scope, "Normal diagnostic proposal was applied or prediction differs")
            values.append(row)
            if qid in eligible:
                require(old_job["input_sha256"] == context.overlay_binding["generation_inputs"][qid], "v13 paired input differs")
                old_generated, old_calls = prior.stage("generation", overlay, qid, old_job, old_fingerprint, protocol.prior.parse_generation)
                old_proposed = old_generated.get("answer") if old_generated["status"] == "proposal" else None
                old_current = context.v11_predictions[qid]["answer"]
                old_job["v13_generation_result"] = {"status": old_generated["status"], "answer": old_generated.get("answer")}
                old_gate = protocol.prior.build_selection_job(old_job, [old_current] + ([old_proposed] if old_proposed is not None else []),
                                                              old_current, domain="enterprise")
                old_selected, old_selection_calls = prior.stage("selection", overlay, qid, old_gate, old_fingerprint, protocol.prior.parse_selection)
                old_events["generation"].extend(old_calls)
                old_events["selection"].extend(old_selection_calls)
                paired_rows.append({"question_id": qid, "group": group,
                    "generation": {**compare_costs(old_calls, calls), "v13_result": old_generated["status"], "v14_result": generated["status"]},
                    "selection": {**compare_costs(old_selection_calls, selection_calls), "v13_result": old_selected["status"], "v14_result": selected["status"]},
                    "selector_called_in_both": bool(old_selection_calls and selection_calls)})
        require(len(eligible) == 21 and len(eligible & absolute) == 8 and len(eligible & normal) == 13,
                "Expected 21 eligible questions: 8 abs and 13 normal")
        require(skips == {"no_reliable_same_object_comparison": 183, "no_saved_sources": 7}, "Source skip cohorts changed")
        recomputed = prior.cohorts(values)
        require(metrics["cohorts"] == {"enterprise": recomputed}, "Reported Enterprise score arithmetic differs")
        actual_scores = set((run_dir / "score_checkpoints").glob("*/*/*.json"))
        require(actual_scores == expected_scores and sum(metrics["score_calls"].values()) == changed_uses,
                "Score checkpoint inventory or score-use total differs")
        costs, intervals = {}, []
        for phase, calls in events.items():
            require(set((run_dir / phase).glob("*/*/result.json")) == {run_dir / phase / "enterprise" / qid / "result.json" for qid in before}
                and len(list((run_dir / phase).glob("*/*/attempt_*.json"))) == len(calls), "Stage result/attempt inventory mismatch")
            for event in calls:
                seconds = event["duration_seconds"]
                require(isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds >= 0, "Invalid request duration")
                end = common.timestamp(event["timestamp_utc"])
                intervals.extend(((end - seconds, 1), (end, -1)))
            costs[phase] = cost(calls)
            for key, value in metrics["transport"][phase].items():
                require(math.isclose(value, costs[phase][key], abs_tol=1e-7) if key == "request_seconds"
                    else value == costs[phase][key], "Transport arithmetic differs")
        overlap = maximum = 0
        for _, delta in sorted(intervals):
            overlap += delta
            maximum = max(maximum, overlap)
        require(maximum <= 8 and overlap == 0, "Recorded overlap exceeds global concurrency")
        web_manifest, _, web_prompts, web_before = prior.baseline("web", web_source, web_baseline)
        web_abs = {qid for qid, prompt in web_prompts.items() if prompt.get("is_abstention_problem") is True}
        require(len(web_before) == 240 and len(web_abs) == 72 and sum(r["score_bool"] for r in web_before.values()) == 184
            and sum(web_before[qid]["score_bool"] for qid in web_abs) == 44, "Web must remain 184/240 and 44/72")
        all_values = [{**row, "question_id": "enterprise:" + row["question_id"]} for row in values]
        all_values.extend({"question_id": "web:" + qid, "group": "abstention" if qid in web_abs else "normal_control",
            "baseline_score": current["score_bool"], "generation_score": current["score_bool"], "final_score": current["score_bool"]}
            for qid, current in web_before.items())
        combined = prior.cohorts(all_values)
        require(combined["full"]["final"]["baseline_correct"] == 335 and combined["full"]["final"]["count"] == 451
            and combined["abstention"]["final"]["baseline_correct"] == 69 and combined["abstention"]["final"]["count"] == 128,
            "Combined applied-v13 baseline denominator differs")
        eligible_groups = {name: {kind: common.comparison(subset, kind) for kind in ("generation", "final")}
            for name, subset in {"all_21": [r for r in values if r["question_id"] in eligible],
                "abstention_8": [r for r in values if r["question_id"] in eligible & absolute],
                "normal_13": [r for r in values if r["question_id"] in eligible & normal]}.items()}
        matched_selectors = {row["question_id"] for row in paired_rows if row["selector_called_in_both"]}
        paired_summary = {phase: compare_costs(old_events[phase], events[phase]) for phase in identity["stages"]}
        paired_summary["generation_and_selection"] = compare_costs(
            old_events["generation"] + old_events["selection"], events["generation"] + events["selection"])
        paired_summary["selection_called_in_both"] = {"questions": len(matched_selectors), **compare_costs(
            [event for event in old_events["selection"] if event["question_id"] in matched_selectors],
            [event for event in events["selection"] if event["question_id"] in matched_selectors])}
        for phase in identity["stages"]:
            paired_summary[phase]["paired_question_request_seconds_change"] = common.percentiles(
                [row[phase]["request_seconds_change"] for row in paired_rows])
        compact_totals = {key: sum(row[key] for row in compact) for key in compact[0] if key not in {"question_id", "group"}}
        compact_totals["text_chars_ratio"] = compact_totals["v14_text_chars"] / compact_totals["v13_text_chars"]
        context.verify()
        common.verify_receipt(web_source, web_manifest["identity"]["source_files"])
        common.verify_receipt(web_baseline, web_manifest["final_files"])
        common.verify_receipt(ROOT, identity["method_sha256"])
        require(digest(manifest_path) == manifest_hash and {name: sha for name, sha in common.tree(run_dir).items()
            if name != "v12_manifest.json"} == manifest["output_files"], "Completed experiment changed during audit")
        score_events = [read(path) for path in actual_scores]
        old_manifest = read(overlay / "v12_manifest.json")
        return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "verified_complete", "method": METHOD,
            "run_dir": str(run_dir), "manifest_filename": "v12_manifest.json", "run_fingerprint": fingerprint,
            "frozen_inputs": {"enterprise_source": str(source), "enterprise_v11": str(old_dir), "enterprise_applied_v13": str(overlay),
                              "web_source": str(web_source), "web_v11": str(web_baseline)},
            "current_baseline": {"method": PRIOR_METHOD, "run_fingerprint": old_fingerprint,
                "enterprise_correct": 151, "enterprise_count": 211, "enterprise_abstention_correct": 25,
                "enterprise_abstention_count": 56, "combined_correct": 335, "combined_count": 451,
                "combined_abstention_correct": 69, "combined_abstention_count": 128},
            "verification": {"output_files_verified": len(manifest["output_files"]), "method_files_verified": len(identity["method_sha256"]),
                "v13_overlay_files_verified": len(context.overlay_files), "runner_dry_run_identity_verified": True,
                "frozen_inputs_unchanged": True, "enterprise_predictions": 211, "normal_controls_diagnostic_only": 155,
                "reconstructed_v14_stage_inputs": 422, "reconstructed_v13_paired_stage_inputs": 42,
                "eligible_questions": 21, "eligible_abstention": 8, "eligible_normal": 13,
                "compact_quotes_task_completeness_and_paired_images_verified": True,
                "full_selector_packet_preserved": True, "generation_invariant_to_gold_labels_and_current_answers": True,
                "no_selector_requests_without_new_proposals": True, "selector_current_and_new_only": True,
                "score_reuse_priority_verified": PRIORITY, "v13_not_mislabeled_v11": True,
                "full_set_abs_only_application": True, "web_unchanged": True, "new_model_calls": 0, "new_judge_calls": 0},
            "enterprise": recomputed, "eligible": eligible_groups, "eligible_ids": sorted(eligible),
            "unchanged_web": {"count": 240, "correct": 184, "abstention_count": 72, "abstention_correct": 44},
            "combined_with_unchanged_web": {name: combined[name] for name in ("full", "abstention")},
            "generation_statuses": dict(statuses["generation"]), "selection_statuses": dict(statuses["selection"]),
            "source_skip_statuses": dict(skips), "compact_input_totals": compact_totals, "compact_inputs_by_question": compact,
            "transport": costs, "max_concurrent_saved_requests": maximum,
            "same_question_v13_v14_cost_comparison": {"questions": 21, "summary": paired_summary, "by_question": paired_rows,
                "interpretation": "Same eligible questions, changed generation prompts and applied current baseline; not a pure transport experiment. Selector proposals and call inventories can differ."},
            "calendar_wall_seconds": common.timestamp(manifest["completed_at_utc"]) - common.timestamp(manifest["invocations"][0]["timestamp"]),
            "v13_calendar_wall_seconds": common.timestamp(old_manifest["completed_at_utc"]) - common.timestamp(old_manifest["invocations"][0]["timestamp"]),
            "runtime_seconds_last_invocation": metrics["runtime_seconds_this_invocation"],
            "unique_score_checkpoints": len(actual_scores), "score_checkpoint_origins": dict(Counter(e["origin"] for e in score_events)),
            "score_uses_last_invocation": metrics["score_calls"],
            "limitations": ["Saved Judge grades are verified, not independently regraded; hashes do not prove semantic correctness.",
                "Full predictions apply only abstention changes; all 155 normal questions remain diagnostic controls.",
                "Only 21 source-eligible questions produce model requests. Web is unchanged from the frozen v11 baseline.",
                "Missing usage remains unknown; known-token totals are incomplete when usage is missing.",
                "Text characters and image counts measure input structure, not tokenizer usage.",
                "Paired costs include failures and interruptions; changed prompts and proposals prevent a pure transport conclusion.",
                "Input reconstruction verifies client records, not independent network capture."]}


def markdown(report):
    lines = ["# v14 紧凑证据试验核验", "", "完整性、输入重建和分数核算通过；审计未调用模型或 Judge。", "",
        "当前基线是已应用的 v13：Enterprise 151/211，拒答题 25/56。Web 保持 184/240、拒答题 44/72；合并基线为 335/451、拒答题 69/128。", "",
        "211 道 Enterprise 题全部保留在分母中；21 道具备可靠状态比较（8 拒答、13 普通）才发请求。155 道普通题的提案仅作诊断。", "",
        "| 范围 | 题数 | 当前基线正确 | 生成正确 | 生成增/减 | 选择正确 | 选择增/减 |", "|---|---:|---:|---:|---:|---:|---:|"]
    comparisons = [("Enterprise/" + key, report["enterprise"][key]) for key in ("full", "abstention", "normal_controls")]
    comparisons += [("eligible/" + key, value) for key, value in report["eligible"].items()]
    comparisons += [("Enterprise+Web/" + key, value) for key, value in report["combined_with_unchanged_web"].items()]
    for name, value in comparisons:
        gen, selected = value["generation"], value["final"]
        lines.append(f"| {name} | {gen['count']} | {gen['baseline_correct']} | {gen['correct']} | +{gen['improved']}/-{gen['regressed']} | {selected['correct']} | +{selected['improved']}/-{selected['regressed']} |")
    compact = report["compact_input_totals"]
    lines.extend(["", f"21 题生成输入文字合计由 {compact['v13_text_chars']:,} 降为 {compact['v14_text_chars']:,} 字符（比值 {compact['text_chars_ratio']:.3f}）；"
        f"图片由 {compact['v13_images']} 个降为 {compact['v14_unique_images']} 个，保留 {compact['v14_image_source_bindings']} 项原图身份绑定。字符数不等于 tokens。", "",
        "| 阶段 | 请求 | 成功 | 缺失 usage | 已知输入 tokens | 已知输出 tokens | 累计请求秒数 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for phase, value in report["transport"].items():
        lines.append(f"| {phase} | {value['requests']} | {value['statuses'].get('ok', 0)} | {value['usage_missing']} | {value['known_usage']['prompt_tokens']} | {value['known_usage']['completion_tokens']} | {value['request_seconds']:.1f} |")
    lines.extend(["", "| 同题成本 | v13 请求秒数 | v14 请求秒数 | 比值 |", "|---|---:|---:|---:|"])
    for phase in ("generation", "selection", "selection_called_in_both", "generation_and_selection"):
        value = report["same_question_v13_v14_cost_comparison"]["summary"][phase]
        ratio = value["request_seconds_ratio"]
        ratio_text = f"{ratio:.3f}" if ratio is not None else "N/A"
        lines.append(f"| {phase} | {value['v13']['request_seconds']:.1f} | {value['v14']['request_seconds']:.1f} | {ratio_text} |")
    lines.extend(["", "同题对比保留失败和 usage 缺失；提示词、当前基线和提案发生变化，不能将差异全归因于传输或输入长度。", "",
        f"日历耗时由 v13 的 {report['v13_calendar_wall_seconds'] / 60:.2f} 分钟变为 v14 的 {report['calendar_wall_seconds'] / 60:.2f} 分钟，落盘请求最大重叠数 {report['max_concurrent_saved_requests']}。生成累计请求秒数的下降不代表整轮墙钟耗时同比下降。", "",
        "已核验原任务及完整性标记、全部配对字段原句、去重图片的全部身份，以及选择器的完整原始包。选择器仅比较当前 v13 与本次新答案；无提案时不发请求。", "",
        "分数来源依次核验 v13→v11→source→v6→v5；新增答案才使用新 Judge。每题增减 ID、失败类型和配对成本见 JSON。保存的分数没有重新评审，哈希不证明语义正确性。", ""])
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
            "eligible": report["eligible"], "combined": report["combined_with_unchanged_web"]}, ensure_ascii=False, indent=2))
        return 0
    except common.IncompleteRun as exc:
        print(json.dumps({"status": "incomplete", "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 2
    except (common.AuditError, KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "audit_failed", "error_type": type(exc).__name__, "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
