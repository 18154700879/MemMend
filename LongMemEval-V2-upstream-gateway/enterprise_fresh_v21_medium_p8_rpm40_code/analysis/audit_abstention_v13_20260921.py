#!/usr/bin/env python3
"""Verify a completed v13 experiment offline and write separate audit reports.

The inherited manifest is named v12_manifest.json, but must identify v13.
An incomplete run exits with code 2 and creates no report. No model or Judge is
called; current source files, frozen baselines and experiment outputs are read.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ANALYSIS = ROOT / "analysis"
DEFAULT_RUN = ROOT / "runs/abstention_v13_20260921"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v13_result_20260921"
DEFAULT_WEB_SOURCE = ANALYSIS / "imported_web_full_v11_128k_c8_20260921/runs/upstream_gateway_web_prefilter_top10_20260901_130444"
DEFAULT_WEB_BASELINE = ANALYSIS / "imported_web_full_v11_128k_c8_20260921/runs/web_full_v11_v5_128k_c8_20260921"
METHOD = "abstention_state_comparison_v13"

_spec = importlib.util.spec_from_file_location("_v13_audit_common", ANALYSIS / "audit_abstention_v12_20260921.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing v12 pure audit helpers")
common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(common)
require, read, rows, digest, payload = common.require, common.read, common.rows, common.digest, common.payload


def baseline(domain, source, directory):
    manifest = read(directory / "full_manifest.json")
    identity = manifest["identity"]
    require(manifest["outcome"] == "complete" and payload(identity) == manifest["fingerprint"], "Invalid frozen " + domain + " baseline")
    require(identity["method"] == domain + "_full_saved_evidence_v11_v5_128k_c8", "Wrong frozen baseline method")
    common.verify_receipt(ROOT, identity["method_sha256"])
    common.verify_receipt(source, identity["source_files"])
    common.verify_receipt(directory, manifest["final_files"])
    original, prompts = rows(source / "per_question.jsonl"), rows(source / "prompt_rows.jsonl")
    predictions, combined = rows(directory / "predictions.jsonl"), rows(directory / "candidate_results.jsonl")
    require(set(original) == set(prompts) == set(predictions) == set(combined) == set(identity["selected_ids"]), "Frozen inventory mismatch")
    require(read(source / "run_args.json")["domain"] == domain, "Source domain mismatch")
    for qid, prediction in predictions.items():
        row = combined[qid]
        answer = row["candidate_answer"] if row.get("candidate_score") is not None else row["baseline_answer"]
        score = row["candidate_score"] if row.get("candidate_score") is not None else row["baseline_score"]
        require(type(prediction["score_bool"]) is bool and isinstance(prediction["answer"], str)
                and (prediction["answer"], prediction["score_bool"]) == (answer, score), "Frozen effective answer/grade mismatch")
    return manifest, original, prompts, predictions


def stage(phase, run_dir, qid, job, fingerprint, parser):
    directory = run_dir / phase / "enterprise" / qid
    result = read(directory / "result.json")
    expected = {"run_fingerprint": fingerprint, "domain": "enterprise", "question_id": qid,
                "phase": phase, "input_sha256": job["input_sha256"]}
    require(all(result.get(key) == value for key, value in expected.items()), "Stage result identity mismatch")
    attempts = [read(path) for path in sorted(directory.glob("attempt_*.json"))]
    require([event["attempt"] for event in attempts] == list(range(1, len(attempts) + 1)), "Attempt sequence mismatch")
    for event in attempts:
        require(all(event.get(key) == value for key, value in expected.items()), "Attempt identity mismatch")
        require(event["messages_sha256"] == payload(job["messages"]), "Saved request messages differ from reconstructed v13 input")
    if job["skip_status"]:
        require(not attempts and result["status"] == "skipped" and result["answer"] is None
                and result["skip_status"] == job["skip_status"], "Ineligible question was requested or mislabeled")
    else:
        completed = [event for event in attempts if event["status"] != "interrupted"]
        require(len(completed) == 1 and attempts[-1] is completed[0], "Expected one terminal attempt with only interruptions before it")
        event = completed[0]
        if event["status"] == "ok":
            require(event["transport"]["complete"] is True and event["transport"]["done_marker"] is True
                    and event["finish_reason"] == "stop" and bool(event["response_raw"].strip()), "Incomplete response marked successful")
            parsed = parser(event["response_raw"], job)
            require(all(result.get(key) == value for key, value in parsed.items()), "Reparsed result differs from checkpoint")
        else:
            require(result["status"] == "failed" and result["answer"] is None
                    and result["transport_status"] == event["status"], "Failure result differs from its attempt")
    return result, attempts


def score_binding(row, kind, run_dir, qid, fingerprint, expected_paths):
    answer, score = row[kind + "_answer"], row[kind + "_score"]
    if answer == row["baseline_answer"]:
        require(score == row["baseline_score"], "Unchanged answer has a changed grade")
        return
    output_hash = payload("\\boxed{" + answer + "}")
    path = run_dir / "score_checkpoints/enterprise" / qid / (output_hash + ".json")
    expected_paths.add(path)
    cached = read(path)
    require(cached["run_fingerprint"] == fingerprint and cached["domain"] == "enterprise"
            and cached["question_id"] == qid and cached["output_sha256"] == output_hash
            and type(cached["score_bool"]) is bool and cached["score_bool"] == score, "Candidate grade/checkpoint mismatch")
    if "reused_from" in cached:
        require(digest(Path(cached["reused_from"])) == cached["reused_from_sha256"], "Reused grade source changed")


def cohorts(values):
    full = [row if row["group"] == "abstention" else {**row,
        "generation_score": row["baseline_score"], "final_score": row["baseline_score"]} for row in values]
    return {name: {kind: common.comparison(subset, kind) for kind in ("generation", "final")}
        for name, subset in {"full": full, "abs_only_full_set": full, "selected": values,
            "abstention": [row for row in values if row["group"] == "abstention"],
            "normal_controls": [row for row in values if row["group"] == "normal_control"]}.items()}


def audit(run_dir, *, web_source=DEFAULT_WEB_SOURCE, web_baseline=DEFAULT_WEB_BASELINE):
    run_dir = Path(run_dir).expanduser().resolve()
    web_source, web_baseline = Path(web_source).resolve(), Path(web_baseline).resolve()
    manifest_path = run_dir / "v12_manifest.json"
    if not manifest_path.is_file():
        raise common.IncompleteRun("The compatible v12_manifest.json is not available yet")
    if read(manifest_path).get("outcome") != "complete":
        raise common.IncompleteRun("v13 is not complete; no report has been written")
    with ExitStack() as stack:
        stack.enter_context(patch("socket.socket.connect", side_effect=common.AuditError("Network is forbidden in this audit")))
        lock_path = run_dir.parent / (run_dir.name + ".lock")
        if lock_path.exists():
            import fcntl
            lock = stack.enter_context(lock_path.open("rb"))
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise common.IncompleteRun("The experiment still holds its output lock") from exc
        manifest = read(manifest_path)
        manifest_hash = digest(manifest_path)
        require(manifest["outcome"] == "complete", "Run changed during audit startup")
        identity, fingerprint = manifest["identity"], manifest["fingerprint"]
        require(payload(identity) == fingerprint and identity["method"] == METHOD, "v13 identity mismatch")
        require(identity["domains"] == ["enterprise"] and identity["controls_per_domain"] == 155
                and identity["stages"] == ["generation", "selection"], "Unexpected diagnostic scope")
        require(identity["prediction_policy"] == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic", "Unexpected full-set application policy")
        require(identity["runtime"] == {"concurrency": 8, "max_tokens": 16384, "request_timeout_seconds": 450,
            "response_body_limit_bytes": 33554432, "thinking": True, "sdk_retries": 0, "automatic_transport_retries": 0}, "Runtime policy mismatch")
        require({name: sha for name, sha in common.tree(run_dir).items() if name != "v12_manifest.json"}
                == manifest["output_files"], "Completed output inventory or hash mismatch")
        extension = {"run_abstention_v12.py", "run_abstention_v13.py",
                     "memory_modules/abstention_evidence_v13.py", "memory_modules/abstention_state_index.py"}
        require(extension.issubset(identity["method_sha256"]), "Missing v13 method dependencies")
        common.verify_receipt(ROOT, identity["method_sha256"])
        binding = identity["inputs"]["enterprise"]
        require(binding["extension_method_sha256"] == {name: identity["method_sha256"][name] for name in extension}, "Input extension dependency hashes differ")
        source, old_dir = Path(binding["source_run"]), Path(binding["v11_run"])
        common.verify_receipt(source, binding["source_files"])
        common.verify_receipt(old_dir, binding["v11_files_sha256"])
        old_manifest, original, prompts, before = baseline("enterprise", source, old_dir)
        require(old_manifest["fingerprint"] == binding["v11_fingerprint"]
                and old_manifest["identity"]["source_files"] == binding["source_files"], "Enterprise baseline binding differs")
        absolute = {qid for qid, prompt in prompts.items() if prompt.get("is_abstention_problem") is True}
        normal = set(before) - absolute
        require(len(before) == 211 and len(absolute) == 56 and len(normal) == 155, "Enterprise cohort count mismatch")
        require(sum(row["score_bool"] for row in before.values()) == 150
                and sum(before[qid]["score_bool"] for qid in absolute) == 24, "Enterprise baseline must be 150/211 and 24/56")
        require(binding["selected"] == {qid: "abstention" if qid in absolute else "normal_control" for qid in before}, "Not all Enterprise questions were selected")
        require(set(binding["generation_inputs"]) == set(before), "Generation inventory mismatch")
        results, predictions = rows(run_dir / "candidate_results.jsonl", domain=True), rows(run_dir / "predictions.jsonl", domain=True)
        require(set(results) == set(predictions) == {("enterprise", qid) for qid in before}, "v13 must have exactly 211 Enterprise outputs")
        metrics = read(run_dir / "aggregated_metrics.json")
        require(metrics["method"] == METHOD and metrics["run_fingerprint"] == fingerprint
                and metrics["selected_total"] == 211, "Metrics identity mismatch")
        from memory_modules import abstention_evidence_v13 as protocol
        require(protocol.METHOD == METHOD, "Imported v13 protocol identity differs")
        eligible, values, expected_scores = set(), [], set()
        events = {"generation": [], "selection": []}
        generation_statuses, selection_statuses, skip_statuses = Counter(), Counter(), Counter()
        for qid in original:
            row, prediction, old = results["enterprise", qid], predictions["enterprise", qid], before[qid]
            require(all(type(row[field]) is bool for field in ("selected", "baseline_score", "source_baseline_score",
                    "generation_score", "final_score", "applied_score")), "Non-boolean result grade")
            require(row["selected"] is True and row["group"] == ("abstention" if qid in absolute else "normal_control"), "Wrong result cohort")
            require((row["baseline_answer"], row["baseline_score"]) == (old["answer"], old["score_bool"]), "Frozen baseline changed")
            require(row["source_baseline_score"] == bool(original[qid]["score_bool"] and not original[qid]["is_unknown"]), "Source grade mismatch")
            job = protocol.build_generation_job(original[qid], prompts[qid], old["answer"], domain="enterprise")
            require(job["input_sha256"] == binding["generation_inputs"][qid], "Reconstructed generation input differs")
            if job["skip_status"]:
                skip_statuses[job["skip_status"]] += 1
            else:
                eligible.add(qid)
            generated, attempts = stage("generation", run_dir, qid, job, fingerprint, protocol.parse_generation)
            events["generation"].extend(attempts)
            generation_statuses[generated["status"]] += 1
            require(row["generation_status"] == generated["status"], "Generation status differs")
            proposed = generated.get("answer") if generated["status"] == "proposal" else None
            require(row["generation_answer"] == (proposed if proposed is not None else old["answer"]), "Generation answer differs")
            job["v13_generation_result"] = {"status": generated["status"], "answer": generated.get("answer")}
            allowed = [old["answer"]] + ([proposed] if proposed is not None else [])
            gate = protocol.build_selection_job(job, allowed, old["answer"], domain="enterprise")
            require(set(gate["gate_answers"].values()) == set(allowed), "Selector introduced an older candidate")
            if proposed is None:
                require(bool(gate["skip_status"]), "Selector opened without a new proposal")
            selected, attempts = stage("selection", run_dir, qid, gate, fingerprint, protocol.parse_selection)
            require(proposed is not None or not attempts, "Selector made a request without a new proposal")
            events["selection"].extend(attempts)
            selection_statuses[selected["status"]] += 1
            require(row["selection_status"] == selected["status"], "Selection status differs")
            answer = selected.get("answer") if selected["status"] == "selected" else old["answer"]
            require(row["final_answer"] == answer and answer in allowed, "Selector output is outside current/new answers")
            for kind in ("generation", "final"):
                score_binding(row, kind, run_dir, qid, fingerprint, expected_scores)
            applied = (row["final_answer"], row["final_score"]) if qid in absolute else (old["answer"], old["score_bool"])
            scope = "abstention" if qid in absolute else "retained_v11_normal"
            require((row["applied_answer"], row["applied_score"]) == applied
                    and (prediction["answer"], prediction["score_bool"]) == applied, "Full prediction violates abs-only application")
            require(prediction["selected"] is True and type(prediction["score_bool"]) is bool
                    and row["application_scope"] == prediction["application_scope"] == scope, "Prediction application metadata differs")
            values.append(row)
        require(len(eligible) == 21 and len(eligible & absolute) == 8 and len(eligible & normal) == 13, "Expected 21 eligible questions: 8 abs and 13 normal")
        recomputed = cohorts(values)
        require(metrics["cohorts"] == {"enterprise": recomputed}, "Reported score arithmetic differs")
        actual_scores = set((run_dir / "score_checkpoints").glob("*/*/*.json"))
        require(actual_scores == expected_scores, "Score checkpoint inventory mismatch")
        costs, intervals = {}, []
        for phase, calls in events.items():
            expected_results = {run_dir / phase / "enterprise" / qid / "result.json" for qid in before}
            require(set((run_dir / phase).glob("*/*/result.json")) == expected_results, "Stage result inventory mismatch")
            require(len(list((run_dir / phase).glob("*/*/attempt_*.json"))) == len(calls), "Unexpected attempt files")
            for event in calls:
                parameters = event["request_parameters"]
                require(parameters["model"] == binding["reader_settings"]["model"] and parameters["max_tokens"] == 16384
                        and parameters["stream"] is True and parameters["chat_template_kwargs"]["enable_thinking"] is True, "Recorded generation parameters differ")
                require(isinstance(event["duration_seconds"], (int, float)) and event["duration_seconds"] >= 0, "Invalid request duration")
                end = common.timestamp(event["timestamp_utc"])
                intervals.extend(((end - event["duration_seconds"], 1), (end, -1)))
            cost = {"requests": len(calls), "statuses": dict(Counter(e["status"] for e in calls)),
                "request_seconds": sum(e["duration_seconds"] for e in calls), "usage_missing": sum(e.get("usage") is None for e in calls),
                "known_usage": {key: sum((e.get("usage") or {}).get(key, 0) for e in calls)
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens")}}
            reported = metrics["transport"][phase]
            require(all(reported[key] == value for key, value in cost.items() if key != "request_seconds")
                    and math.isclose(reported["request_seconds"], cost["request_seconds"], abs_tol=1e-7), "Transport cost differs")
            costs[phase] = {**cost, "duration_seconds": common.percentiles([e["duration_seconds"] for e in calls])}
        overlap = maximum = 0
        for _, delta in sorted(intervals):
            overlap += delta; maximum = max(maximum, overlap)
        require(maximum <= 8 and overlap == 0, "Recorded request overlap exceeds eight")
        web_manifest, _, web_prompts, web_before = baseline("web", web_source, web_baseline)
        web_abs = {qid for qid, prompt in web_prompts.items() if prompt.get("is_abstention_problem") is True}
        require(len(web_before) == 240 and len(web_abs) == 72
                and sum(row["score_bool"] for row in web_before.values()) == 184
                and sum(web_before[qid]["score_bool"] for qid in web_abs) == 44, "Unchanged Web baseline must be 184/240 and 44/72")
        all_values = [{**row, "question_id": "enterprise:" + row["question_id"]} for row in values]
        all_values.extend({"question_id": "web:" + qid, "group": "abstention" if qid in web_abs else "normal_control",
            "baseline_score": old["score_bool"], "generation_score": old["score_bool"], "final_score": old["score_bool"]}
            for qid, old in web_before.items())
        combined = cohorts(all_values)
        require(combined["full"]["final"]["baseline_correct"] == 334 and combined["full"]["final"]["count"] == 451
                and combined["abstention"]["final"]["baseline_correct"] == 68
                and combined["abstention"]["final"]["count"] == 128, "Combined baseline denominator mismatch")
        eligible_groups = {name: {kind: common.comparison(subset, kind) for kind in ("generation", "final")}
            for name, subset in {"all_21": [r for r in values if r["question_id"] in eligible],
                "abstention_8": [r for r in values if r["question_id"] in eligible & absolute],
                "normal_13": [r for r in values if r["question_id"] in eligible & normal]}.items()}
        common.verify_receipt(source, binding["source_files"])
        common.verify_receipt(web_source, web_manifest["identity"]["source_files"])
        common.verify_receipt(ROOT, identity["method_sha256"])
        require(digest(manifest_path) == manifest_hash, "Manifest changed during audit")
        score_events = [read(path) for path in actual_scores]
        return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "verified_complete", "method": METHOD,
            "run_dir": str(run_dir), "manifest_filename": "v12_manifest.json", "run_fingerprint": fingerprint,
            "frozen_inputs": {"enterprise_source": str(source), "enterprise_v11": str(old_dir),
                              "web_source": str(web_source), "web_v11": str(web_baseline)},
            "verification": {"output_files_verified": len(manifest["output_files"]), "source_files_verified": 6,
                "method_files_verified": len(identity["method_sha256"]), "source_unchanged": True,
                "enterprise_predictions": 211, "normal_controls_diagnostic_only": 155,
                "reconstructed_generation_and_selection_inputs": 422, "eligible_questions": 21,
                "eligible_abstention": 8, "eligible_normal": 13,
                "no_selector_requests_without_new_proposals": True, "selector_current_and_new_only": True,
                "full_set_abs_only_application": True, "web_unchanged": True, "new_model_calls": 0, "new_judge_calls": 0},
            "enterprise": recomputed, "eligible": eligible_groups, "eligible_ids": sorted(eligible),
            "unchanged_web": {"count": 240, "correct": 184, "abstention_count": 72, "abstention_correct": 44},
            "combined_with_unchanged_web": {name: combined[name] for name in ("full", "abstention")},
            "generation_statuses": dict(generation_statuses), "selection_statuses": dict(selection_statuses),
            "source_skip_statuses": dict(skip_statuses), "transport": costs, "max_concurrent_saved_requests": maximum,
            "calendar_wall_seconds": common.timestamp(manifest["completed_at_utc"]) - common.timestamp(manifest["invocations"][0]["timestamp"]),
            "runtime_seconds_last_invocation": metrics["runtime_seconds_this_invocation"],
            "unique_score_checkpoints": len(actual_scores), "score_checkpoint_origins": dict(Counter(e["origin"] for e in score_events)),
            "score_uses_last_invocation": metrics["score_calls"],
            "limitations": ["Saved grades are verified, not independently regraded.",
                "All 155 normal Enterprise questions are controls; their diagnostic changes are not applied to full predictions.",
                "Only the 21 questions with reliable saved comparison pairs are eligible for model generation.",
                "Web is merged from its frozen v11 baseline, not rerun or taken from v12 candidates.",
                "Missing token usage remains unknown. Summed request seconds differ from elapsed calendar time.",
                "Reconstructed inputs and hashes verify client records, not independent network capture."]}


def markdown(report):
    lines = ["# v13 同记录状态比较试验核验", "", "完整性、输入重建和分数核算通过。未调用模型或重新评分。", "",
        "Enterprise 基线 150/211，其中拒答题 24/56。211 题中仅 21 题有可靠状态比较：8 拒答题、13 普通题。全部 155 道普通题只作诊断。", "",
        "| 范围 | 题数 | 基线正确 | 生成正确 | 生成增/减 | 选择正确 | 选择增/减 |", "|---|---:|---:|---:|---:|---:|---:|"]
    comparisons = [("Enterprise/" + key, report["enterprise"][key]) for key in ("full", "abstention", "normal_controls")]
    comparisons += [("eligible/" + key, value) for key, value in report["eligible"].items()]
    comparisons += [("Enterprise+Web/" + key, value) for key, value in report["combined_with_unchanged_web"].items()]
    for name, value in comparisons:
        gen, selected = value["generation"], value["final"]
        lines.append(f"| {name} | {gen['count']} | {gen['baseline_correct']} | {gen['correct']} | +{gen['improved']}/-{gen['regressed']} | {selected['correct']} | +{selected['improved']}/-{selected['regressed']} |")
    lines.extend(["", "Web 保持 v11 的 184/240，其中拒答题 44/72；两域合并基线为 334/451、拒答基线 68/128。全量合并只应用 Enterprise 拒答题变更。", "",
        "| 阶段 | 请求 | 成功 | 缺失 usage | 已知输入 tokens | 已知输出 tokens | 累计请求秒数 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for phase, cost in report["transport"].items():
        lines.append(f"| {phase} | {cost['requests']} | {cost['statuses'].get('ok', 0)} | {cost['usage_missing']} | {cost['known_usage']['prompt_tokens']} | {cost['known_usage']['completion_tokens']} | {cost['request_seconds']:.1f} |")
    lines.extend(["", f"日历耗时 {report['calendar_wall_seconds'] / 60:.2f} 分钟；落盘请求最大重叠数 {report['max_concurrent_saved_requests']}。",
        "", "已逐题核验：无新 proposal 时没有 selector 请求；选择器只接收当前 v11 与本次新答案。生成/选择状态、各题增减 ID 和成本详见 JSON。",
        "", "这些是开发试验结果；保存的 Judge 分数不是独立人工正确性评审。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--web-source", type=Path, default=DEFAULT_WEB_SOURCE)
    parser.add_argument("--web-baseline", type=Path, default=DEFAULT_WEB_BASELINE)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args()
    try:
        prefix = options.output_prefix.expanduser().resolve()
        require(prefix.is_relative_to(ANALYSIS.resolve()) and prefix != ANALYSIS.resolve(), "Audit reports must stay inside analysis/")
        report = audit(options.run_dir, web_source=options.web_source, web_baseline=options.web_baseline)
        paths = Path(str(prefix) + ".json"), Path(str(prefix) + ".md")
        protected = [Path(report["run_dir"]), *(Path(value) for value in report["frozen_inputs"].values())]
        for path in paths:
            require(not path.is_symlink() and not any(path.resolve().is_relative_to(folder.resolve()) for folder in protected), "Report would overlap protected experiment files")
        common.atomic_text(paths[0], json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        common.atomic_text(paths[1], markdown(report))
        print(json.dumps({"status": report["status"], "json": str(paths[0]), "markdown": str(paths[1]),
            "eligible": report["eligible"], "combined": report["combined_with_unchanged_web"]}, ensure_ascii=False, indent=2))
        return 0
    except common.IncompleteRun as exc:
        print(json.dumps({"status": "incomplete", "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 2
    except (common.AuditError, KeyError, ValueError, TypeError, OSError) as exc:
        print(json.dumps({"status": "audit_failed", "error_type": type(exc).__name__, "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
