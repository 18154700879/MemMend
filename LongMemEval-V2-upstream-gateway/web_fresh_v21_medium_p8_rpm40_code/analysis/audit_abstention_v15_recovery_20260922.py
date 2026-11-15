#!/usr/bin/env python3
"""Audit v15 network recovery offline, keeping reused results out of new cost.

Reuses the v15 audit's complete input, answer, score and cohort checks. Adds
exact recovery receipts and verifies that only old network failures are sent
again. Reports original, new and cumulative request cost separately. Does not
modify any run, call models or export an accepted answer baseline.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ANALYSIS = ROOT / "analysis"
DEFAULT_RUN = ROOT / "runs/abstention_v15_recovery_20260922"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v15_recovery_result_20260922"
METHOD = "abstention_single_state_relations_v15_network_recovery"
PRIORITY = ["v15", "v13", "v11", "source", "v6", "v5"]

_spec = importlib.util.spec_from_file_location("_v15_recovery_audit_base", ANALYSIS / "audit_abstention_v15_20260921.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing v15 pure audit helpers")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
helpers, prior, common = base.helpers, base.prior, base.common
require, read, digest, payload = common.require, common.read, common.digest, common.payload
_plain_stage = prior.stage
_plain_expected_score = helpers.expected_cached_score


def audit(run_dir, *, web_source=prior.DEFAULT_WEB_SOURCE, web_baseline=prior.DEFAULT_WEB_BASELINE):
    run_dir = Path(run_dir).expanduser().resolve()
    captured, receipts, fresh, timing_diagnostic = {}, {}, {}, {}

    def core_require(condition, message):
        if condition or message != "Saved request overlap exceeds runtime concurrency":
            return require(condition, message)
        # End timestamps use UTC while durations use time.monotonic(). Their
        # subtraction is a diagnostic, not an admission/concurrency trace.
        # Preserve the discrepancy instead of declaring a runtime violation or
        # rounding away the observed boundaries. All other checks stay strict.
        intervals = []
        for calls in fresh.values():
            for event in calls:
                end = common.timestamp(event["timestamp_utc"])
                intervals.extend(((end - event["duration_seconds"], 1), (end, -1)))
        active = peak = 0
        previous = None
        periods = []
        for stamp, delta in sorted(intervals):
            if previous is not None and active > 8:
                periods.append(stamp - previous)
            active += delta
            peak = max(peak, active)
            previous = stamp
        require(active == 0, "Unbalanced saved request interval endpoints")
        timing_diagnostic.update(configured_concurrency=8, reconstructed_peak=peak,
            periods_over_configured_concurrency=len(periods), overlap_seconds_total=sum(periods),
            longest_overlap_seconds=max(periods, default=0), actual_concurrency_violation_proven=False,
            interpretation="UTC end timestamps minus monotonic durations are not a concurrency admission trace; retain this discrepancy as an inconclusive timing diagnostic.")

    def reconstruct(destination, identity, stack):
        import run_abstention_v15_recovery as runner
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            stack.enter_context(patch.object(runner.engine, name, side_effect=common.AuditError(name + " forbidden in audit")))
        contexts = []

        class Capture(runner.FrozenInput):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                contexts.append(self)

        binding = identity["inputs"]["enterprise"]
        source = Path(binding["recovery_source"]["run_dir"]).resolve()
        overlay = Path(binding["current_baseline"]["run_dir"]).resolve()
        helpers.shared_lock(stack, source)
        helpers.shared_lock(stack, overlay)
        require("run_abstention_v15_recovery.py" in identity["method_sha256"]
            and binding["recovery_method_sha256"] == {"run_abstention_v15_recovery.py": identity["method_sha256"]["run_abstention_v15_recovery.py"]},
            "Recovery launcher is not bound to the manifest")
        with patch.object(runner, "DEFAULT_RECOVERY_SOURCE", source), patch.object(runner.previous, "DEFAULT_OVERLAY", overlay), \
             patch.object(runner.engine, "FrozenInput", Capture), redirect_stdout(io.StringIO()):
            plan = runner.run(output_dir=destination, domains=("enterprise",), controls_per_domain=155,
                sources={"enterprise": Path(binding["source_run"])}, baselines={"enterprise": Path(binding["v11_run"])}, dry_run=True)
        require(len(contexts) == 1 and plan["dry_run"] is True and plan["model_requests"] == 0
            and plan["run_fingerprint"] == payload(identity) and contexts[0].identity == binding,
            "Recovery identity reconstruction differs")
        captured.update(context=contexts[0], runner=runner)
        return runner, contexts[0]

    def expected_score(context, runner, qid, answer):
        signature = runner.engine.judge_signature(context.args)
        names = ("evaluator_model", "evaluator_reasoning_effort", "evaluator_max_completion_tokens", "evaluator_timeout_seconds")
        binding = context.recovery_binding
        same = ({key: binding["reader_settings"].get(key) for key in names} == {key: signature[key] for key in names}
                and binding["evaluator_base_url_sha256"] == payload(context.args.evaluator_base_url))
        if same:
            old = context.recovery_predictions[qid]
            if answer == old["answer"]:
                return old["score_bool"], "v15", context.recovery_root / "predictions.jsonl", context.recovery_files["predictions.jsonl"]
            cached = context.recovery_scores.get((qid, answer))
            if cached and cached[3] == payload(signature):
                return cached[0], "v15", cached[1], cached[2]
        return _plain_expected_score(context, runner, qid, answer)

    def stage(phase, directory, qid, job, fingerprint, parser):
        context = captured["context"]
        old = context.recovery_stages[phase, qid]
        identical = job["input_sha256"] == old["job"]["input_sha256"] and job["messages"] == old["job"]["messages"]
        if phase == "generation":
            require(identical, "Recovery changed a generation prompt")
        elif not identical:
            require(qid in context.recoverable_generation_ids, "Selector input changed without recovered generation")
        folder = directory / phase / "enterprise" / qid
        result = read(folder / "result.json")
        receipt_path = folder / "reuse_receipt.json"
        if identical and not old["recoverable"]:
            require(receipt_path.is_file() and not list(folder.glob("attempt_*.json")),
                    "A frozen non-network-failure result was resampled or lacks a reuse receipt")
            relative = str(old["result_path"].relative_to(context.recovery_root))
            expected = {"schema_version": 1, "run_fingerprint": fingerprint, "domain": "enterprise", "question_id": qid,
                "phase": phase, "input_sha256": job["input_sha256"], "messages_sha256": payload(job["messages"]),
                "source_run_dir": str(context.recovery_root), "source_run_fingerprint": context.recovery_fingerprint,
                "source_result": {"path": relative, "sha256": context.recovery_files[relative]},
                "source_attempts": {str(path.relative_to(context.recovery_root)): context.recovery_files[str(path.relative_to(context.recovery_root))]
                                    for path in old["attempt_paths"]},
                "source_result_status": old["result"]["status"], "source_transport_status": (old["terminal"] or {}).get("status"),
                "new_model_request": False, "kind": "frozen_non_network_failure_result"}
            receipt = read(receipt_path)
            require(receipt == expected, "Recovery reuse receipt does not exactly bind the frozen result/attempts")
            expected_result = {**old["result"], "run_fingerprint": fingerprint, "timestamp_utc": result.get("timestamp_utc"),
                "source_timestamp_utc": old["result"]["timestamp_utc"], "reused_from": str(old["result_path"]),
                "reused_from_sha256": context.recovery_files[relative], "reuse_receipt_sha256": digest(receipt_path)}
            require(result == expected_result and bool(result["timestamp_utc"]), "Reused result content or provenance differs")
            receipts[phase, qid] = receipt
            return result, []
        require(not receipt_path.exists() and "reused_from" not in result, "New result falsely declares frozen reuse")
        result, calls = _plain_stage(phase, directory, qid, job, fingerprint, parser)
        if phase == "generation":
            require(old["recoverable"] and qid in context.recoverable_generation_ids, "New generation is not an old network failure")
        if not job["skip_status"]:
            require(len(calls) == 1, "Recovery must make one new attempt for each requested phase/question")
        fresh[phase, qid] = calls
        return result, calls

    with patch.object(base, "METHOD", METHOD), patch.object(base, "reconstruct_context", reconstruct), \
         patch.object(base, "require", core_require), \
         patch.object(helpers, "PRIORITY", PRIORITY), patch.object(helpers, "expected_cached_score", expected_score), \
         patch.object(prior, "stage", stage):
        report = base.audit(run_dir, web_source=web_source, web_baseline=web_baseline)

    context = captured["context"]
    metrics = read(run_dir / "aggregated_metrics.json")
    require(metrics["transport_scope"] == "new_requests_only; frozen result reuse is reported separately",
            "New request cost incorrectly includes frozen reuse")
    reuse_summary = {phase: {"results": sum(key[0] == phase for key in receipts),
        "source_result_statuses": dict(Counter(receipt["source_result_status"] for key, receipt in receipts.items() if key[0] == phase)),
        "source_transport_statuses": dict(Counter(str(receipt["source_transport_status"]) for key, receipt in receipts.items() if key[0] == phase))}
        for phase in ("generation", "selection")}
    require(metrics["checkpoint_reuse"] == reuse_summary, "Reported reuse counts differ")
    expected_receipts = {run_dir / phase / "enterprise" / qid / "reuse_receipt.json" for phase, qid in receipts}
    require(set(run_dir.glob("*/*/*/reuse_receipt.json")) == expected_receipts, "Unexpected reuse receipt inventory")
    old_events, new_events = {"generation": [], "selection": []}, {"generation": [], "selection": []}
    for (phase, _), old in context.recovery_stages.items():
        old_events[phase].extend(read(path) for path in old["attempt_paths"])
    for (phase, _), calls in fresh.items():
        new_events[phase].extend(calls)
    resumed_ids = {qid for (phase, qid), calls in fresh.items() if phase == "generation" and calls}
    reused_terminal = {qid for (phase, qid), receipt in receipts.items() if phase == "generation" and receipt["source_result_status"] != "skipped"}
    reused_skips = {qid for (phase, qid), receipt in receipts.items() if phase == "generation" and receipt["source_result_status"] == "skipped"}
    require(resumed_ids == context.recoverable_generation_ids and len(resumed_ids) == 11
        and len(reused_terminal) == 39 and len(reused_skips) == 161
        and reused_terminal.isdisjoint(resumed_ids) and reused_skips.isdisjoint(resumed_ids)
        and resumed_ids | reused_terminal | reused_skips == set(context.records), "Recovery generation inventory differs from 11/39/161 plan")
    require("45d1e7f1" in reused_terminal and receipts["generation", "45d1e7f1"]["source_transport_status"] == "output_token_limit",
            "Original output-limit generation was not preserved")
    old_metrics = read(context.recovery_root / "aggregated_metrics.json")
    costs = {}
    for phase in ("generation", "selection"):
        old_cost = helpers.cost(old_events[phase])
        for key, value in old_metrics["transport"][phase].items():
            if key == "request_seconds":
                import math
                require(math.isclose(value, old_cost[key], abs_tol=1e-7), "Original v15 request seconds differ")
            else:
                require(value == old_cost[key], "Original v15 request cost differs")
        costs[phase] = {"original_v15": old_cost, "new_recovery": helpers.cost(new_events[phase]),
            "cumulative_including_original_failures": helpers.cost(old_events[phase] + new_events[phase])}
    for row in report["questions"]:
        qid = row["question_id"]
        row["generation_reused"] = ("generation", qid) in receipts
        row["selection_reused"] = ("selection", qid) in receipts
        row["original_generation_recoverable"] = context.recovery_stages["generation", qid]["recoverable"]
    report["frozen_inputs"]["enterprise_source_v15"] = str(context.recovery_root)
    report["recovery"] = {"source_run_dir": str(context.recovery_root), "source_run_fingerprint": context.recovery_fingerprint,
        "source_files_verified": len(context.recovery_files), "source_is_answer_baseline": False,
        "new_generation_questions": sorted(resumed_ids), "new_generation_count": 11,
        "reused_terminal_generations": 39, "reused_skipped_generations": 161,
        "original_output_limit_preserved": "45d1e7f1", "reuse_summary": reuse_summary,
        "cost_scope": "New costs exclude reused results. Cumulative costs include original failed HTTP attempts once.", "costs": costs}
    report["verification"].update(recovery_receipts_verified=len(receipts), no_completed_generation_resampled=True,
        only_network_failed_generation_requested=True, old_v15_unchanged=True, historical_attempts_not_copied=True,
        cumulative_costs_independently_recomputed=True,
        saved_timeline_concurrency_conclusive=not bool(timing_diagnostic))
    if timing_diagnostic:
        report["timing_diagnostic"] = timing_diagnostic
        report["limitations"].append("Raw reconstructed overlap exceeds eight briefly; UTC and monotonic clock differences prevent a conclusive concurrency inference. The original overlap values are retained without rounding or changing request costs.")
    report["limitations"].append("This is recovery of the same v15 experiment, not a fresh independent sample or an accepted answer-baseline export.")
    context.verify()
    manifest = read(run_dir / "v12_manifest.json")
    require({name: sha for name, sha in common.tree(run_dir).items() if name != "v12_manifest.json"} == manifest["output_files"],
            "Recovery output changed after core audit")
    return report


def markdown(report):
    text = base.markdown(report).replace("# v15 单状态关系试验核验", "# v15 网络恢复试验核验").replace(
        "分数按 v13→v11→source→v6→v5", "分数按 v15→v13→v11→source→v6→v5")
    lines = [text.rstrip(), "", "原 v15 输出保持冻结；39 个已终止生成和 161 个跳过结果通过精确 receipt 复用，没有新增 HTTP 尝试。仅 11 个原网络失败生成重新请求，原输出上限失败 `45d1e7f1` 保留。", "",
        "| 阶段 | 原 v15 请求 | 本次新请求 | 累计请求 | 原请求秒数 | 新请求秒数 | 累计请求秒数 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for phase, values in report["recovery"]["costs"].items():
        old, new, total = values["original_v15"], values["new_recovery"], values["cumulative_including_original_failures"]
        lines.append(f"| {phase} | {old['requests']} | {new['requests']} | {total['requests']} | {old['request_seconds']:.1f} | {new['request_seconds']:.1f} | {total['request_seconds']:.1f} |")
    lines.extend(["", "累计成本包含旧失败尝试，复用结果没有重复计费或冒充新 HTTP。相同 v15 答案评分可优先复用，但旧提案不会重新进入候选池。", "",
        "这是同一实验的网络恢复；审计报告不构成自动接受或导出新答案基线。", ""])
    if report.get("timing_diagnostic"):
        timing = report["timing_diagnostic"]
        lines.extend([f"时间诊断：UTC 结束时间减 monotonic 耗时重建出峰值 {timing['reconstructed_peak']}，超出配置 8 的边界重叠合计 {timing['overlap_seconds_total'] * 1000:.2f}ms，最长 {timing['longest_overlap_seconds'] * 1000:.2f}ms。混合时钟重建不是实际并发准入日志，不能据此认定并发违规；原值完整保留。", ""])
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
                    "Report overlaps frozen source or experiment outputs")
        common.atomic_text(paths[0], json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        common.atomic_text(paths[1], markdown(report))
        print(json.dumps({"status": report["status"], "json": str(paths[0]), "markdown": str(paths[1]),
            "new_generation_count": report["recovery"]["new_generation_count"], "reuse": report["recovery"]["reuse_summary"],
            "combined": report["combined_with_unchanged_web"]}, ensure_ascii=False, indent=2))
        return 0
    except common.IncompleteRun as exc:
        print(json.dumps({"status": "incomplete", "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 2
    except (common.AuditError, KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "audit_failed", "error_type": type(exc).__name__, "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
