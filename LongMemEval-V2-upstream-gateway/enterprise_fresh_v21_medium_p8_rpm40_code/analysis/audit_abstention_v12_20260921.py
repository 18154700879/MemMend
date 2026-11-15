#!/usr/bin/env python3
"""Audit completed v12 artifacts offline; write separate JSON and Markdown reports.

No model calls, regrading, credential loading, or edits to experiment inputs/results.
An incomplete run exits with status 2 and creates no report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
DEFAULT_RUN = ROOT / "runs/abstention_v12_20260921"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v12_result_20260921"
EXPECTED = {"enterprise": {"total": 211, "abstention": 56, "abstention_correct": 24},
            "web": {"total": 240, "abstention": 72, "abstention_correct": 44}}
METHOD = "abstention_evidence_v12"


class AuditError(RuntimeError):
    pass


class IncompleteRun(AuditError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def payload(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    require(path.is_file() and not path.is_symlink(), "Missing or linked file: " + str(path))
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path, *, domain=False):
    values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {(row["domain"], row["question_id"]) if domain else row["question_id"]: row for row in values}
    require(len(result) == len(values), "Duplicate prediction/result identifiers: " + str(path))
    return result


def tree(directory):
    require(directory.is_dir() and not directory.is_symlink(), "Missing or linked output directory")
    result = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink(), "Linked output artifact: " + str(path))
        if path.is_file():
            result[str(path.relative_to(directory))] = digest(path)
    return result


def verify_receipt(directory, receipt):
    require(isinstance(receipt, dict) and receipt, "Empty hash receipt")
    for name, expected in receipt.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe receipt path")
        require(digest(directory / relative) == expected, "Hash mismatch: " + str(directory / relative))


def timestamp(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, "Timestamp lacks a timezone")
    return result.timestamp()


def comparison(values, kind):
    field = kind + "_score"
    gain = [row["question_id"] for row in values if row[field] and not row["baseline_score"]]
    loss = [row["question_id"] for row in values if not row[field] and row["baseline_score"]]
    return {"count": len(values), "baseline_correct": sum(row["baseline_score"] for row in values),
        "correct": sum(row[field] for row in values),
        "accuracy": sum(row[field] for row in values) / len(values) if values else None,
        "improved": len(gain), "regressed": len(loss), "net_correct_change": len(gain) - len(loss),
        "improved_ids": gain, "regressed_ids": loss}


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}
    def quantile(p):
        index = (len(ordered) - 1) * p
        low, high = math.floor(index), math.ceil(index)
        return ordered[low] + (ordered[high] - ordered[low]) * (index - low)
    return {"n": len(values), "min": min(values), "p50": quantile(.5), "p95": quantile(.95), "max": max(values)}


def audit(run_dir):
    run_dir = Path(run_dir).expanduser().resolve()
    manifest_path = run_dir / "v12_manifest.json"
    if not manifest_path.is_file():
        raise IncompleteRun("v12 manifest is not available yet")
    manifest = read(manifest_path)
    if manifest.get("outcome") != "complete":
        raise IncompleteRun("v12 is not complete; current outcome=" + str(manifest.get("outcome")))
    with ExitStack() as stack:
        lock_path = run_dir.parent / (run_dir.name + ".lock")
        if lock_path.exists():
            import fcntl
            lock = stack.enter_context(lock_path.open("rb"))
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise IncompleteRun("The v12 process still holds its output lock") from exc
        manifest_hash = digest(manifest_path)
        identity, fingerprint = manifest["identity"], manifest["fingerprint"]
        require(payload(identity) == fingerprint and identity["method"] == METHOD, "v12 identity mismatch")
        require(set(identity["domains"]) == set(EXPECTED), "Expected both Enterprise and Web")
        require(identity["stages"] == ["generation", "selection"], "Unexpected v12 stages")
        require(identity["controls_per_domain"] == 12, "Expected 12 normal controls per domain")
        require(identity["prediction_policy"] == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic",
                "Unexpected prediction application policy")
        require(identity["runtime"] == {"concurrency": 8, "max_tokens": 16384, "request_timeout_seconds": 450,
            "response_body_limit_bytes": 33554432, "thinking": True, "sdk_retries": 0,
            "automatic_transport_retries": 0}, "Runtime policy differs from the planned experiment")
        require({name: sha for name, sha in tree(run_dir).items() if name != "v12_manifest.json"}
                == manifest["output_files"], "Completed v12 output inventory/hash mismatch")
        verify_receipt(ROOT, identity["method_sha256"])
        results, predictions = rows(run_dir / "candidate_results.jsonl", domain=True), rows(run_dir / "predictions.jsonl", domain=True)
        metrics = read(run_dir / "aggregated_metrics.json")
        require(metrics["method"] == METHOD and metrics["run_fingerprint"] == fingerprint, "Metrics identity mismatch")
        require(metrics["selected_total"] == 152, "Expected 152 diagnostic questions")
        baselines, expected_keys, source_checks, frozen_checks = {}, set(), 0, 0
        recomputed, selected_keys, expected_scores = {}, set(), set()
        for domain, expected in EXPECTED.items():
            binding = identity["inputs"][domain]
            source, baseline = Path(binding["source_run"]), Path(binding["v11_run"])
            require(set(binding["source_files"]) == {"per_question.jsonl", "prompt_rows.jsonl", "run_args.json"},
                    "Incomplete source binding")
            verify_receipt(source, binding["source_files"])
            verify_receipt(baseline, binding["v11_files_sha256"])
            source_checks += len(binding["source_files"]); frozen_checks += len(binding["v11_files_sha256"])
            full = read(baseline / "full_manifest.json")
            require(full["outcome"] == "complete" and payload(full["identity"]) == full["fingerprint"]
                    == binding["v11_fingerprint"], "Frozen v11 identity mismatch")
            require(full["identity"]["source_files"] == binding["source_files"], "Source and v11 bindings differ")
            source_rows, prompts, before = rows(source / "per_question.jsonl"), rows(source / "prompt_rows.jsonl"), rows(baseline / "predictions.jsonl")
            require(set(source_rows) == set(prompts) == set(before) and len(before) == expected["total"], "Source/v11 inventory mismatch")
            require(read(source / "run_args.json")["domain"] == domain, "Source domain mismatch")
            absolute = {qid for qid, prompt in prompts.items() if prompt.get("is_abstention_problem") is True}
            require(len(absolute) == expected["abstention"], "Abstention count mismatch")
            normal = set(before) - absolute
            controls = set(sorted(normal, key=lambda qid: payload([identity["control_seed"], domain, qid]))[:12])
            selection = {qid: "abstention" for qid in absolute}
            selection.update({qid: "normal_control" for qid in controls})
            require(binding["selected"] == selection, "Diagnostic selection differs from fixed hash sampling")
            require(set(binding["generation_inputs"]) == set(selection), "Generation input inventory differs")
            baselines[domain] = before
            domain_rows = []
            for qid in source_rows:
                old = before[qid]
                key = domain, qid; expected_keys.add(key)
                require(key in results and key in predictions, "Missing v12 output question")
                row, prediction = results[key], predictions[key]
                require(type(old["score_bool"]) is bool and isinstance(old["answer"], str), "Malformed v11 prediction")
                require(all(type(row[field]) is bool for field in ("selected", "baseline_score", "source_baseline_score",
                        "generation_score", "final_score", "applied_score")), "Non-boolean result grade")
                require((row["baseline_answer"], row["baseline_score"]) == (old["answer"], old["score_bool"]), "v11 baseline changed")
                require(row["source_baseline_score"] == bool(source_rows[qid]["score_bool"] and not source_rows[qid]["is_unknown"]),
                        "Source baseline grade mismatch")
                require(row["selected"] == (qid in selection) and row["group"] == selection.get(qid, "unselected_normal"), "Question cohort mismatch")
                if qid in selection:
                    selected_keys.add(key)
                    for phase, kind, accepted in (("generation", "generation", "proposal"), ("selection", "final", "selected")):
                        checkpoint = read(run_dir / phase / domain / qid / "result.json")
                        require(checkpoint["run_fingerprint"] == fingerprint and checkpoint["domain"] == domain
                                and checkpoint["question_id"] == qid and checkpoint["phase"] == phase, "Result checkpoint identity mismatch")
                        if phase == "generation":
                            require(checkpoint["input_sha256"] == binding["generation_inputs"][qid], "Generation input binding mismatch")
                        require(checkpoint["status"] == row[phase + "_status"], "Result checkpoint status mismatch")
                        answer = checkpoint.get("answer") if checkpoint["status"] == accepted else old["answer"]
                        require(row[kind + "_answer"] == answer, "Result/checkpoint answer mismatch")
                        if answer == old["answer"]:
                            require(row[kind + "_score"] == old["score_bool"], "Unchanged answer grade changed")
                        else:
                            output_hash = payload("\\boxed{" + answer + "}")
                            score_path = run_dir / "score_checkpoints" / domain / qid / (output_hash + ".json")
                            expected_scores.add(score_path)
                            score = read(score_path)
                            require(score["run_fingerprint"] == fingerprint and score["domain"] == domain
                                    and score["question_id"] == qid and score["output_sha256"] == output_hash
                                    and type(score["score_bool"]) is bool and score["score_bool"] == row[kind + "_score"],
                                    "Changed answer score is not bound to its checkpoint")
                            if "reused_from" in score:
                                require(digest(Path(score["reused_from"])) == score["reused_from_sha256"], "Reused score source changed")
                else:
                    require(all((row[kind + "_answer"], row[kind + "_score"]) == (old["answer"], old["score_bool"])
                            for kind in ("generation", "final")), "Unselected question changed")
                applied = (row["final_answer"], row["final_score"]) if qid in absolute else (old["answer"], old["score_bool"])
                require((row["applied_answer"], row["applied_score"]) == applied
                        and (prediction["answer"], prediction["score_bool"]) == applied, "Applied prediction differs from abs-only policy")
                require(type(prediction["score_bool"]) is bool and prediction["selected"] == row["selected"], "Malformed final prediction")
                require(row["application_scope"] == prediction["application_scope"]
                        == ("abstention" if qid in absolute else "retained_v11_normal"), "Prediction application scope mismatch")
                domain_rows.append(row)
            full_rows = [row if row["group"] == "abstention" else {**row,
                "generation_score": row["baseline_score"], "final_score": row["baseline_score"]} for row in domain_rows]
            subsets = {"full": full_rows, "abs_only_full_set": full_rows,
                "selected": [r for r in domain_rows if r["selected"]],
                "abstention": [r for r in domain_rows if r["group"] == "abstention"],
                "normal_controls": [r for r in domain_rows if r["group"] == "normal_control"]}
            recomputed[domain] = {name: {kind: comparison(values, kind) for kind in ("generation", "final")}
                                  for name, values in subsets.items()}
            require(recomputed[domain]["abstention"]["final"]["baseline_correct"] == expected["abstention_correct"], "Unexpected frozen abstention baseline")
        require(set(results) == set(predictions) == expected_keys and len(expected_keys) == 451, "Full output inventory differs")
        require(sum(row["baseline_score"] for row in results.values()) == 334, "Frozen full baseline must be 334/451")
        require(recomputed == metrics["cohorts"], "Reported cohort arithmetic differs from the saved grades")
        costs, request_trace = {}, []
        for phase in ("generation", "selection"):
            events, status_counts, by_question = [], Counter(), {}
            require({(path.parent.parent.name, path.parent.name) for path in (run_dir / phase).glob("*/*/result.json")}
                    == selected_keys, "Stage result inventory differs from the diagnostic cohort")
            for path in sorted((run_dir / phase).glob("*/*/attempt_*.json")):
                event = read(path); key = event["domain"], event["question_id"]
                require(key in selected_keys and event["run_fingerprint"] == fingerprint and event["phase"] == phase, "Request identity mismatch")
                require(key == (path.parent.parent.name, path.parent.name), "Request checkpoint path differs from its identity")
                result = read(path.parent / "result.json")
                require(event["input_sha256"] == result["input_sha256"], "Request/result input mismatch")
                parameters = event["request_parameters"]
                require(parameters["model"] == identity["inputs"][key[0]]["reader_settings"]["model"]
                        and parameters["max_tokens"] == 16384 and parameters["stream"] is True
                        and parameters["chat_template_kwargs"]["enable_thinking"] is True, "Saved request parameters differ")
                require(isinstance(event["duration_seconds"], (int, float)) and event["duration_seconds"] >= 0, "Invalid request duration")
                if event["status"] == "ok":
                    require(event["transport"]["complete"] is True and event["transport"]["done_marker"] is True
                            and event["finish_reason"] == "stop" and bool(event["response_raw"].strip()), "Incomplete request marked successful")
                events.append(event); status_counts[event["status"]] += 1
                by_question.setdefault(key, []).append(event)
                end = timestamp(event["timestamp_utc"])
                request_trace.extend(((end - event["duration_seconds"], 1), (end, -1)))
            for domain, qid in selected_keys:
                result = read(run_dir / phase / domain / qid / "result.json")
                attempts = by_question.get((domain, qid), [])
                finished = [event for event in attempts if event["status"] != "interrupted"]
                require([event["attempt"] for event in attempts] == list(range(1, len(attempts) + 1)), "Request attempt sequence differs")
                if result["status"] == "skipped":
                    require(not attempts, "Skipped question has model attempts")
                else:
                    require(len(finished) == 1 and attempts[-1] is finished[0], "Expected one terminal request, with only interrupted attempts before it")
                    require((finished[0]["status"] == "ok") == (result["status"] != "failed"), "Request/result success classification differs")
                    if result["status"] == "failed":
                        require(result["transport_status"] == finished[0]["status"], "Failure status differs from its request")
            recomputed_cost = {"requests": len(events), "statuses": dict(status_counts),
                "request_seconds": sum(event["duration_seconds"] for event in events),
                "usage_missing": sum(event.get("usage") is None for event in events),
                "known_usage": {key: sum((event.get("usage") or {}).get(key, 0) for event in events)
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens")}}
            reported = metrics["transport"][phase]
            require(all(reported[key] == value for key, value in recomputed_cost.items() if key != "request_seconds")
                    and math.isclose(reported["request_seconds"], recomputed_cost["request_seconds"], abs_tol=1e-7), "Reported transport cost differs")
            costs[phase] = {**recomputed_cost, "duration_seconds": percentiles([e["duration_seconds"] for e in events]),
                "result_statuses": dict(Counter(read(run_dir / phase / domain / qid / "result.json")["status"] for domain, qid in selected_keys))}
        overlap = maximum = 0
        for _, delta in sorted(request_trace):
            overlap += delta; maximum = max(maximum, overlap)
        require(maximum <= 8 and overlap == 0, "Saved request intervals violate global concurrency")
        score_paths = set((run_dir / "score_checkpoints").glob("*/*/*.json"))
        require(score_paths == expected_scores, "Score checkpoint inventory differs from the changed candidate answers")
        score_events = [read(path) for path in score_paths]
        combined_rows = [{**row, "question_id": row["domain"] + ":" + row["question_id"]} for row in results.values()]
        combined_full = [row if row["group"] == "abstention" else {**row,
            "generation_score": row["baseline_score"], "final_score": row["baseline_score"]} for row in combined_rows]
        combined = {name: {kind: comparison(values, kind) for kind in ("generation", "final")}
            for name, values in {"full": combined_full, "abstention": [r for r in combined_rows if r["group"] == "abstention"],
                "normal_controls": [r for r in combined_rows if r["group"] == "normal_control"]}.items()}
        require(digest(manifest_path) == manifest_hash, "Manifest changed during audit")
        for binding in identity["inputs"].values():
            verify_receipt(Path(binding["source_run"]), binding["source_files"])
        return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "method": METHOD, "run_dir": str(run_dir),
            "run_fingerprint": fingerprint, "status": "verified_complete",
            "frozen_inputs": {domain: {key: binding[key] for key in ("source_run", "v11_run")}
                              for domain, binding in identity["inputs"].items()},
            "verification": {"output_files_verified": len(manifest["output_files"]), "source_files_verified": source_checks,
                "frozen_v11_files_verified": frozen_checks, "full_prediction_count": 451, "selected_count": 152,
                "abstention_count": 128, "normal_control_count": 24, "normal_controls_applied": 0,
                "full_baseline_correct": 334, "source_unchanged": True, "score_arithmetic_matches": True,
                "new_model_calls": 0, "new_judge_calls": 0},
            "cohorts": recomputed, "combined": combined, "transport": costs,
            "max_concurrent_saved_requests": maximum,
            "calendar_wall_seconds": timestamp(manifest["completed_at_utc"]) - timestamp(manifest["invocations"][0]["timestamp"]),
            "runtime_seconds_last_invocation": metrics["runtime_seconds_this_invocation"],
            "unique_score_checkpoint_count": len(score_events),
            "unique_score_checkpoint_origins": dict(Counter(event["origin"] for event in score_events)),
            "score_uses_last_invocation": metrics["score_calls"],
            "limitations": ["Saved grades are audited; answers are not independently regraded.",
                "Usage totals include only requests with recorded usage; missing usage remains unknown.",
                "Request seconds are summed service time, not elapsed wall time. Calendar time includes interruptions.",
                "Generation and selector scores for normal controls are diagnostic; all normal full-set predictions retain v11.",
                "Saved request parameters and hashes are client records, not independent network capture."]}


def markdown(report):
    lines = ["# v12 拒答优化结果核验", "", "完整性与分数核算通过；本核验没有模型调用或重新评分。", "",
        "全量基线为 334/451。Enterprise 拒答基线为 24/56，Web 为 44/72。24 道普通控制题仅用于诊断，不改写全量普通题答案。", "",
        "| 范围 | 题数 | v11 正确 | 生成正确 | 生成增/减 | 选择正确 | 选择增/减 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for domain, cohorts in (*report["cohorts"].items(), ("combined", report["combined"])):
        for name in ("full", "abstention", "normal_controls"):
            gen, final = cohorts[name]["generation"], cohorts[name]["final"]
            lines.append(f"| {domain}/{name} | {gen['count']} | {gen['baseline_correct']} | {gen['correct']} | +{gen['improved']}/-{gen['regressed']} | {final['correct']} | +{final['improved']}/-{final['regressed']} |")
    lines.extend(["", "| 阶段 | 请求数 | 成功 | 缺失 usage | 已知输入 tokens | 已知输出 tokens | 请求总秒数 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for phase, cost in report["transport"].items():
        lines.append(f"| {phase} | {cost['requests']} | {cost['statuses'].get('ok', 0)} | {cost['usage_missing']} | {cost['known_usage']['prompt_tokens']} | {cost['known_usage']['completion_tokens']} | {cost['request_seconds']:.1f} |")
    lines.extend(["", f"总日历耗时：{report['calendar_wall_seconds'] / 60:.2f} 分钟；落盘请求最大重叠数：{report['max_concurrent_saved_requests']}。",
        "", "各题增减 ID、请求状态、耗时分位数和评分缓存来源见同名 JSON。请求总秒数是累计服务时间，缺失 usage 不按零消耗估计。",
        "", "这些是开发集结果；哈希与算术核验不等同于独立答案正确性评审。", ""])
    return "\n".join(lines)


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args()
    try:
        prefix = options.output_prefix.expanduser().resolve()
        require(prefix.is_relative_to(ANALYSIS.resolve()) and prefix != ANALYSIS.resolve(), "Audit reports must be inside analysis/")
        report = audit(options.run_dir)
        json_path, md_path = Path(str(prefix) + ".json"), Path(str(prefix) + ".md")
        protected = [Path(report["run_dir"]), *(Path(value) for binding in report["frozen_inputs"].values() for value in binding.values())]
        for path in (json_path, md_path):
            require(not path.is_symlink() and not any(path.resolve().is_relative_to(folder.resolve()) for folder in protected),
                    "Report overlaps an experiment output or frozen input")
        atomic_text(json_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        atomic_text(md_path, markdown(report))
        print(json.dumps({"status": report["status"], "json": str(json_path), "markdown": str(md_path),
                          "combined": report["combined"]}, ensure_ascii=False, indent=2))
        return 0
    except IncompleteRun as exc:
        print(json.dumps({"status": "incomplete", "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 2
    except (AuditError, KeyError, ValueError, TypeError, OSError) as exc:
        print(json.dumps({"status": "audit_failed", "error_type": type(exc).__name__, "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
