"""Inspect saved Web B1 SSE checkpoints. No arguments, network, or file writes.

Put this file beside the remote project's runs/ directory and run:
    python inspect_web_b1_sse_run.py
Use a separate filename; the running launcher (possibly test.py) is fingerprinted.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

RUN_NAME = (
    "upstream_gateway_web_prefilter_top10_20260901_130444"
    "_review_web_evidence_b1_sse_100k_20260917"
)
FOCUS_IDS = (
    "05cce9b3", "00aa905a", "07a0145f", "01f6e679",
    "07ab3723", "0a13e290", "0a4a47e6",
)
MAX_FAILURE_ROWS = 20


def mapping(value):
    return value if isinstance(value, dict) else {}


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def seconds(value):
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return result.replace(tzinfo=result.tzinfo or timezone.utc).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def stats(values):
    data = sorted(v for v in values if number(v) is not None)
    if not data:
        return {"n": 0}

    def quantile(p):
        index = (len(data) - 1) * p
        lo, hi = math.floor(index), math.ceil(index)
        return round(data[lo] + (data[hi] - data[lo]) * (index - lo), 3)

    return {"n": len(data), "min": quantile(0), "p50": quantile(.5),
            "p95": quantile(.95), "max": quantile(1)}


def attempt_key(event):
    return (seconds(event.get("timestamp_utc")) or 0,
            number(event.get("round")) or 0, number(event.get("attempt")) or 0)


def question_order(event):
    # ReviewStore increments attempts within each round, even after resume.
    # Prefer this ordering to wall-clock timestamps, which can move backwards.
    return (number(event.get("round")) or 0, number(event.get("attempt")) or 0,
            seconds(event.get("timestamp_utc")) or 0)


def compact(event):
    transport, http = mapping(event.get("transport")), mapping(event.get("http"))
    usage = mapping(event.get("usage"))
    upstream = mapping(transport.get("upstream_error"))
    return {
        "qid": event.get("question_id"), "round": event.get("round"),
        "attempt": event.get("attempt"), "ended_at_utc": event.get("timestamp_utc"),
        "status": event.get("status"), "retryable": event.get("retryable"),
        "seconds": number(event.get("duration_seconds")),
        "http_status": http.get("status"), "bytes": number(http.get("response_bytes")),
        "done": transport.get("done_marker"),
        "finish": event.get("finish_reason", transport.get("finish_reason")),
        "complete": transport.get("complete"),
        "final_chars": number(transport.get("content_chars")),
        "reasoning_chars": number(transport.get("reasoning_chars")),
        "usage": {k: number(usage.get(k)) for k in
                  ("prompt_tokens", "completion_tokens", "total_tokens")} if usage else None,
        "first_byte_s": number(transport.get("first_body_byte_seconds")),
        "first_final_s": number(transport.get("first_content_seconds")),
        "last_byte_s": number(transport.get("last_body_byte_seconds")),
        "malformed_events": number(transport.get("malformed_events")),
        "error_type": event.get("error_type"),
        "upstream_error_present": bool(upstream),
        "upstream_error_categories": upstream.get("message_categories", []),
    }


def group_stats(events):
    groups = defaultdict(list)
    for event in events:
        groups[str(event.get("status", "missing_status"))].append(event)
    return {status: {
        "attempts": len(rows), "questions": len({r["question_id"] for r in rows}),
        "duration_s": stats(r.get("duration_seconds") for r in rows),
        "body_bytes": stats(mapping(r.get("http")).get("response_bytes") for r in rows),
        "usage_missing": sum(not mapping(r.get("usage")) for r in rows),
        "zero_final_content": sum(mapping(r.get("transport")).get("content_chars") == 0
                                  for r in rows),
        "completion_tokens": stats(mapping(r.get("usage")).get("completion_tokens") for r in rows),
        "done_and_finish": dict(Counter(json.dumps([
            mapping(r.get("transport")).get("done_marker"), r.get("finish_reason")
        ]) for r in rows)),
    } for status, rows in sorted(groups.items())}


def inspect(run_dir):
    manifest_path = run_dir / "answer_review_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    identity = mapping(manifest.get("identity"))
    selected = mapping(identity.get("selected_inputs"))
    fingerprint = manifest.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint or not selected:
        raise ValueError("Manifest is missing fingerprint or selected_inputs")
    invocation = mapping((manifest.get("invocations") or [{}])[-1])
    started = seconds(invocation.get("timestamp"))
    errors = Counter()
    error_examples = []

    def read(path, qid):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            reason = type(exc).__name__
        else:
            if (isinstance(value, dict) and value.get("run_fingerprint") == fingerprint
                    and value.get("question_id") == qid and qid in selected
                    and value.get("input_sha256") == selected[qid]):
                return value
            reason = "checkpoint_identity_mismatch"
        errors[reason] += 1
        if len(error_examples) < 5:
            error_examples.append({"file": str(path.relative_to(run_dir)), "error": reason})
        return None

    checkpoint_dir = run_dir / "review_checkpoints"
    by_question = defaultdict(list)
    # Atomic checkpoint files can be read while the experiment is running.
    # Capture a path snapshot; attempts still in flight have no file yet.
    for path in sorted(checkpoint_dir.glob("*/round_*/attempt_*.json")):
        qid = path.parent.parent.name
        event = read(path, qid)
        if event is not None:
            by_question[qid].append(event)
    for rows in by_question.values():
        rows.sort(key=question_order)
    results = {}
    for path in sorted(checkpoint_dir.glob("*/result.json")):
        qid = path.parent.name
        value = read(path, qid)
        if value is not None:
            results[qid] = value
    events = sorted((e for rows in by_question.values() for e in rows), key=attempt_key)
    latest_events = [e for e in events if started is not None
                     and seconds(e.get("timestamp_utc")) is not None
                     and seconds(e["timestamp_utc"]) >= started]

    failures = []
    recovered_rounds = set()
    failed_rounds = set()
    for qid, rows in by_question.items():
        bad = [e for e in rows if e.get("status") != "ok"]
        for e in bad:
            key = (qid, e.get("round"))
            failed_rounds.add(key)
            if any(x.get("round") == e.get("round") and x.get("status") == "ok"
                   and question_order(x) > question_order(e) for x in rows):
                recovered_rounds.add(key)
        if bad:
            last = bad[-1]
            failures.append({**compact(last),
                "later_ok_in_same_round": any(x.get("round") == last.get("round")
                    and x.get("status") == "ok" and question_order(x) > question_order(last) for x in rows),
                "latest_attempt_status": rows[-1].get("status"),
                "saved_question_status": results.get(qid, {}).get("status"),
            })
    failures.sort(key=lambda e: seconds(e.get("ended_at_utc")) or 0, reverse=True)

    parameters = Counter()
    for event in events:
        p = mapping(event.get("request_parameters"))
        parameters[json.dumps({k: p.get(k) for k in
            ("model", "max_tokens", "max_completion_tokens", "stream")}, sort_keys=True)] += 1
    settings = mapping(identity.get("settings"))
    summary = {
        "run_dir": str(run_dir), "snapshot_at_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint": fingerprint,
        "method": identity.get("condition_review_method"),
        "manifest_settings": {k: settings.get(k) for k in (
            "model", "max_completion_tokens", "review_request_stream",
            "review_response_body_limit_bytes")},
        "latest_invocation": {k: invocation.get(k) for k in
            ("timestamp", "resume", "runtime_policy", "completed_at_utc")},
        "recorded_request_parameters": [{**json.loads(p), "attempts": n}
                                        for p, n in sorted(parameters.items())],
        "wire_request_verified_attempts": sum(e.get("wire_request_verified") is True for e in events),
        "selected_questions": len(selected),
        "questions_with_saved_attempts": len(by_question),
        "saved_question_statuses": dict(Counter(r.get("status") for r in results.values())),
        "saved_terminal_questions": sum(r.get("terminal") is True for r in results.values()),
        "questions_without_saved_result": len(set(selected) - set(results)),
        "saved_results_older_than_latest_attempt": sum(
            qid in by_question and (seconds(r.get("timestamp_utc")) or 0)
            < attempt_key(by_question[qid][-1])[0] for qid, r in results.items()),
        "saved_attempts_all_invocations": len(events),
        "attempts_ended_during_latest_invocation": len(latest_events) if started is not None else None,
        "failed_question_rounds": len(failed_rounds),
        "failed_question_rounds_with_later_ok": len(recovered_rounds),
        "all_invocations_by_status": group_stats(events),
        "latest_invocation_status_counts": dict(Counter(e.get("status") for e in latest_events)),
        "ignored_checkpoint_counts": dict(errors), "ignored_checkpoint_examples": error_examples,
        "notes": [
            "仅统计读取时已落盘的调用；正在生成的请求尚未计入，不能作为全量失败率。",
            "这是运行中的文件快照；result.json 可能来自上次执行，或晚于本次读取的 attempt 快照。",
            "failed_question_rounds_with_later_ok 按同题同轮统计传输恢复，不代表证据校验通过。",
            "recorded_request_parameters 是构造请求的记录；wire_request_verified=false 时不是抓包证明。",
            "字符数和 SSE 字节数不能换算成模型 token；usage 缺失表示未知。",
            "未打印题目、答案、原始响应或凭证；脚本没有网络调用，也不修改任何文件。",
        ],
    }
    focus = []
    for qid in FOCUS_IDS:
        rows, result = by_question.get(qid, []), results.get(qid, {})
        focus.append({"qid": qid, "saved_question_status": result.get("status"),
            "terminal": result.get("terminal"), "saved_result_time": result.get("timestamp_utc"),
            "saved_attempts": len(rows), "omitted_older_attempts": max(0, len(rows) - 4),
            "latest_attempts": [compact(e) for e in rows[-4:]]})
    return summary, failures, focus


def main():
    run_dir = Path(__file__).resolve().parent / "runs" / RUN_NAME
    if not (run_dir / "answer_review_manifest.json").is_file():
        raise SystemExit("未找到本次 SSE 运行。请把脚本放在远端项目根目录，与 runs 同级。\n"
                         "预期目录：" + str(run_dir))
    try:
        summary, failures, focus = inspect(run_dir)
    except (OSError, ValueError, TypeError) as exc:
        raise SystemExit("无法读取运行清单，错误类型：" + type(exc).__name__) from None
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n每题最近一次非 ok 调用（最多 %d 题；包括后续已恢复的题）：" % MAX_FAILURE_ROWS)
    for row in failures[:MAX_FAILURE_ROWS]:
        print(json.dumps(row, ensure_ascii=False))
    print("\n所贴七道题的最近调用（每行一题）：")
    for row in focus:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
