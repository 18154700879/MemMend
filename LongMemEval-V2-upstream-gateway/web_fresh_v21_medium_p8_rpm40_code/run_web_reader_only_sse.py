"""Replay every saved Web Reader prompt over SSE; no retrieval or B1 review.

Save in the project root and run without arguments. The original Reader model,
thinking setting, sampling parameters, output budget and messages are retained.
Only transport/runtime changes: SSE, four workers, bounded retries. Results and
scores use a separate directory and resume automatically.
"""
from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE_NAME = "upstream_gateway_web_prefilter_top10_20260901_130444"
OUTPUT_NAME = SOURCE_NAME + "_reader_original_sse_c4_20260917"
CONCURRENCY = 4
REQUEST_TIMEOUT_SECONDS = 600
TRANSPORT_ATTEMPTS = 2
RETRY_DELAY_SECONDS = 2
MAX_BODY_BYTES = 64 * 1024 * 1024
METHOD = "saved_original_reader_sse_v1"


def bootstrap():
    keys = Path(os.environ.get("KEYS_FILE", ROOT / "keys_pool/set_keys.sh"))
    if not keys.is_absolute():
        keys = ROOT / keys
    if not keys.is_file():
        raise SystemExit("Missing keys_pool/set_keys.sh (or KEYS_FILE).")
    command = r'''
set +x
set -euo pipefail
if ! source "$1" >/dev/null 2>&1; then
  set +x
  echo 'ERROR: failed to load Reader/Judge credentials' >&2
  exit 1
fi
set +x
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec "$2" "$3" --bootstrapped
'''
    result = subprocess.run(
        ["bash", "-c", command, "web-reader-only", str(keys),
         sys.executable, str(Path(__file__).resolve())], cwd=ROOT,
    )
    raise SystemExit(result.returncode)


def transport_policy():
    return {
        "method": METHOD, "stream": True, "concurrency": CONCURRENCY,
        "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
        "upstream_deadline_seconds_reported": 500,
        "transport_attempts_per_invocation": TRANSPORT_ATTEMPTS,
        "retry_delay_seconds": RETRY_DELAY_SECONDS, "sdk_retries": 0,
        "response_body_limit_bytes": MAX_BODY_BYTES,
        "requires_stop_and_done_and_nonempty_content": True,
        "generation_parameters": "source_run_args_unchanged",
        "evidence_policy": "original_saved_messages_including_analysis_and_images",
        "retrieval_calls": 0, "b1_review_calls": 0,
        "failed_generation_policy": "empty_answer_scored_false_no_original_answer_fallback",
    }


def retryable(result):
    if result.get("complete") or result.get("status") in {
        "output_token_limit", "reasoning_only", "empty_model_content", "stream_not_returned",
    }:
        return False
    categories = (result.get("upstream_error") or {}).get("message_categories", [])
    if "context_or_request_limit" in categories or "authentication_or_permission" in categories:
        return False
    status = result.get("http_status")
    if isinstance(status, int) and status >= 400:
        return status in {408, 409, 429} or status >= 500
    return True


def percentiles(values):
    values = sorted(v for v in values if type(v) in (int, float) and math.isfinite(v))
    if not values:
        return {"count": 0}

    def at(p):
        index = p * (len(values) - 1)
        low, high = math.floor(index), math.ceil(index)
        return round(values[low] + (values[high] - values[low]) * (index - low), 3)

    return {"count": len(values), "min": at(0), "p50": at(.5), "p95": at(.95), "max": at(1)}


async def generate_reader_outputs(args, prompt_rows, *, output_dir, on_output=None):
    from tqdm import tqdm
    from evaluation import harness
    from evaluation import probe_review_http as common
    from evaluation.prompt_checkpoints import payload_sha256
    from evaluation.qa_eval_metrics import extract_boxed_answer, is_unknown
    from evaluation.review_reader import ReviewStore, token_sum
    from memory_modules.credential_pool import load_credentials

    manifest = json.loads((output_dir / "reader_replay_manifest.json").read_text(encoding="utf-8"))
    store = ReviewStore(output_dir / "reader_transport_checkpoints", manifest["fingerprint"])
    original_client = harness.create_async_client(
        args.base_url, args.api_keys_env, args.api_key_env, args.api_key_file, args.timeout_seconds,
    )
    client = original_client.with_options(max_retries=0)
    secrets = tuple(load_credentials(keys_env=args.api_keys_env, single_env=args.api_key_env))
    semaphore = asyncio.Semaphore(args.reader_max_concurrent_requests)
    tasks = []

    async def run_one(row):
        async with semaphore:
            job = {"question_id": row["question_id"], "input_sha256": payload_sha256(row["messages"])}
            old = store.attempts(job, 1)
            event = next((item for item in old if item.get("status") == "ok"), None)
            if event is None:
                request = common.build_reader_request(args, row["messages"])
                request.pop("timeout", None)
                request.update(request.pop("extra_body", None) or {})
                request["stream"] = True
                for attempt in range(TRANSPORT_ATTEMPTS):
                    number = len(old) + attempt + 1
                    path = store.root / job["question_id"] / "round_1" / f"attempt_{number:06d}.json"
                    harness.require(not path.exists(), "Refusing to overwrite a Reader transport attempt")
                    started = time.monotonic()
                    result, text = await common.probe_one(
                        client, args, row["messages"], streaming=True,
                        timeout=args.timeout_seconds, secrets=secrets,
                    )
                    complete = result.get("complete") is True and bool(text.strip())
                    event = {
                        "status": "ok" if complete else result["status"],
                        "retryable": retryable(result), "round": 1, "attempt": number,
                        "messages_sha256": job["input_sha256"],
                        "duration_seconds": time.monotonic() - started,
                        "timestamp_utc": harness.utc_now_iso(),
                        "response_raw": text if complete else "",
                        "usage": result.get("usage"), "finish_reason": result.get("finish_reason"),
                        "error_type": result.get("error_type"),
                        "request_parameters": {k: v for k, v in request.items() if k != "messages"},
                        "expected_request_json_sha256": payload_sha256(request),
                        "wire_request_verified": False,
                        "transport": {k: result.get(k) for k in (
                            "status", "complete", "http_status", "content_type", "body_bytes",
                            "done_marker", "finish_reason", "content_chars", "reasoning_chars",
                            "sse_events", "malformed_events", "headers_seconds",
                            "first_body_byte_seconds", "first_content_seconds", "first_reasoning_seconds",
                            "last_body_byte_seconds", "elapsed_seconds", "upstream_error",
                        )},
                    }
                    # Persist before retry or cancellation. Incomplete content never
                    # becomes an answer, even if it contains valid boxed markup.
                    store.save(path, job, event)
                    if result["status"] == "interrupted":
                        raise asyncio.CancelledError
                    if event["status"] == "ok":
                        break
                    print("[reader-sse] " + json.dumps({
                        "question_id": job["question_id"], "attempt": number,
                        "status": event["status"], "duration_seconds": event["duration_seconds"],
                        "finish_reason": event["finish_reason"],
                        "content_chars": result.get("content_chars"),
                        "reasoning_chars": result.get("reasoning_chars"),
                    }), file=sys.stderr, flush=True)
                    if not event["retryable"]:
                        break
                    if attempt + 1 < TRANSPORT_ATTEMPTS:
                        await asyncio.sleep(RETRY_DELAY_SECONDS)
            attempts = store.attempts(job, 1)
            response_raw = event["response_raw"] if event["status"] == "ok" else ""
            parsed = extract_boxed_answer(response_raw)
            output = {
                "response_raw": response_raw, "response_parsed_boxed": parsed,
                "is_unknown": is_unknown(parsed), "usage": token_sum([a.get("usage") for a in attempts]),
                "reader_diagnostics": {
                    "status": "ok" if response_raw.strip() else "failed", "attempts": len(attempts),
                    "transport": "sse", "thinking_setting": args.reader_enable_thinking,
                    "attempts_without_usage": sum(a.get("usage") is None for a in attempts),
                    "known_usage_includes_failed_attempts": True,
                    "request_statuses": dict(Counter(a["status"] for a in attempts)),
                    "request_seconds_all_attempts": sum(a["duration_seconds"] for a in attempts),
                    "failures": [{k: a.get(k) for k in
                        ("attempt", "status", "duration_seconds", "finish_reason", "error_type", "usage")}
                        for a in attempts if a["status"] != "ok"],
                },
            }
            return row["question_id"], output

    try:
        tasks = [asyncio.create_task(run_one(row)) for row in prompt_rows]
        outputs = {}
        with tqdm(total=len(tasks), desc="Generating original Reader", unit="q") as progress:
            for task in asyncio.as_completed(tasks):
                qid, output = await task
                if on_output is not None:
                    on_output(qid, output)
                outputs[qid] = output
                progress.update(1)
        return outputs
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await original_client.close()


@contextmanager
def reader_runtime(output_dir):
    from evaluation import replay_reader as replay
    from evaluation import probe_review_http as common
    from evaluation.prompt_checkpoints import file_sha256

    original = replay.reader_args, replay.generate_all_reader_outputs, common.MAX_BODY_BYTES
    code_hashes = {name: file_sha256(ROOT / name) for name in (
        "evaluation/replay_reader.py", "evaluation/harness.py", "evaluation/qa_eval_metrics.py",
        "evaluation/probe_review_http.py", "evaluation/prompt_checkpoints.py",
        "evaluation/review_reader.py", "memory_modules/credential_pool.py",
    )}
    # Hash content rather than the entrypoint filename, so copying this same
    # script from test.py to its permanent name does not invalidate checkpoints.
    code_hashes["reader_only_entrypoint"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def configured_reader_args(*args, **kwargs):
        value = original[0](*args, **kwargs)
        replay.require(value.reader_enable_thinking is True,
                       "Source Reader thinking must be enabled for this replay")
        value.timeout_seconds = REQUEST_TIMEOUT_SECONDS
        value.reader_transport_policy = transport_policy()
        value.reader_transport_code_sha256 = code_hashes
        return value

    async def generate(args, rows, *, on_output=None):
        return await generate_reader_outputs(args, rows, output_dir=output_dir, on_output=on_output)

    try:
        replay.reader_args = configured_reader_args
        replay.generate_all_reader_outputs = generate
        common.MAX_BODY_BYTES = MAX_BODY_BYTES
        yield
    finally:
        replay.reader_args, replay.generate_all_reader_outputs, common.MAX_BODY_BYTES = original


def run_reader_only(*, run_dir=None, output_dir=None, dry_run=False):
    from evaluation import replay_reader as replay
    from evaluation.prompt_checkpoints import atomic_write_json

    source = Path(run_dir or ROOT / "runs" / SOURCE_NAME).resolve()
    destination = Path(output_dir or ROOT / "runs" / OUTPUT_NAME).resolve()
    replay.require(not destination.is_relative_to(source), "Reader replay output must be outside the source run")

    def execute():
        resume = (destination / "reader_replay_manifest.json").is_file()
        print(json.dumps({"source_run_dir": str(source), "output_dir": str(destination),
                          "resume": resume, "transport_policy": transport_policy()}, indent=2), flush=True)
        with reader_runtime(destination):
            metrics = replay.replay(
                run_dir=source, output_dir=destination, selection="all", evidence_policy="original",
                resume=resume, model=None, concurrency=CONCURRENCY,
                max_completion_tokens=None, dry_run=dry_run,
            )
        if dry_run:
            return {**metrics, "transport_policy": transport_policy()}
        before = {r["question_id"]: r for r in replay.load_rows(source / "per_question.jsonl")}
        after = replay.load_rows(destination / "per_question.jsonl")
        changed_answers = [r["question_id"] for r in after
                           if r.get("response_raw") != before[r["question_id"]].get("response_raw")]
        unchanged_score_changes = [r["question_id"] for r in after
            if r.get("response_raw") == before[r["question_id"]].get("response_raw")
            and bool(r["score_bool"]) != bool(before[r["question_id"]]["score_bool"])]
        improved = [r["question_id"] for r in after if r["score_bool"] and not before[r["question_id"]]["score_bool"]]
        regressed = [r["question_id"] for r in after if not r["score_bool"] and before[r["question_id"]]["score_bool"]]
        paired = {"questions": len(after), "correct_before": sum(bool(r["score_bool"]) for r in before.values()),
                  "correct_after": sum(bool(r["score_bool"]) for r in after),
                  "improved": len(improved), "regressed": len(regressed),
                  "net_correct_change": len(improved) - len(regressed),
                  "improved_ids": improved, "regressed_ids": regressed,
                  "answers_changed": len(changed_answers),
                  "unchanged_answers_with_score_change": unchanged_score_changes}
        metrics["reader_replay"].update(
            method=METHOD, retrieval_reused=True, paired_comparison=paired,
            transport_policy=transport_policy(),
            note="All saved original prompts replayed with source generation settings. "
                 "No retrieval or B1 review. Incomplete generations score false; original answers are not fallback. "
                 "The original evaluator scores all replayed nonempty answers; unchanged-answer grade differences are reported. "
                 "This tests Reader behavior on fixed retrieved context, not retrieval completeness.",
        )
        manifest = json.loads((destination / "reader_replay_manifest.json").read_text(encoding="utf-8"))
        statuses = Counter()
        durations = defaultdict(list)
        usage_missing = 0
        for path in (destination / "reader_transport_checkpoints").glob("*/round_1/attempt_*.json"):
            event = json.loads(path.read_text(encoding="utf-8"))
            replay.require(event.get("run_fingerprint") == manifest["fingerprint"], "Mixed Reader transport checkpoints")
            statuses[event["status"]] += 1
            durations[event["status"]].append(event.get("duration_seconds"))
            usage_missing += event.get("usage") is None
        duration_summary = {status: percentiles(values) for status, values in sorted(durations.items())}
        metrics["reader_replay"].update(transport_attempt_statuses=dict(statuses), attempts_without_usage=usage_missing,
                                         request_seconds_by_status=duration_summary)
        manifest["invocations"][-1].update(completed_at_utc=metrics["completed_at_utc"], transport_policy=transport_policy())
        atomic_write_json(destination / "reader_replay_manifest.json", manifest)
        atomic_write_json(destination / "aggregated_metrics.json", metrics)
        print(json.dumps({"overall": metrics["overall"], "paired_comparison": paired,
                          "transport_attempt_statuses": dict(statuses),
                          "request_seconds_by_status": duration_summary}, indent=2), flush=True)
        print("Reader-only metrics:", destination / "aggregated_metrics.json", flush=True)
        return metrics

    if dry_run:
        return execute()
    import fcntl
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_name(destination.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This Reader replay is already running.") from None
        try:
            return execute()
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    if not sys.argv[1:]:
        bootstrap()
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_reader_only()
    else:
        raise SystemExit("Run this file without arguments.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Run this same file again to resume Reader and Judge checkpoints.", file=sys.stderr)
        raise SystemExit(130) from None
