"""Fresh Enterprise baseline Reader: one bounded SSE request per prompt.

The legacy harness is left unchanged.  A fresh-run driver installs this adapter
only while running its first retrieval/Reader/Judge stage.  No old answer or
transport checkpoint is read, and incomplete content is never an answer.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import time
from typing import Any, Callable

from evaluation import harness as _harness
from evaluation.prompt_checkpoints import payload_sha256
from memory_modules.credential_pool import load_credentials

MODEL = "userprofile_reader_2"
CONCURRENCY = 8
MAX_COMPLETION_TOKENS = 20000
REQUEST_TIMEOUT_SECONDS = 450.0
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def runtime_policy() -> dict[str, Any]:
    return {
        "model": MODEL, "reader_enable_thinking": True,
        "thinking_request_policy": "explicit_chat_template_kwargs_enable_thinking_true",
        "concurrency": CONCURRENCY, "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS, "hard_wall_clock_deadline": True,
        "stream": True, "sdk_retries": 0, "transport_attempts_per_question": 1,
        "response_body_limit_bytes": MAX_RESPONSE_BYTES,
        "requires_stop_and_done_and_nonempty_content": True,
        "incomplete_answer_policy": "empty_answer_with_failed_transport_diagnostics",
        "previous_run_cache_reuse": False,
        "evidence_policy": "fresh_retrieval_messages_unchanged",
    }


def validate_args(args: Any) -> None:
    expected = {
        "domain": "enterprise", "model": MODEL, "reader_enable_thinking": True,
        "reader_max_concurrent_requests": CONCURRENCY,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "timeout_seconds": REQUEST_TIMEOUT_SECONDS,
    }
    for name, value in expected.items():
        _harness.require(getattr(args, name, None) == value,
                         f"Fresh Enterprise Reader requires {name}={value}")
    _harness.require(bool(args.base_url), "Fresh Enterprise Reader requires a gateway URL")
    _harness.require(not getattr(args, "resume_prompt_build", False),
                     "Fresh Enterprise Reader does not accept resumed prompt builds")


def explicit_thinking_request(args: Any, messages: list[dict[str, Any]]) -> dict[str, Any]:
    request = _harness.build_reader_request(args, messages)
    extra = dict(request.get("extra_body") or {})
    template = dict(extra.get("chat_template_kwargs") or {})
    template["enable_thinking"] = True
    extra["chat_template_kwargs"] = template
    request["extra_body"] = extra
    return request


def _load_transport():
    # probe_one and ResponseStats resolve their globals in this private module.
    # Changing its builder/byte limit cannot affect later v11/v21 stages.
    path = Path(__file__).with_name("probe_review_http.py")
    spec = importlib.util.spec_from_file_location("_fresh_enterprise_reader_probe", path)
    _harness.require(spec is not None and spec.loader is not None, "Missing SSE transport")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build_reader_request = explicit_thinking_request
    module.MAX_BODY_BYTES = MAX_RESPONSE_BYTES
    return module


def _append(handle, value: dict[str, Any]) -> None:
    handle.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n")
    handle.flush()


def _usage(result: dict[str, Any]) -> dict[str, int]:
    reported = result.get("usage") or {}
    return {name: reported[name] if type(reported.get(name)) is int and reported[name] >= 0 else 0
            for name in ("prompt_tokens", "completion_tokens", "total_tokens")}


async def _probe_with_deadline(transport, client, args, messages, secrets, pending):
    """Return at the wall-clock limit even if response-context cleanup is slow.

    Cancellation/connection cleanup remains owned by the invocation. A timed-out
    request is never retried, and its late result cannot be applied as an answer.
    """
    task = asyncio.create_task(transport.probe_one(
        client, args, messages, streaming=True, timeout=REQUEST_TIMEOUT_SECONDS,
        secrets=secrets))
    pending.add(task)
    try:
        done, _ = await asyncio.wait({task}, timeout=REQUEST_TIMEOUT_SECONDS)
        if done:
            result, text = task.result()
            if result.get("status") == "interrupted":
                raise asyncio.CancelledError
            return result, text
        task.cancel()
        return {"status": "client_timeout", "complete": False,
                "error_type": "WallClockDeadlineExceeded", "usage": None,
                "elapsed_seconds": REQUEST_TIMEOUT_SECONDS}, ""
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        # Keep unfinished response cleanup tasks until the final client cleanup.
        if task.done():
            pending.discard(task)


async def generate_all_reader_outputs(
    args: Any, prompt_rows: list[dict[str, Any]], *,
    on_output: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Drop-in harness generator; the caller runs the unchanged Judge afterwards."""
    validate_args(args)
    ids = [row["question_id"] for row in prompt_rows]
    _harness.require(len(ids) == len(set(ids)), "Duplicate fresh Reader question IDs")
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    transport_path, output_path = (root / "fresh_reader_transport.jsonl",
                                   root / "fresh_reader_outputs.jsonl")
    _harness.require(not transport_path.exists() and not output_path.exists(),
                     "Fresh Reader refuses existing transport/output artifacts")
    transport = _load_transport()
    secrets = tuple(load_credentials(keys_env=args.api_keys_env, single_env=args.api_key_env))
    original_client = _harness.create_async_client(
        args.base_url, args.api_keys_env, args.api_key_env, args.api_key_file,
        REQUEST_TIMEOUT_SECONDS)
    client = original_client.with_options(max_retries=0)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    tasks, pending, outputs = [], set(), {}

    with transport_path.open("x", encoding="utf-8") as events, output_path.open("x", encoding="utf-8") as saved:
        async def run_one(row):
            async with semaphore:
                qid, messages = row["question_id"], row["messages"]
                request = explicit_thinking_request(args, messages)
                request.pop("timeout", None)
                request.update(request.pop("extra_body", None) or {})
                request["stream"] = True
                started = time.monotonic()
                event = {
                    "question_id": qid, "attempt": 1, "started_at_utc": _harness.utc_now_iso(),
                    "messages_sha256": payload_sha256(messages),
                    "expected_request_json_sha256": payload_sha256(request),
                    "request_parameters": {k: v for k, v in request.items() if k != "messages"},
                    "wire_request_verified": False,
                }
                try:
                    result, text = await _probe_with_deadline(
                        transport, client, args, messages, secrets, pending)
                except asyncio.CancelledError:
                    _append(events, {**event, "status": "interrupted", "complete": False,
                                    "duration_seconds": time.monotonic() - started})
                    raise
                # probe_one checks these too; this boundary never trusts an
                # incomplete/length-limited boxed fragment or reasoning text.
                complete = (result.get("complete") is True
                            and result.get("status") == "complete"
                            and result.get("http_status") == 200
                            and result.get("content_type") == "text/event-stream"
                            and result.get("done_marker") is True
                            and result.get("finish_reason") == "stop"
                            and not result.get("malformed_events")
                            and not result.get("upstream_error") and bool(text.strip()))
                status = "ok" if complete else result.get("status", "request_failed")
                if not complete and status == "complete":
                    status = "invalid_transport_completion"
                event.update(status=status, complete=complete, transport=result,
                             duration_seconds=time.monotonic() - started)
                _append(events, event)
                raw = text if complete else ""
                parsed = _harness.extract_boxed_answer(raw)
                output = {
                    "response_raw": raw, "response_parsed_boxed": parsed,
                    "is_unknown": _harness.is_unknown(parsed), "usage": _usage(result),
                    "reader_diagnostics": {
                        "status": "ok" if complete else "failed", "attempts": 1,
                        "transport": "sse", "transport_status": status,
                        "finish_reason": result.get("finish_reason"),
                        "usage_missing": result.get("usage") is None,
                        "duration_seconds": event["duration_seconds"],
                        "thinking_setting": True, "sdk_retries": 0,
                        "failures": [] if complete else [{
                            "attempt": 1, "kind": status,
                            "http_status": result.get("http_status"),
                            "error_type": result.get("error_type"),
                            "finish_reason": result.get("finish_reason"),
                        }],
                    },
                }
                if not complete:
                    print("[fresh-enterprise-reader] " + json.dumps({
                        "question_id": qid, "status": status,
                        "seconds": round(event["duration_seconds"], 3)}), flush=True)
                return qid, output

        try:
            from tqdm import tqdm
            tasks = [asyncio.create_task(run_one(row)) for row in prompt_rows]
            with tqdm(total=len(tasks), desc="Fresh Enterprise Reader", unit="q") as progress:
                for task in asyncio.as_completed(tasks):
                    qid, output = await task
                    _append(saved, {"question_id": qid, **output})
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
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await original_client.close()


def install(harness_module=None) -> Callable[[], None]:
    """Install in the current process; return a callback restoring the old hook."""
    target = _harness if harness_module is None else harness_module
    previous = target.generate_all_reader_outputs
    target.generate_all_reader_outputs = generate_all_reader_outputs

    def restore() -> None:
        if target.generate_all_reader_outputs is generate_all_reader_outputs:
            target.generate_all_reader_outputs = previous

    return restore
