"""Bounded HTTP diagnosis for a saved A2 review; never updates answers/checkpoints.

Offline by default. --live sends at most four sequential, zero-retry requests:
short control, saved Reader prompt, exact A2 round-one prompt, same A2 with SSE.
One selected credential and the saved model/settings are held fixed throughout.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import codecs
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
from openai import AsyncOpenAI

from evaluation.harness import build_reader_request
from evaluation.prompt_checkpoints import atomic_write_json, file_sha256, payload_sha256, require
from evaluation.replay_reader import _check_saved_run, reader_args
from evaluation.review_reader_conditions_v2 import METHOD_FILES, prepare_jobs
from memory_modules.answer_conditions_v2 import METHOD, parse_review, validate_review
from memory_modules.credential_pool import load_credentials

MAX_BODY_BYTES = 16 * 1024 * 1024
ID_HEADERS = ("x-request-id", "request-id", "x-trace-id", "trace-id", "x-b3-traceid", "x-correlation-id", "x-tt-logid")
FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}
CONTENT_TYPES = {"application/json", "application/problem+json", "text/event-stream", "text/html", "text/plain", "application/octet-stream"}
OFFICIAL_REFERENCE = "https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def percentiles(values: list[float]) -> dict[str, Any]:
    values = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    return {name: values[round((len(values) - 1) * q)] if values else None
            for name, q in (("min", 0), ("p50", .5), ("p95", .95), ("max", 1))}


def safe_id(value: Any, secrets: tuple[str, ...] = ()) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:/=-]{1,200}", value):
        return None
    return None if any(secret and secret in value for secret in secrets) else value


def content_type(value: str) -> str | None:
    mime = value.split(";", 1)[0].strip().lower()
    return mime if mime in CONTENT_TYPES else "other" if mime else None


def error_summary(value: Any, secrets: tuple[str, ...] = ()) -> dict[str, Any]:
    """Keep error codes/categories, never a server message that might echo inputs."""
    error = value.get("error", value) if isinstance(value, dict) else {}
    error = error if isinstance(error, dict) else {}
    message = str(error.get("message", ""))
    patterns = {
        "context_or_request_limit": r"context.{0,30}(length|limit)|input.{0,30}(too long|too large)|maximum.{0,30}tokens|request.{0,30}too large",
        "timeout_or_deadline": r"timeout|timed out|deadline",
        "capacity_or_queue": r"overload|capacity|queue|resource exhausted|\bOOM\b|out of memory",
        "authentication_or_permission": r"unauthorized|authentication|invalid.{0,12}key|forbidden|permission",
        "rate_limit": r"rate.limit|too many requests",
    }
    return {"code": safe_id(error.get("code"), secrets), "type": safe_id(error.get("type"), secrets),
            "message_categories": [k for k, pattern in patterns.items() if re.search(pattern, message, re.I)]}


def message_profile(messages: list[dict[str, Any]]) -> dict[str, Any]:
    texts, images, image_chars = [], 0, 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
                elif part.get("type") == "image_url":
                    images += 1
                    url = part.get("image_url", {})
                    url = url.get("url", "") if isinstance(url, dict) else url
                    image_chars += len(url) if isinstance(url, str) else 0
    return {"messages": len(messages), "text_chars": sum(map(len, texts)),
            "text_utf8_bytes": sum(len(t.encode()) for t in texts), "image_parts": images,
            "image_url_chars": image_chars, "messages_sha256": payload_sha256(messages),
            "note": "Character/byte counts are not model token counts; image tokens are not estimated."}


def history(review_dir: Path, fingerprint: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((review_dir / "review_checkpoints").glob("*/round_*/attempt_*.json")):
        event = json.loads(path.read_text())
        require(event.get("run_fingerprint") == fingerprint, "Mixed review checkpoint fingerprints")
        row = {k: event.get(k) for k in ("question_id", "round", "attempt", "status",
            "duration_seconds", "messages_sha256", "input_sha256", "timestamp_utc")}
        recorded_http = event.get("http") or {}
        row["http"] = {k: recorded_http.get(k) for k in ("status", "response_bytes", "body_shape", "request_id_sha256")}
        row["http"]["content_type"] = content_type(recorded_http.get("content_type") or "")
        rows.append(row)
    return rows


def empty_http(event: dict[str, Any]) -> bool:
    return (event.get("http") or {}).get("status") == 200 and (event.get("http") or {}).get("response_bytes") == 0


def choose_question(events: list[dict[str, Any]], requested: str | None) -> str:
    first = [e for e in events if e["round"] == 1]
    successes = {e["question_id"] for e in first if e["status"] == "ok"}
    failures = Counter(e["question_id"] for e in first if empty_http(e) and e["question_id"] not in successes)
    if requested:
        require(requested in failures, "The selected question has no unresolved round-one HTTP-empty failure")
        return requested
    require(bool(failures), "No unresolved round-one HTTP-empty failures; inspect the existing report instead")
    return min(failures, key=lambda qid: (-failures[qid], qid))


def read_one(path: Path, qid: str) -> dict[str, Any]:
    match = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("question_id") == qid:
                    require(match is None, "Duplicate selected question in saved input")
                    match = row
    require(match is not None, "Selected question is missing from saved input")
    return match


def prepare_probe(review_dir: Path, qid: str | None = None) -> tuple[dict, Any, dict, list]:
    manifest = json.loads((review_dir / "answer_review_manifest.json").read_text())
    identity = manifest["identity"]
    require(identity.get("condition_review_method") == METHOD, "This diagnostic requires an A2 review")
    require(payload_sha256(identity) == manifest["fingerprint"], "Review manifest fingerprint is invalid")
    for name in METHOD_FILES:
        require(file_sha256(ROOT / name) == identity["method_sha256"].get(name),
                "Review implementation changed; restore the recorded version before exact replay")
    events = history(review_dir, manifest["fingerprint"])
    qid = choose_question(events, qid)
    source = Path(manifest["source_run_dir"]).expanduser().resolve()
    for name, expected in identity["source_files"].items():
        require(name in {"prompt_rows.jsonl", "per_question.jsonl", "run_args.json"}, "Unexpected source file in manifest")
        require(file_sha256(source / name) == expected, "Original source files changed since this review")
    prompt, record = read_one(source / "prompt_rows.jsonl", qid), read_one(source / "per_question.jsonl", qid)
    _check_saved_run([record], [prompt])
    settings = identity["settings"]
    args = reader_args(json.loads((source / "run_args.json").read_text()), model=settings["model"],
                       max_completion_tokens=settings["max_completion_tokens"], concurrency=1)
    for key, expected in settings.items():
        actual = payload_sha256(getattr(args, key[:-7])) if key.endswith("_sha256") else getattr(args, key)
        require(actual == expected, "Saved model/settings cannot be reconstructed exactly")
    jobs, _ = prepare_jobs([record], [prompt], selection="all", sample_size=None, sample_seed=identity["sample_seed"])
    job = jobs[qid]
    require(job["skip_status"] is None and not job["format_correction"], "Selected question has no model review input")
    require(job["input_sha256"] == identity["selected_inputs"][qid], "Reconstructed A2 input differs from its checkpoint")
    selected = [e for e in events if e["question_id"] == qid and e["round"] == 1]
    require(all(e["messages_sha256"] == payload_sha256(job["messages"]) for e in selected),
            "Reconstructed A2 messages differ from the failed request")
    raw_profile, a2_profile = message_profile(prompt["messages"]), message_profile(job["messages"])
    failures = [e for e in events if empty_http(e)]
    report = {"schema_version": 1, "created_at_utc": utc_now(), "review_dir": str(review_dir),
        "source_run_dir": str(source), "review_fingerprint": manifest["fingerprint"], "question_id": qid,
        "model": args.model, "base_url_sha256": payload_sha256(args.base_url),
        "max_completion_tokens": args.max_completion_tokens,
        "latest_review_runtime_policy": manifest["invocations"][-1]["runtime_policy"],
        "sdk_version": importlib.metadata.version("openai"), "official_streaming_reference": OFFICIAL_REFERENCE,
        "history": {"attempts": len(events), "statuses": dict(Counter(e["status"] for e in events)),
                    "http_200_empty_attempts": len(failures),
                    "http_200_empty_seconds": percentiles([e["duration_seconds"] for e in failures]),
                    "selected_question_round_one_attempts": selected},
        "input": {"saved_reader_prompt": raw_profile, "a2_prompt": a2_profile,
                  "added_text_chars": a2_profile["text_chars"] - raw_profile["text_chars"],
                  "saved_memory_token_estimate": prompt.get("memory_context_token_count"),
                  "reference_units": len(job["reference_index"]["units"]), "checkpoint_messages_match": True},
        "probe_policy": {"max_requests": 4, "concurrency": 1, "retries": 0,
                         "same_credential": True, "historical_credential_match": "unknown",
                         "stop_if_short_control_fails": True},
        "applied_revisions": 0, "judge_calls": 0, "probes": []}
    return report, args, job, prompt["messages"]


class ResponseStats:
    def __init__(self, streaming: bool, secrets: tuple[str, ...] = ()) -> None:
        self.streaming, self.secrets = streaming, secrets
        self.body = bytearray()
        self.content, self.reasoning = [], []
        self.buffer, self.event_lines = "", []
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.data = {"body_bytes": 0, "first_body_byte_seconds": None, "last_body_byte_seconds": None,
                     "first_event_seconds": None, "first_content_seconds": None, "first_reasoning_seconds": None,
                     "sse_events": 0, "heartbeats": 0, "done_marker": False, "finish_reason": None,
                     "usage": None, "upstream_error": None, "malformed_events": 0, "complete": False}

    def payload(self, value: Any, elapsed: float, *, delta: bool) -> None:
        if not isinstance(value, dict):
            self.data["malformed_events"] += 1
            return
        if "error" in value:
            self.data["upstream_error"] = error_summary(value, self.secrets)
        usage = value.get("usage")
        if isinstance(usage, dict):
            self.data["usage"] = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                                  if type(usage.get(k)) is int and usage[k] >= 0}
        choices = value.get("choices")
        if not isinstance(choices, list):
            self.data["malformed_events"] += 1
            return
        for choice in choices:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            finish = choice.get("finish_reason")
            if finish is not None:
                self.data["finish_reason"] = finish if isinstance(finish, str) and finish in FINISH_REASONS else "other"
            message = choice.get("delta" if delta else "message") or {}
            if not isinstance(message, dict):
                self.data["malformed_events"] += 1
                continue
            for field, target, timing in (("content", self.content, "first_content_seconds"),
                ("reasoning_content", self.reasoning, "first_reasoning_seconds"),
                ("reasoning", self.reasoning, "first_reasoning_seconds")):
                text = message.get(field)
                if isinstance(text, str) and text:
                    target.append(text)
                    if self.data[timing] is None:
                        self.data[timing] = elapsed

    def line(self, line: str, elapsed: float) -> None:
        if line.startswith(":"):
            self.data["heartbeats"] += 1
        elif line.startswith("data:"):
            self.event_lines.append(line[5:].lstrip(" "))
        elif not line and self.event_lines:
            data = "\n".join(self.event_lines)
            self.event_lines.clear()
            self.data["sse_events"] += 1
            if self.data["first_event_seconds"] is None:
                self.data["first_event_seconds"] = elapsed
            if data.strip() == "[DONE]":
                self.data["done_marker"] = True
                return
            try:
                value = json.loads(data)
            except (ValueError, RecursionError):
                self.data["malformed_events"] += 1
            else:
                self.payload(value, elapsed, delta=True)

    def feed(self, chunk: bytes, elapsed: float) -> None:
        if not chunk:
            return
        if self.data["first_body_byte_seconds"] is None:
            self.data["first_body_byte_seconds"] = elapsed
        self.data["last_body_byte_seconds"] = elapsed
        self.data["body_bytes"] += len(chunk)
        if self.data["body_bytes"] > MAX_BODY_BYTES:
            raise ValueError("probe_response_size_limit")
        if not self.streaming:
            self.body.extend(chunk)
            return
        self.buffer += self.decoder.decode(chunk)
        self.drain(elapsed)

    def drain(self, elapsed: float, *, final: bool = False) -> None:
        while (separator := re.search(r"\r\n|\r|\n", self.buffer)) is not None:
            if not final and separator.group() == "\r" and separator.end() == len(self.buffer):
                break  # CRLF may be split across network chunks.
            line, self.buffer = self.buffer[:separator.start()], self.buffer[separator.end():]
            self.line(line, elapsed)

    def finish(self, elapsed: float) -> dict[str, Any]:
        if self.streaming:
            self.buffer += self.decoder.decode(b"", final=True)
            self.drain(elapsed, final=True)
        if not self.streaming and self.body:
            try:
                self.payload(json.loads(self.body), elapsed, delta=False)
            except (ValueError, RecursionError):
                self.data["malformed_events"] += 1
        if not self.data["body_bytes"]:
            status = "empty_http_body"
        elif self.data["upstream_error"]:
            status = "upstream_error"
        elif self.data["malformed_events"]:
            status = "invalid_response_payload"
        elif self.data["finish_reason"] == "length":
            status = "output_token_limit"
        elif self.streaming and not self.data["done_marker"]:
            status = "stream_incomplete"
        elif self.data["finish_reason"] != "stop":
            status = "missing_or_unexpected_finish"
        elif not "".join(self.content).strip():
            status = "reasoning_only" if self.reasoning else "empty_model_content"
        else:
            status = "complete"
        self.data.update(status=status, complete=status == "complete", content_chars=sum(map(len, self.content)),
                         reasoning_chars=sum(map(len, self.reasoning)))
        return self.data


async def probe_one(client: Any, args: Any, messages: list, *, streaming: bool,
                    timeout: float, secrets: tuple[str, ...] = (), wire: dict | None = None) -> tuple[dict, str]:
    stats, started = ResponseStats(streaming, secrets), time.monotonic()
    result = {"started_at_utc": utc_now(), "requested_streaming": streaming,
              "headers_seconds": None, "http_status": None, "request_ids": {}, "content_type": None}
    request = build_reader_request(args, messages)
    request["timeout"] = timeout
    if streaming:
        request["stream"] = True  # No extra options or sampling changes in the SSE comparison.
    if wire is not None:
        wire.clear()
    failure = None

    async def read_response() -> None:
        async with client.chat.completions.with_streaming_response.create(**request) as response:
            result.update(headers_seconds=time.monotonic() - started, http_status=response.status_code,
                          content_type=content_type(response.headers.get("content-type", "")))
            if streaming and result["content_type"] in {"application/json", "application/problem+json"}:
                stats.streaming = False  # Some gateways ignore or reject the SSE option.
            result["request_ids"] = {k: safe_id(response.headers.get(k), secrets) for k in ID_HEADERS if response.headers.get(k)}
            async for chunk in response.iter_bytes():
                stats.feed(chunk, time.monotonic() - started)
                if streaming and stats.data["done_marker"]:
                    break

    try:
        await asyncio.wait_for(read_response(), timeout)
    except asyncio.CancelledError:
        failure = "interrupted"
    except Exception as exc:
        failure = "client_timeout" if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)) or type(exc).__name__ == "APITimeoutError" else "request_failed"
        result["error_type"] = type(exc).__name__
        response = getattr(exc, "response", None)
        if response is not None:
            result["http_status"] = response.status_code
            result["request_ids"] = {k: safe_id(response.headers.get(k), secrets) for k in ID_HEADERS if response.headers.get(k)}
            result["content_type"] = content_type(response.headers.get("content-type", ""))
            failure = "http_error"
            try:
                body = response.content
                result["http_error_body_bytes"] = len(body)
                stats.data["body_bytes"] = len(body)
                stats.data["upstream_error"] = error_summary(json.loads(body), secrets)
            except (ValueError, httpx.ResponseNotRead, RecursionError):
                pass
    result.update(stats.finish(time.monotonic() - started), elapsed_seconds=time.monotonic() - started)
    if failure:
        result.update(status=failure, complete=False)
    elif streaming and not stats.streaming:
        result.update(status="stream_not_returned", complete=False)
    if wire is not None:
        result["wire_request"] = dict(wire)
    # Text is used in memory only for optional protocol validation; it is never saved.
    return result, "".join(stats.content)


def interpretation(probes: list[dict]) -> dict[str, str]:
    by_name = {p["name"]: p for p in probes}
    if not probes:
        return {"finding": "offline_only", "next": "Use --live for a bounded transport comparison."}
    if any(p["status"] == "interrupted" for p in probes):
        return {"finding": "probe_interrupted", "next": "Only the completed diagnostic calls can be compared."}
    if "short_control" in by_name and not by_name["short_control"]["complete"]:
        return {"finding": "short_control_failed", "next": "Inspect the service or shared request settings/credential path before testing full saved inputs."}
    if not {"short_control", "saved_reader_prompt", "a2_nonstream", "a2_stream"} <= by_name.keys():
        return {"finding": "in_progress", "next": "The diagnostic sequence is incomplete; wait for the remaining comparisons."}
    nonstream, stream = by_name.get("a2_nonstream", {}), by_name.get("a2_stream", {})
    if stream.get("complete") and not nonstream.get("complete"):
        return {"finding": "same_a2_input_completed_with_streaming_only", "next": "Investigate buffering/wait limits. One comparison is not proof of the gateway root cause or stable recovery."}
    if nonstream.get("complete") and stream.get("complete"):
        return {"finding": "a2_completed_in_both_modes_now", "next": "The saved messages completed now with the selected key; compare historical routing/credentials, times and request IDs."}
    if nonstream.get("complete"):
        return {"finding": "a2_nonstream_completed_stream_failed", "next": "The nonstream request recovered in this probe. Check the SSE result for lack of support, interruption or transient failure."}
    if by_name.get("saved_reader_prompt", {}).get("complete") and not nonstream.get("complete"):
        return {"finding": "reader_prompt_passed_a2_prompt_failed", "next": "Investigate A2 input/output size, content and processing time. Do not infer a context limit without server evidence."}
    return {"finding": "full_request_path_still_failing", "next": "Check recorded timing, error categories and request IDs for input/image limits, model processing and service errors. Streaming fragments do not establish success."}


async def run_live(report: dict, args: Any, job: dict, reader_messages: list, output: Path,
                   *, timeout: float, key_index: int = 1) -> None:
    credentials = load_credentials(keys_env=args.api_keys_env, single_env=args.api_key_env)
    require(1 <= key_index <= len(credentials), "Missing Reader credential or key index outside the configured pool")
    wire: dict[str, Any] = {}

    async def observe_request(request: httpx.Request) -> None:
        wire.update(body_bytes=len(request.content), body_sha256=hashlib.sha256(request.content).hexdigest())

    http_client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(15.0, timeout)),
                                   event_hooks={"request": [observe_request]})
    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=credentials[key_index - 1],
                         max_retries=0, http_client=http_client)
    report["probe_policy"].update(request_timeout_seconds=timeout, credential_pool_size=len(credentials),
                                 selected_key_index=key_index)
    report["proxy_environment_set"] = {key: bool(os.getenv(key)) for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")}
    variants = [("short_control", [{"role": "user", "content": "Reply with exactly OK."}], False),
                ("saved_reader_prompt", reader_messages, False),
                ("a2_nonstream", job["messages"], False), ("a2_stream", job["messages"], True)]
    try:
        for name, messages, streaming in variants:
            print(f"[http-probe] Starting {name}; timeout={timeout:g}s; retries=0", flush=True)
            result, text = await probe_one(client, args, messages, streaming=streaming, timeout=timeout,
                                          secrets=tuple(credentials), wire=wire)
            result.update(name=name, input=message_profile(messages))
            if name.startswith("a2_") and result["complete"]:
                try:
                    validation = validate_review(parse_review(text), job["catalog"], job["question"], job["candidate"], job["reference_index"])
                    result["review_validation"] = {"valid": validation["valid"], "errors": validation["errors"],
                                                   "note": "Diagnostic only; no revision or score is applied."}
                except (ValueError, TypeError, RecursionError):
                    result["review_validation"] = {"valid": False, "errors": ["invalid_review_json"]}
            report["probes"].append(result)
            report["interpretation"] = interpretation(report["probes"])
            atomic_write_json(output, report)
            print("[http-probe] " + json.dumps({k: result[k] for k in ("name", "status", "http_status", "body_bytes", "first_body_byte_seconds", "first_content_seconds", "elapsed_seconds")}), flush=True)
            if result["status"] == "interrupted" or name == "short_control" and not result["complete"]:
                break
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_dir", type=Path, help="Existing A2 output directory, not the original source run")
    parser.add_argument("--question-id", help="Optional unresolved round-one HTTP-empty question; otherwise selected from transport failures")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--key-index", type=int, default=1, help="One-based credential pool index held fixed for all probes")
    parser.add_argument("--live", action="store_true", help="Make at most four diagnostic model requests; otherwise only inspect saved files")
    options = parser.parse_args()
    require(math.isfinite(options.timeout) and 0 < options.timeout <= 300, "Diagnostic timeout must be within (0, 300] seconds")
    review_dir = options.review_dir.expanduser().resolve()
    report, args, job, reader_messages = prepare_probe(review_dir, options.question_id)
    destination = (options.output_dir or review_dir.with_name(review_dir.name + "_http_probe_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")).expanduser().resolve()
    source = Path(report["source_run_dir"])
    require(not destination.is_relative_to(review_dir) and not destination.is_relative_to(source),
            "Diagnostic output must be separate from review and original source directories")
    require(not destination.exists(), "Use a new diagnostic output directory")
    destination.mkdir(parents=True)
    output = destination / "report.json"
    report.update(live_requested=options.live, interpretation=interpretation([]))
    atomic_write_json(output, report)
    print(json.dumps({"model": args.model, "question_id": job["question_id"], "input": report["input"],
                      "history": {k: v for k, v in report["history"].items() if k != "selected_question_round_one_attempts"},
                      "report": str(output), "max_live_requests": 4 if options.live else 0}, indent=2), flush=True)
    if options.live:
        asyncio.run(run_live(report, args, job, reader_messages, output, timeout=options.timeout, key_index=options.key_index))
    print(f"[http-probe] Report: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[http-probe] Interrupted. Completed probe summaries remain in the separate report.", file=sys.stderr)
        raise SystemExit(130) from None
