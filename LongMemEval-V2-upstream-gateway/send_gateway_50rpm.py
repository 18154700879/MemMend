#!/usr/bin/env python3
"""Send up to 50 requests/minute per gateway model without automatic retries."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


READER = "userprofile_reader_2"
EMBEDDING = "userprofile_gotchas"
MODELS = (READER, EMBEDDING)
RPM = 50
INTERVAL_SECONDS = 60.0 / RPM
DEFAULT_BASE_URL = "https://aigc.sankuai.com/v1/openai/native"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send at most 50 RPM to either model, or 50 RPM to each with --model both."
    )
    parser.add_argument("--model", choices=(*MODELS, "both"), default=READER)
    parser.add_argument("--count", type=int, default=50, help="Requests per model; default: 50")
    parser.add_argument("--continuous", action="store_true", help="Keep sending until stopped")
    parser.add_argument("--concurrency", type=int, default=50, help="Maximum in-flight requests per model")
    parser.add_argument("--max-tokens", type=int, default=32, help="Reader response token limit")
    parser.add_argument("--embedding-batch-size", type=int, default=8, help="Texts per embedding request")
    parser.add_argument("--timeout", type=float, default=60.0, help="Timeout per request in seconds")
    parser.add_argument(
        "--base-url", help="Override both gateway base URLs; otherwise use the repository environment"
    )
    parser.add_argument(
        "--reader-prompt", default="Reply with OK and the request number.",
        help="Synthetic Reader message prefix",
    )
    parser.add_argument(
        "--embedding-text", default="Long-term memory retrieval test item.",
        help="Synthetic embedding text prefix",
    )
    parser.add_argument("--output", type=Path, help="Optional JSONL result path (created exclusively)")
    parser.add_argument("--dry-run", action="store_true", help="Show settings without sending requests")
    args = parser.parse_args()
    if any(value < 1 for value in (
        args.count, args.concurrency, args.max_tokens, args.embedding_batch_size
    )) or args.timeout <= 0:
        parser.error("count, concurrency, max-tokens, embedding-batch-size, and timeout must be positive")
    if args.base_url and not args.base_url.startswith(("https://", "http://")):
        parser.error("base-url must start with https:// or http://")
    if args.output and args.output.exists():
        parser.error(f"output already exists: {args.output}")
    return args


def selected_models(selection: str) -> tuple[str, ...]:
    return MODELS if selection == "both" else (selection,)


def endpoint_for(model: str, override: str | None) -> str:
    if model == READER:
        base = (override or os.getenv("READER_BASE_URL") or os.getenv("GATEWAY_BASE_URL")
                or os.getenv("OPENAI_BASE_URL"))
        suffix = "/chat/completions"
    else:
        base = (override or os.getenv("LME_EMBEDDING_BASE_URL") or os.getenv("GATEWAY_BASE_URL")
                or os.getenv("OPENAI_BASE_URL"))
        suffix = "/embeddings"
    base = (base or DEFAULT_BASE_URL).rstrip("/")
    for existing_suffix in ("/chat/completions", "/embeddings"):
        if base.endswith(existing_suffix):
            base = base[: -len(existing_suffix)]
            break
    if not base.startswith(("https://", "http://")):
        raise ValueError(f"Invalid gateway URL for {model}")
    return base + suffix


def load_keys(model: str) -> list[str]:
    preferred = (
        ("READER_API_KEYS", "READER_API_KEY") if model == READER
        else ("EMBEDDING_API_KEYS", "EMBEDDING_API_KEY")
    )
    for plural, single in (preferred, ("OPENAI_API_KEYS", "OPENAI_API_KEY")):
        raw = os.getenv(plural, "").strip() or os.getenv(single, "").strip()
        keys = [key.strip() for key in raw.replace("\n", ",").split(",") if key.strip()]
        if keys:
            return keys
    raise SystemExit(
        f"Missing credentials for {model}: source the gateway key bootstrap or set "
        f"{preferred[0]} / {preferred[1]} (OPENAI_API_KEYS / OPENAI_API_KEY also work)."
    )


def request_body(model: str, index: int, args: argparse.Namespace) -> bytes:
    if model == READER:
        body = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": f"{args.reader_prompt}\nRequest number: {index}",
            }],
            "max_tokens": args.max_tokens,
            "stream": False,
        }
    else:
        body = {
            "model": model,
            "input": [
                f"{args.embedding_text} Request number: {index}; item: {item}"
                for item in range(1, args.embedding_batch_size + 1)
            ],
        }
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def send_one(model: str, index: int, endpoint: str, key: str, args: argparse.Namespace) -> dict:
    started = time.monotonic()
    row: dict = {"model": model, "index": index, "status": None, "ok": False}
    request = Request(
        endpoint,
        data=request_body(model, index, args),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        # Existing gateway launchers disable proxies for this internal endpoint.
        with build_opener(ProxyHandler({})).open(request, timeout=args.timeout) as response:
            row["status"] = response.status
            payload = json.load(response)
        if not isinstance(payload, dict):
            row["error"] = "unexpected_json"
        else:
            usage = payload.get("usage") or {}
            if isinstance(usage, dict):
                row["prompt_tokens"] = usage.get("prompt_tokens")
                row["completion_tokens"] = usage.get("completion_tokens")
            if model == READER:
                row["ok"] = bool(payload.get("choices"))
                if not row["ok"]:
                    row["error"] = "missing_choices"
            else:
                data = payload.get("data")
                row["vectors"] = len(data) if isinstance(data, list) else 0
                row["ok"] = row["vectors"] == args.embedding_batch_size
                if row["ok"]:
                    first = data[0] if data else {}
                    if isinstance(first, dict) and isinstance(first.get("embedding"), list):
                        row["dimensions"] = len(first["embedding"])
                else:
                    row["error"] = "missing_embeddings"
    except HTTPError as exc:
        row.update(status=exc.code, error="http_error")
    except Exception as exc:
        # Only the exception class is recorded; responses and credentials stay private.
        row["error"] = type(exc).__name__
    row["latency_seconds"] = round(time.monotonic() - started, 3)
    row["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    return row


def run_model(
    model: str, args: argparse.Namespace, endpoint: str, keys: list[str],
    output, print_lock: threading.Lock, stop_event: threading.Event,
) -> dict:
    in_flight: set[Future] = set()
    completed = 0
    successful = 0
    launched_count = 0
    first_launch: float | None = None
    last_launch: float | None = None
    next_launch = time.monotonic()

    def collect(future: Future) -> None:
        nonlocal completed, successful
        row = future.result()
        completed += 1
        successful += bool(row["ok"])
        line = json.dumps(row, ensure_ascii=False)
        with print_lock:
            print(line, flush=True)
            if output is not None:
                output.write(line + "\n")
                output.flush()
            if args.continuous and completed % RPM == 0:
                print(json.dumps({
                    "event": "progress", "model": model,
                    "completed": completed, "successful": successful,
                }), flush=True)

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        indices = itertools.count(1) if args.continuous else range(1, args.count + 1)
        for index in indices:
            if stop_event.is_set():
                break
            done = {future for future in in_flight if future.done()}
            for future in done:
                collect(future)
            in_flight.difference_update(done)
            while len(in_flight) >= args.concurrency and not stop_event.is_set():
                done, _ = wait(in_flight, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in done:
                    collect(future)
                in_flight.difference_update(done)
            if stop_event.is_set():
                break

            stop_event.wait(max(0.0, next_launch - time.monotonic()))
            if stop_event.is_set():
                break
            launched = time.monotonic()
            key = keys[(index - 1) % len(keys)]
            in_flight.add(executor.submit(send_one, model, index, endpoint, key, args))
            launched_count += 1
            if first_launch is None:
                first_launch = launched
            last_launch = launched
            next_launch = launched + INTERVAL_SECONDS

        for future in as_completed(in_flight):
            collect(future)

    span = last_launch - first_launch if first_launch is not None and last_launch is not None else 0.0
    observed_rpm = (launched_count - 1) * 60.0 / span if span else 0.0
    return {
        "model": model,
        "successful": successful,
        "sent": completed,
        "launch_rpm": round(observed_rpm, 2),
    }


def main() -> int:
    args = parse_args()
    models = selected_models(args.model)
    endpoints = {model: endpoint_for(model, args.base_url) for model in models}
    if args.dry_run:
        print(json.dumps({
            "requests_per_model": "continuous" if args.continuous else args.count,
            "rpm_cap_per_model": RPM,
            "interval_seconds_per_model": INTERVAL_SECONDS,
            "concurrency_per_model": args.concurrency,
            "requests": {
                model: {
                    "endpoint": endpoints[model],
                    "sample_body": json.loads(request_body(model, 1, args)),
                } for model in models
            },
        }, ensure_ascii=False, indent=2))
        return 0

    keys = {model: load_keys(model) for model in models}
    output = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = args.output.open("x", encoding="utf-8")
    try:
        lock = threading.Lock()
        stop_event = threading.Event()

        def request_stop(signum, frame) -> None:
            stop_event.set()

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        with ThreadPoolExecutor(max_workers=len(models)) as schedulers:
            futures = [
                schedulers.submit(run_model, model, args, endpoints[model], keys[model], output, lock, stop_event)
                for model in models
            ]
            summaries = [future.result() for future in as_completed(futures)]
    finally:
        if output is not None:
            output.close()
    for summary in sorted(summaries, key=lambda item: item["model"]):
        print(json.dumps(summary, ensure_ascii=False))
    if args.continuous:
        return 0
    return 0 if all(item["successful"] == args.count for item in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
