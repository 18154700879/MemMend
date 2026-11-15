"""Run all saved Web questions with B1 evidence review over SSE.

Save this file in the repository root and run it without arguments. Existing
credentials are loaded by the same quiet shell bootstrap as the diagnostics.
New results use their own directory and automatically resume on later runs.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_NAME = "upstream_gateway_web_prefilter_top10_20260901_130444"
OUTPUT_NAME = SOURCE_NAME + "_review_web_evidence_b1_sse_100k_20260917"
MODEL = "userprofile_reader_2"
MAX_TOKENS = 100000
CONCURRENCY = 8
REQUEST_TIMEOUT_SECONDS = 1200
QUESTION_TIMEOUT_SECONDS = 5100
TRANSPORT_ATTEMPTS = 2
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
METHOD = "saved_web_evidence_review_b1_sse"
SAMPLE_SEED = "20260916"


def bootstrap() -> None:
    """Reuse the launcher's credential policy without printing any keys."""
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
  echo 'ERROR: failed to load Reader credentials' >&2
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
        ["bash", "-c", command, "web-b1-probe", str(keys),
         sys.executable, str(Path(__file__).resolve())],
        cwd=ROOT,
    )
    raise SystemExit(result.returncode)


def transport_policy() -> dict:
    return {
        "protocol": "sse", "stream": True, "max_completion_tokens": MAX_TOKENS,
        "concurrency": CONCURRENCY, "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
        "question_timeout_seconds": QUESTION_TIMEOUT_SECONDS,
        "transport_attempts_per_round": TRANSPORT_ATTEMPTS,
        "response_body_limit_bytes": MAX_RESPONSE_BYTES,
        "sdk_retries": 0, "requires_stop_and_done": True,
        "length_limit_automatically_retried": False,
        "no_automatic_retry_transport_statuses": [
            "output_token_limit", "reasoning_only", "empty_model_content", "stream_not_returned",
        ],
    }


async def request_review_sse(client, args, messages, *, timeout_seconds: float) -> dict:
    """One SSE request in the production ReviewStore event format."""
    from evaluation import probe_review_http as common
    from evaluation.prompt_checkpoints import payload_sha256
    from memory_modules.credential_pool import load_credentials

    secrets = tuple(load_credentials(keys_env=args.api_keys_env, single_env=args.api_key_env))
    result, text = await common.probe_one(
        client, args, messages, streaming=True, timeout=timeout_seconds, secrets=secrets,
    )
    raw_status = result["status"]
    # ReviewStore must own cancellation; never start a retry after cancellation.
    if raw_status == "interrupted":
        raise asyncio.CancelledError
    complete = bool(result.get("complete"))
    status = "ok" if complete else {
        "client_timeout": "request_timeout",
        "reasoning_only": "empty_response",
        "empty_model_content": "empty_response",
    }.get(raw_status, raw_status)
    retryable = not complete and raw_status not in {
        "output_token_limit", "reasoning_only", "empty_model_content", "stream_not_returned",
    }
    http_status = result.get("http_status")
    if isinstance(http_status, int) and http_status >= 400:
        retryable = http_status in {408, 409, 429} or http_status >= 500
    categories = (result.get("upstream_error") or {}).get("message_categories", [])
    if "context_or_request_limit" in categories or "authentication_or_permission" in categories:
        retryable = False
    ids = result.get("request_ids") or {}
    request_id = ids.get("x-request-id") or ids.get("request-id")
    body_bytes = result.get("body_bytes", 0)
    body_shape = ("empty" if not body_bytes else "sse"
                  if result.get("content_type") == "text/event-stream" else "other")
    body = common.build_reader_request(args, messages)
    body.pop("timeout", None)
    body.update(body.pop("extra_body", None) or {})
    body["stream"] = True
    # This is constructed-request metadata. No per-call hook is added to the
    # shared client, where concurrent requests could overwrite one another.
    parameters = {k: v for k, v in body.items() if k != "messages"}
    event = {
        "status": status, "retryable": retryable, "response_raw": text,
        "usage": result.get("usage"), "finish_reason": result.get("finish_reason"),
        "error_type": result.get("error_type") or (None if complete else raw_status),
        "http": {
            "status": http_status, "content_type": result.get("content_type"),
            "response_bytes": body_bytes, "body_shape": body_shape,
            "request_id_sha256": hashlib.sha256(request_id.encode()).hexdigest() if request_id else None,
        },
        "request_parameters": parameters,
        "expected_request_json_sha256": payload_sha256(body),
        "wire_request_verified": False,
        "transport": {key: result.get(key) for key in (
            "status", "complete", "body_bytes", "content_type", "done_marker", "finish_reason",
            "content_chars", "reasoning_chars", "sse_events", "malformed_events",
            "headers_seconds", "first_body_byte_seconds", "first_content_seconds",
            "first_reasoning_seconds", "last_body_byte_seconds", "elapsed_seconds", "upstream_error",
        )},
    }
    return event


@contextmanager
def sse_runtime():
    """Adapt transport in this process; keep all original experiment files."""
    from evaluation import review_web_evidence as web
    from evaluation import probe_review_http as common

    original = (web.METHOD, web.METHOD_FILES, web.v2.request_review,
                common.MAX_BODY_BYTES, web.reader_args)
    launcher = str(Path(__file__).resolve().relative_to(web.REPO_ROOT))

    def reader_args_with_transport(*args, **kwargs):
        value = original[4](*args, **kwargs)
        # These fields are saved in the new experiment's identity, including
        # interrupted invocations. The request builder ignores these metadata.
        value.review_request_stream = True
        value.review_response_body_limit_bytes = MAX_RESPONSE_BYTES
        return value

    try:
        web.METHOD = METHOD
        web.METHOD_FILES = tuple(dict.fromkeys((*original[1], launcher,
            "evaluation/probe_review_http.py", "memory_modules/credential_pool.py")))
        web.v2.request_review = request_review_sse
        web.reader_args = reader_args_with_transport
        common.MAX_BODY_BYTES = MAX_RESPONSE_BYTES
        yield
    finally:
        (web.METHOD, web.METHOD_FILES, web.v2.request_review,
         common.MAX_BODY_BYTES, web.reader_args) = original


def run_review(*, run_dir: Path | None = None, output_dir: Path | None = None,
               dry_run: bool = False) -> dict:
    from collections import Counter
    from evaluation import review_web_evidence as web

    source = (run_dir or ROOT / "runs" / SOURCE_NAME).expanduser().resolve()
    destination = (output_dir or ROOT / "runs" / OUTPUT_NAME).expanduser().resolve()
    web.require(not destination.is_relative_to(source),
                "New review output must be outside the original source run")
    policy = web.ReviewPolicy(CONCURRENCY, QUESTION_TIMEOUT_SECONDS,
                              REQUEST_TIMEOUT_SECONDS, TRANSPORT_ATTEMPTS)
    policy.validate()

    def execute():
        resume = (destination / "answer_review_manifest.json").is_file()
        print(json.dumps({"source_run_dir": str(source), "output_dir": str(destination),
                          "resume": resume, "transport_policy": transport_policy()},
                         ensure_ascii=False, indent=2), flush=True)
        with sse_runtime():
            metrics = web.review(
                run_dir=source, output_dir=destination, selection="all", sample_size=None,
                sample_seed=SAMPLE_SEED, model=MODEL, max_completion_tokens=MAX_TOKENS,
                policy=policy, resume=resume, dry_run=dry_run,
            )
        if dry_run:
            return {**metrics, "transport_policy": transport_policy()}
        manifest_path = destination / "answer_review_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        counts = Counter()
        for path in (destination / "review_checkpoints").glob("*/round_*/attempt_*.json"):
            event = json.loads(path.read_text(encoding="utf-8"))
            web.require(event["run_fingerprint"] == manifest["fingerprint"],
                        "Mixed full-review checkpoint fingerprints")
            counts[(event.get("transport") or {}).get("status", event["status"])] += 1
        metrics["answer_review"]["transport_policy"] = transport_policy()
        metrics["answer_review"]["sse_attempt_statuses"] = dict(counts)
        manifest["invocations"][-1]["transport_policy"] = transport_policy()
        web.atomic_write_json(manifest_path, manifest)
        web.atomic_write_json(destination / "aggregated_metrics.json", metrics)
        print("Full Web metrics:", destination / "aggregated_metrics.json", flush=True)
        print(json.dumps({"sse_attempt_statuses": dict(counts),
                          "transport_policy": transport_policy()}, indent=2), flush=True)
        return metrics

    if dry_run:
        return execute()
    # A second foreground process must not race the same paid requests and
    # checkpoints. Keep the lock outside the initially empty output directory.
    import fcntl
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.with_name(destination.name + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This Web run is already running in another process.") from None
        try:
            return execute()
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main() -> None:
    if sys.argv[1:] == []:
        bootstrap()
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_review()
    else:
        raise SystemExit("Run this file without arguments.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Run this same file again to resume its checkpoints.", file=sys.stderr)
        raise SystemExit(130) from None
