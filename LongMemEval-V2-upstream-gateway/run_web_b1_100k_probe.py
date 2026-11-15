"""Run one Web B1 100,000-token comparison with original thinking. Save in the repo root; no arguments.

This script makes one real model request when run. It uses the existing key
bootstrap, requests 100,000 tokens, and never changes experiment scores.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REVIEW_NAME = (
    "upstream_gateway_web_prefilter_top10_20260901_130444"
    "_review_web_evidence_b1_20260916"
)
PREVIOUS_TIME = "2026-09-16T161455_759987+0000_846781"
QUESTION_ID = "05cce9b3"
BASELINE_MAX_TOKENS = 40000
MAX_TOKENS = 100000
TIMEOUT_SECONDS = 1200
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
KEY_INDEX = 1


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


def run_probe() -> None:
    from evaluation import probe_web_evidence_http as probe

    review_dir = ROOT / "runs" / REVIEW_NAME
    previous_file = review_dir.with_name(
        review_dir.name + "_http_comparison_" + PREVIOUS_TIME
    ) / "report.json"
    previous = json.loads(previous_file.read_text(encoding="utf-8"))
    previous_rows = [
        p for p in previous["probes"] if p.get("name") == "b1_sdk_sse"
    ]
    probe.require(len(previous_rows) == 1, "Expected one previous SSE result")
    prior = previous_rows[0]
    report, args, job, reader = probe.prepare_probe(review_dir, QUESTION_ID)
    args, body = probe.completion_budget_variant(
        report, args, job, BASELINE_MAX_TOKENS
    )
    report["comparison_budget_setup"] = report["diagnostic_intervention"]
    probe.require(previous["question_id"] == QUESTION_ID, "Prior question differs")
    probe.require(previous["review_fingerprint"] == report["review_fingerprint"],
                  "Prior experiment differs")
    probe.require(prior.get("wire_request_matches_expected_json") is True,
                  "Previous request was not verified on the wire")
    probe.require(probe.payload_sha256(body) == prior["request_json_sha256"],
                  "40,000-token baseline differs from the previous request")
    probe.require(previous["probe_policy"]["selected_key_index"] == KEY_INDEX,
                  "Previous credential pool index differs")
    # The request differs from the verified 40k baseline only in max_tokens.
    args, _ = probe.completion_budget_variant(report, args, job, MAX_TOKENS)
    report["comparison_baseline"] = {
        "report_file": str(previous_file),
        "report_sha256": probe.file_sha256(previous_file),
        "request_json_sha256": prior["request_json_sha256"],
        "status": prior.get("status"),
        "usage": prior.get("usage"),
        "same_credential_pool_index": True,
        "historical_credential_match": "unknown",
    }
    stamp = probe.common.utc_now().replace(":", "").replace(".", "_")
    destination = review_dir.with_name(
        review_dir.name + "_thinking_100000_" + stamp + f"_{os.getpid()}"
    ).resolve()
    source = Path(report["source_run_dir"]).resolve()
    probe.require(not destination.is_relative_to(review_dir.resolve())
                  and not destination.is_relative_to(source),
                  "Diagnostic output must be outside experiment directories")
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "report.json"
    report.update(live_requested=True, interpretation=probe.interpretation([]))
    report["probe_policy"].update(
        max_requests=1, selection="b1_sdk_sse",
        save_b1_final_content=True, stop_large_requests_if_both_demo_envelopes_invalid=False,
        request_timeout_seconds=TIMEOUT_SECONDS,
    )
    previous_body_limit = probe.common.MAX_BODY_BYTES
    report["runtime_overrides"] = {
        "previous_request_timeout_seconds": previous["probe_policy"].get(
            "request_timeout_seconds"
        ),
        "request_timeout_seconds": TIMEOUT_SECONDS,
        "previous_response_body_limit_bytes": previous_body_limit,
        "response_body_limit_bytes": MAX_RESPONSE_BYTES,
        "note": "Local diagnostic limits only; saved experiment code and settings are unchanged.",
    }
    report["proxy_environment_before_option"] = {
        name: bool(os.getenv(name)) for name in probe.PROXY_VARIABLES
    }
    report["without_proxy_requested"] = previous.get("without_proxy_requested", False)
    if report["without_proxy_requested"]:
        for name in probe.PROXY_VARIABLES:
            os.environ.pop(name, None)
    probe.atomic_write_json(output, report)
    print(json.dumps({
        "question_id": QUESTION_ID,
        "effective_probe_generation_settings": report["effective_probe_generation_settings"],
        "diagnostic_intervention": report["diagnostic_intervention"],
        "max_requests": 1, "timeout_seconds": TIMEOUT_SECONDS,
        "response_body_limit_bytes": MAX_RESPONSE_BYTES,
    }, indent=2, ensure_ascii=False), flush=True)
    # Larger SSE responses must not be cut off by the old 16 MiB probe cap.
    # Restore the module setting even if the request fails or is interrupted.
    try:
        probe.common.MAX_BODY_BYTES = MAX_RESPONSE_BYTES
        asyncio.run(probe.run_live(
            report, args, job, reader, output, timeout=TIMEOUT_SECONDS,
            key_index=KEY_INDEX, only="b1_sdk_sse", save_b1_content=True,
        ))
    finally:
        probe.common.MAX_BODY_BYTES = previous_body_limit
    probe.require(probe.file_sha256(review_dir / "answer_review_manifest.json")
                  == report["manifest_sha256"], "B1 manifest changed during probe")
    probe.require(all(probe.file_sha256(source / name) == expected
                      for name, expected in report["source_hashes"].items()),
                  "Source files changed during probe")
    probe.require(probe.file_sha256(previous_file)
                  == report["comparison_baseline"]["report_sha256"],
                  "Previous diagnostic changed during probe")
    report["source_and_manifest_unchanged"] = True
    probe.atomic_write_json(output, report)
    print("Report:", output, flush=True)
    fields = (
        "status", "request_parameters", "finish_reason", "usage",
        "content_chars", "reasoning_chars", "elapsed_seconds",
        "response_envelope_valid", "wire_request_matches_expected_json",
        "complete", "review_validation",
    )
    for result in report["probes"]:
        print(json.dumps({k: result.get(k) for k in fields}, indent=2,
                         ensure_ascii=False), flush=True)
        if result.get("final_content_file"):
            print("Final content:", destination / result["final_content_file"], flush=True)


def main() -> None:
    if sys.argv[1:] == []:
        bootstrap()
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_probe()
    else:
        raise SystemExit("Run this file without arguments.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
