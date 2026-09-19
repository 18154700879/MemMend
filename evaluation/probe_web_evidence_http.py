"""Compare the supplied requests demo with a frozen Web B1 request.

Offline by default. --live sends at most six sequential requests with one
credential and no retries. It never changes experiment answers or checkpoints.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
from openai import AsyncOpenAI

from evaluation.prompt_checkpoints import atomic_write_json, file_sha256, payload_sha256, require
from evaluation.replay_reader import _check_saved_run, reader_args
from evaluation.review_web_evidence import METHOD, METHOD_FILES, prepare_jobs
from evaluation import probe_review_http as common
from evaluation.web_http_probe_transport import request_body, requests_probe, sdk_raw_probe
from evaluation.web_review_output_diagnostics import diagnose_review_output
from memory_modules.credential_pool import load_credentials


DEMO_URL = "https://aigc.sankuai.com/v1/openai/native/chat/completions"
DEMO_BODY = {"messages": [{"role": "user", "content": "你好，今天天气如何？"}],
             "model": "userprofile_reader_2", "max_tokens": 50, "stream": False}
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
PROBE_NAMES = ("demo_requests", "demo_sdk", "saved_reader_requests", "b1_requests", "b1_sdk_raw", "b1_sdk_sse", "b1_sdk_false", "b1_sdk_sse_no_thinking")


def public_url(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host += ":" + str(parts.port)
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def generation_settings(body: dict) -> dict:
    return {k: v for k, v in body.items() if k != "messages"}


def prepare_probe(review_dir: Path, qid: str | None = None) -> tuple[dict, object, dict, list]:
    manifest_path = review_dir / "answer_review_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    identity = manifest["identity"]
    require(identity.get("condition_review_method") == METHOD, "This diagnostic requires a Web B1 review")
    require(payload_sha256(identity) == manifest["fingerprint"], "Invalid review manifest fingerprint")
    for name in METHOD_FILES:
        require(file_sha256(ROOT / name) == identity["method_sha256"].get(name),
                "B1 implementation changed; restore the recorded code for exact request replay")
    events = common.history(review_dir, manifest["fingerprint"])
    qid = common.choose_question(events, qid)
    source = Path(manifest["source_run_dir"]).expanduser().resolve()
    require(set(identity["source_files"]) == {"prompt_rows.jsonl", "per_question.jsonl", "run_args.json"},
            "Unexpected source files in B1 manifest")
    for name, expected in identity["source_files"].items():
        require(file_sha256(source / name) == expected, "Original source file changed since B1")
    prompt = common.read_one(source / "prompt_rows.jsonl", qid)
    record = common.read_one(source / "per_question.jsonl", qid)
    _check_saved_run([record], [prompt])
    saved_args = json.loads((source / "run_args.json").read_text())
    settings = identity["settings"]
    args = reader_args(saved_args, model=settings["model"],
                       max_completion_tokens=settings["max_completion_tokens"], concurrency=1)
    require(args.model == DEMO_BODY["model"], "This comparison is for userprofile_reader_2")
    for name, expected in settings.items():
        actual = payload_sha256(getattr(args, name[:-7])) if name.endswith("_sha256") else getattr(args, name)
        require(actual == expected, "Saved reviewer settings cannot be reconstructed exactly")
    jobs, _ = prepare_jobs([record], [prompt], selection="all", sample_size=None,
                           sample_seed=identity["sample_seed"])
    job = jobs[qid]
    require(job["skip_status"] is None, "Selected question has no usable B1 input")
    require(job["input_sha256"] == identity["selected_inputs"][qid], "Reconstructed B1 input differs from checkpoint")
    selected = [e for e in events if e["question_id"] == qid and e["round"] == 1]
    require(all(e["messages_sha256"] == payload_sha256(job["messages"]) for e in selected),
            "Reconstructed B1 messages differ from failed requests")
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    parts = urlsplit(endpoint)
    require(parts.scheme in {"http", "https"} and parts.hostname and not parts.username
            and not parts.password and not parts.query and not parts.fragment,
            "Saved endpoint must be a plain HTTP(S) URL without credentials/query/fragment")
    reader_profile = common.message_profile(prompt["messages"])
    b1_profile = common.message_profile(job["messages"])
    failures = [event for event in events if common.empty_http(event)]
    original_args = reader_args(saved_args, concurrency=1)
    report = {
        "schema_version": 1, "created_at_utc": common.utc_now(), "method": METHOD,
        "review_dir": str(review_dir), "source_run_dir": str(source),
        "review_fingerprint": manifest["fingerprint"], "question_id": qid,
        "demo_endpoint": DEMO_URL, "saved_endpoint": public_url(endpoint),
        "saved_endpoint_matches_demo": endpoint == DEMO_URL,
        "generation_settings": generation_settings(request_body(args, job["messages"])),
        "original_reader_generation_settings": generation_settings(request_body(original_args, prompt["messages"])),
        "sdk_version": importlib.metadata.version("openai"),
        "requests_version": importlib.metadata.version("requests"),
        "input": {"saved_reader_prompt": reader_profile, "b1_prompt": b1_profile,
                  "text_char_difference": b1_profile["text_chars"] - reader_profile["text_chars"],
                  "checkpoint_messages_match": True,
                  "original_answer_visible_to_b1": False, "retrieval_analysis_visible_to_b1": False},
        "history": {"attempts": len(events), "statuses": dict(Counter(e["status"] for e in events)),
                    "http_200_empty_attempts": len(failures),
                    "http_200_empty_seconds": common.percentiles([e["duration_seconds"] for e in failures]),
                    "selected_question_round_one_attempts": selected},
        "probe_policy": {"max_requests": 6, "concurrency": 1, "retries": 0,
                         "same_credential_requested": True, "historical_credential_match": "unknown",
                         "backend_instance_pinned": False,
                         "stop_large_requests_if_both_demo_envelopes_invalid": True},
        "source_hashes": identity["source_files"], "manifest_sha256": file_sha256(manifest_path),
        "probes": [], "applied_revisions": 0, "judge_calls": 0,
        "notes": [
            "requests stream=True controls client body reading; JSON stream=True requests model SSE.",
            "The demo uses max_tokens=50; a valid reasoning-only or length-limited envelope is transport evidence, not a complete answer.",
            "Saved Reader input is tested with B1 generation settings; this is not a full historical rerun.",
            "One fixed credential does not pin a backend instance; sequential observations may differ with load and time.",
            "By default request and response text stay in memory. --save-b1-content saves only final response content in a separate diagnostic file.",
        ],
    }
    return report, args, job, prompt["messages"]


def interpretation(probes: list[dict]) -> dict:
    by_name = {probe["name"]: probe for probe in probes}
    if not probes:
        return {"finding": "offline_only"}
    demo = [by_name.get(name) for name in ("demo_requests", "demo_sdk")]
    if all(demo) and not any(row.get("response_envelope_valid") for row in demo):
        return {"finding": "both_short_demo_envelopes_failed",
                "next": "Check endpoint, credential, route and service before sending full saved inputs."}
    if len(probes) < 6:
        return {"finding": "diagnostic_incomplete"}
    raw, sdk = by_name["b1_requests"], by_name["b1_sdk_raw"]
    control_issues = []
    full = [by_name[name] for name in ("saved_reader_requests", "b1_requests", "b1_sdk_raw", "b1_sdk_sse")]
    for row in full:
        actual_url = row.get("actual_request_url") or (row.get("wire_request") or {}).get("actual_url")
        checks = {
            "actual_url_matches_requested": actual_url == row.get("endpoint") if actual_url else None,
            "authorization_matches_selected_credential": row.get("authorization_matches_selected_credential"),
            "wire_request_matches_expected_json": row.get("wire_request_matches_expected_json"),
        }
        for field, matched in checks.items():
            if matched is not True:
                control_issues.append({"probe": row["name"], "field": field,
                                       "status": "mismatch" if matched is False else "unobserved"})
    if len({row.get("endpoint") for row in full}) != 1:
        control_issues.append({"field": "full_request_endpoints", "status": "mismatch"})
    raw_hash = (raw.get("wire_request") or {}).get("json_sha256")
    sdk_hash = (sdk.get("wire_request") or {}).get("json_sha256")
    if not raw_hash or not sdk_hash or raw_hash != sdk_hash:
        control_issues.append({"field": "same_b1_nonstream_wire_json", "status":
                               "mismatch" if raw_hash and sdk_hash else "unobserved"})
    if control_issues:
        return {"finding": "comparison_not_controlled", "issues": control_issues,
                "note": "Inspect raw outcomes, but do not attribute differences solely to client, input or streaming."}
    findings = []
    if raw.get("response_envelope_valid") != sdk.get("response_envelope_valid"):
        findings.append("same_b1_body_different_client_outcomes")
    if by_name["saved_reader_requests"].get("complete") and not raw.get("complete"):
        findings.append("saved_reader_input_completed_b1_input_did_not")
    if by_name["b1_sdk_sse"].get("complete") and not sdk.get("complete"):
        findings.append("b1_completed_only_in_sse_sdk_comparison")
    if raw.get("complete") and sdk.get("complete"):
        findings.append("b1_completed_with_both_nonstream_clients_now")
    return {"findings": findings or ["inspect_per_request_status_timing_and_server_ids"],
            "note": "A single sequential comparison identifies hypotheses, not a causal explanation or stable recovery."}


async def sse_probe(args: object, credential: str, messages: list, *, timeout: float, secrets: tuple) -> tuple[dict, str]:
    wire = {}

    async def observe(request: httpx.Request) -> None:
        wire.update(body_bytes=len(request.content), body_sha256=hashlib.sha256(request.content).hexdigest(),
                    json_sha256=payload_sha256(json.loads(request.content)), actual_url=public_url(str(request.url)),
                    authorization_matches_selected_credential=request.headers.get("authorization") == "Bearer " + credential)

    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=credential, max_retries=0,
                         http_client=httpx.AsyncClient(event_hooks={"request": [observe]},
                                                       timeout=httpx.Timeout(timeout, connect=min(15., timeout))))
    try:
        result, text = await common.probe_one(client, args, messages, streaming=True, timeout=timeout,
                                               secrets=secrets, wire=wire)
        # A complete SSE envelope can contain only reasoning or hit its token
        # limit. Keep transport completion separate from a usable final answer.
        result["response_envelope_valid"] = bool(
            result.get("http_status") == 200 and result.get("body_bytes", 0) > 0
            and not result.get("upstream_error") and not result.get("malformed_events")
            and result.get("finish_reason") in common.FINISH_REASONS
            and (result.get("done_marker") or result.get("content_type") in
                 {"application/json", "application/problem+json"}))
        result["authorization_matches_selected_credential"] = wire.get("authorization_matches_selected_credential")
        return result, text
    finally:
        await client.close()


def review_validation(text: str, result: dict, job: dict) -> None:
    if not result.get("complete"):
        return
    result["review_validation"] = diagnose_review_output(text, job)


def save_final_content(text: str, result: dict, job: dict, report: dict, output: Path,
                       secrets: tuple[str, ...]) -> None:
    """Optional final-content artifact; no input messages or reasoning channel."""
    original_hash = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
    redacted = text
    replacements = 0
    for secret in sorted(set(secrets), key=len, reverse=True):
        if secret:
            replacements += redacted.count(secret)
            redacted = redacted.replace(secret, "[REDACTED_CREDENTIAL]")
    destination = output.parent / (result["name"] + ".final_content.json")
    require(not destination.exists(), "Final-content capture already exists; use a new diagnostic directory")
    value = {"schema_version": 1, "question_id": job["question_id"],
             "source_review_fingerprint": report["review_fingerprint"], "probe": result["name"],
             "messages_sha256": result["input"]["messages_sha256"],
             "request_json_sha256": result["request_json_sha256"],
             "transport_complete": bool(result.get("complete")),
             "original_content_chars": len(text), "original_content_sha256": original_hash,
             "credential_replacements": replacements, "final_content": redacted,
             "review_validation": result.get("review_validation"),
             "note": "New diagnostic generation, not the previously unsaved output; final content only. "
                     "No answer revision or score is applied. Incomplete transport can leave partial content."}
    atomic_write_json(destination, value)
    result["final_content_file"] = destination.name
    result["final_content_file_sha256"] = file_sha256(destination)


def no_thinking_variant(report: dict, args: object, job: dict) -> tuple[object, dict]:
    """One explicit diagnostic intervention after the frozen input was verified."""
    baseline = request_body(args, job["messages"], stream=True)
    modified_args = SimpleNamespace(**{**vars(args), "reader_enable_thinking": False})
    body = request_body(modified_args, job["messages"], stream=True)
    expected = {**baseline, "chat_template_kwargs": {"enable_thinking": False}}
    require(body == expected, "No-thinking diagnostic changed unrelated request fields")
    require(body != baseline, "The saved request already disables thinking; this comparison would change nothing")
    report["diagnostic_intervention"] = {
        "kind": "disable_thinking", "baseline_request_json_sha256": payload_sha256(baseline),
        "variant_request_json_sha256": payload_sha256(body),
        "changed_request_fields": {"chat_template_kwargs": {"enable_thinking": False}},
        "messages_unchanged": body["messages"] == baseline["messages"],
        "model_support_confirmed": False,
        "note": "The project supports constructing this custom field; private server support is not established. "
                "This changes generation settings and must not be merged into the frozen B1 experiment.",
    }
    report["effective_probe_generation_settings"] = generation_settings(body)
    return modified_args, body


def completion_budget_variant(report: dict, args: object, job: dict, budget: int) -> tuple[object, dict]:
    """Override only this diagnostic's output budget after verifying frozen B1."""
    require(type(budget) is int and budget > 0, "Completion budget must be a positive integer")
    baseline = request_body(args, job["messages"], stream=True)
    modified_args = SimpleNamespace(**{**vars(args), "max_completion_tokens": budget})
    body = request_body(modified_args, job["messages"], stream=True)
    require(body == {**baseline, "max_tokens": budget}, "Budget override changed unrelated request fields")
    report["diagnostic_intervention"] = {
        "kind": "completion_budget_override",
        "baseline_max_tokens": baseline["max_tokens"], "requested_max_tokens": budget,
        "baseline_request_json_sha256": payload_sha256(baseline),
        "variant_request_json_sha256": payload_sha256(body),
        "changed_request_fields": {"max_tokens": budget},
        "messages_unchanged": body["messages"] == baseline["messages"],
        "note": "Standalone generation-budget diagnostic; the saved B1 settings remain unchanged. "
                "The effective server/context limit is not established by the requested budget.",
    }
    report["effective_probe_generation_settings"] = generation_settings(body)
    return modified_args, body


async def run_live(report: dict, args: object, job: dict, reader_messages: list, output: Path,
                   *, timeout: float, key_index: int = 1, only: str = "all",
                   save_b1_content: bool = False) -> None:
    require(only == "all" or only in PROBE_NAMES, "Unknown diagnostic probe")
    credentials = load_credentials(keys_env=args.api_keys_env, single_env=args.api_key_env)
    require(1 <= key_index <= len(credentials), "Missing Reader credentials or key index outside the pool")
    credential, secrets = credentials[key_index - 1], tuple(credentials)
    report["probe_policy"].update(selected_key_index=key_index, credential_pool_size=len(credentials),
                                  request_timeout_seconds=timeout)
    report["proxy_environment_set"] = {name: bool(os.getenv(name)) for name in PROXY_VARIABLES}
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    call_args = args
    b1_body = request_body(args, job["messages"])
    variants = [
        ("demo_requests", "requests", DEMO_URL, DEMO_BODY),
        ("demo_sdk", "sdk", DEMO_URL, DEMO_BODY),
        ("saved_reader_requests", "requests", endpoint, request_body(args, reader_messages)),
        ("b1_requests", "requests", endpoint, b1_body),
        ("b1_sdk_raw", "sdk", endpoint, b1_body),
        ("b1_sdk_sse", "sse", endpoint, request_body(args, job["messages"], stream=True)),
    ]
    if only == "b1_sdk_sse_no_thinking":
        call_args, body = no_thinking_variant(report, args, job)
        variants = [(only, "sse", endpoint, body)]
    elif only == "b1_sdk_false":
        variants = [(only, "sdk", endpoint, request_body(args, job["messages"], stream=False))]
    elif only != "all":
        variants = [variant for variant in variants if variant[0] == only]
    report["probe_policy"].update(max_requests=len(variants), selection=only,
                                  save_b1_final_content=save_b1_content,
                                  stop_large_requests_if_both_demo_envelopes_invalid=only == "all")
    for name, client_kind, url, body in variants:
        print(f"[web-http-probe] Starting {name}; timeout={timeout:g}s; retries=0", flush=True)
        if client_kind == "requests":
            result, text = await asyncio.to_thread(requests_probe, url, credential, body,
                                                    timeout=timeout, secrets=secrets)
        elif client_kind == "sdk":
            result, text = await sdk_raw_probe(url, credential, body, timeout=timeout, secrets=secrets)
        else:
            result, text = await sse_probe(call_args, credential, job["messages"], timeout=timeout, secrets=secrets)
        result.update(name=name, endpoint=public_url(url), client_kind=client_kind,
                      input=common.message_profile(body["messages"]),
                      request_parameters=generation_settings(body), request_json_sha256=payload_sha256(body))
        observed_hash = (result.get("wire_request") or {}).get("json_sha256")
        result["wire_request_matches_expected_json"] = (observed_hash == payload_sha256(body)
                                                       if observed_hash is not None else None)
        if name.startswith("b1_"):
            review_validation(text, result, job)
            if save_b1_content:
                save_final_content(text, result, job, report, output, secrets)
        report["probes"].append(result)
        report["interpretation"] = (interpretation(report["probes"]) if only == "all" else {
            "finding": "single_probe_completed", "probe": name,
            "transport_complete": bool(result.get("complete")),
            "review_validation_valid": (result.get("review_validation") or {}).get("valid"),
            "note": "A new diagnostic generation; this single call is not a paired transport comparison."})
        atomic_write_json(output, report)
        print("[web-http-probe] " + json.dumps({k: result.get(k) for k in
            ("name", "status", "http_status", "body_bytes", "response_envelope_valid", "elapsed_seconds")}), flush=True)
        if result.get("status") == "interrupted":
            break
        if name == "demo_sdk" and not any(p.get("response_envelope_valid") for p in report["probes"]):
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_dir", type=Path)
    parser.add_argument("--question-id", help="An unresolved round-one HTTP-empty case; otherwise selected from transport history")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=180.)
    parser.add_argument("--max-completion-tokens", type=int,
                        help="Override only the b1_sdk_sse diagnostic budget; keep saved B1 settings")
    parser.add_argument("--key-index", type=int, default=1)
    parser.add_argument("--only", choices=("all", *PROBE_NAMES), default="all", help="Run one selected probe instead of the full six-call comparison")
    parser.add_argument("--save-b1-content", action="store_true", help="Save final B1 content in a separate diagnostic JSON file; no reasoning channel, scoring or answer updates")
    parser.add_argument("--without-proxy", action="store_true", help="Remove HTTP/HTTPS/ALL proxy environment variables in this diagnostic process after credential bootstrap")
    parser.add_argument("--live", action="store_true", help="Send at most six diagnostic requests; never score or change answers")
    options = parser.parse_args()
    require(math.isfinite(options.timeout) and 0 < options.timeout <= 500, "Timeout must be within (0, 500] seconds")
    require(options.key_index > 0, "Key index is one-based")
    if options.max_completion_tokens is not None:
        require(options.max_completion_tokens > 0, "Completion budget must be a positive integer")
        require(options.only == "b1_sdk_sse", "Budget override requires --only b1_sdk_sse")
    review_dir = options.review_dir.expanduser().resolve()
    report, args, job, reader_messages = prepare_probe(review_dir, options.question_id)
    if options.max_completion_tokens is not None:
        args, _ = completion_budget_variant(report, args, job, options.max_completion_tokens)
    if options.only == "b1_sdk_sse_no_thinking":
        no_thinking_variant(report, args, job)
    destination = (options.output_dir or review_dir.with_name(review_dir.name + "_http_comparison_" +
        common.utc_now().replace(":", "").replace(".", "_") + f"_{os.getpid()}")).expanduser().resolve()
    source = Path(report["source_run_dir"])
    require(not destination.is_relative_to(review_dir) and not destination.is_relative_to(source),
            "Diagnostic output must be outside source and B1 output directories")
    require(not destination.exists(), "Use a new diagnostic output directory")
    destination.mkdir(parents=True)
    output = destination / "report.json"
    report.update(live_requested=options.live, interpretation=interpretation([]))
    report["probe_policy"].update(max_requests=6 if options.only == "all" else 1,
                                  selection=options.only, save_b1_final_content=options.save_b1_content,
                                  stop_large_requests_if_both_demo_envelopes_invalid=options.only == "all")
    report["proxy_environment_before_option"] = {name: bool(os.getenv(name)) for name in PROXY_VARIABLES}
    report["without_proxy_requested"] = options.without_proxy
    if options.without_proxy and options.live:
        for name in PROXY_VARIABLES:
            os.environ.pop(name, None)
    atomic_write_json(output, report)
    print(json.dumps({key: report[key] for key in ("question_id", "saved_endpoint", "saved_endpoint_matches_demo",
        "generation_settings", "input", "probe_policy")}, ensure_ascii=False, indent=2), flush=True)
    if "diagnostic_intervention" in report:
        print(json.dumps({key: report[key] for key in ("diagnostic_intervention", "effective_probe_generation_settings")},
                         ensure_ascii=False, indent=2), flush=True)
    if options.live:
        asyncio.run(run_live(report, args, job, reader_messages, output,
                             timeout=options.timeout, key_index=options.key_index,
                             only=options.only, save_b1_content=options.save_b1_content))
    require(file_sha256(review_dir / "answer_review_manifest.json") == report["manifest_sha256"],
            "B1 run changed during the probe; use a stable completed run")
    require(all(file_sha256(source / name) == expected for name, expected in report["source_hashes"].items()),
            "Source input changed during the probe")
    report["source_and_manifest_unchanged"] = True
    atomic_write_json(output, report)
    print(f"[web-http-probe] Report: {output}", flush=True)
    for result in report["probes"]:
        if result.get("final_content_file"):
            print(f"[web-http-probe] Final content: {output.parent / result['final_content_file']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[web-http-probe] Interrupted; completed request metadata remains in the separate report.", file=sys.stderr)
        raise SystemExit(130) from None
