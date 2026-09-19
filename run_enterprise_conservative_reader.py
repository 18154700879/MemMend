#!/usr/bin/env python3
"""Enterprise v7 conservative Reader. Run without arguments; may be copied as test.py.

One boxed revision per selected question, using saved evidence and the old answer.
Unchanged answers are retained without declaring their support verified.
Candidate scores are diagnostic: no source answer or official score is replaced.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_NAME = "upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050"
OUTPUT_NAME = SOURCE_NAME + "_conservative_reader_v7_dev24_20260918"
CONCURRENCY = 4
MAX_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 450
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
DRY_RUN = False

from evaluation.harness import (LLM_EVAL_FUNCTIONS, build_reader_request,
    create_async_client, make_eval_config, require, score_prediction, utc_now_iso)
from evaluation.prompt_checkpoints import atomic_write_json, atomic_write_jsonl, file_sha256, payload_sha256
from evaluation.replay_reader import _check_saved_run, load_rows, reader_args
from evaluation.review_reader import ReviewStore
from evaluation import probe_review_http as transport
from evaluation.enterprise_pilot_selection import (select_questions, SELECTION_PROVENANCE,
    SELECTION_POLICY, CASE_RATIONALES)
from memory_modules import enterprise_conservative_reader_v7 as protocol
from memory_modules.credential_pool import load_credentials
from memory_modules.web_review_packet import is_web_prompt
from evaluation.qa_eval_metrics import extract_boxed_answer, is_unknown, OPENAI_MAX_RETRIES

METHOD = protocol.METHOD
READER_SCOPE = "conservative_reader_revision"
METHOD_FILES = (
    "run_enterprise_evidence_pilot.py", "run_enterprise_conservative_reader.py",
    "memory_modules/enterprise_conservative_reader_v7.py",
    "memory_modules/enterprise_facts_reader_v6.py",
    "memory_modules/enterprise_blind_reader_v5.py", "memory_modules/enterprise_ui_facts.py",
    "memory_modules/enterprise_evidence_pilot.py", "evaluation/enterprise_pilot_selection.py",
    "memory_modules/web_review_packet.py", "memory_modules/answer_verification.py",
    "memory_modules/answer_conditions_v2.py", "memory_modules/answer_conditions.py",
    "memory_modules/focused_search.py",
    "memory_modules/condition_evidence.py", "memory_modules/action_timing.py",
    "memory_modules/credential_pool.py", "evaluation/harness.py",
    "evaluation/probe_review_http.py", "evaluation/review_reader.py",
    "evaluation/replay_reader.py", "evaluation/qa_eval_metrics.py", "evaluation/prompt_checkpoints.py",
)


def bootstrap():
    keys = Path(os.environ.get("KEYS_FILE", ROOT / "keys_pool/set_keys.sh"))
    if not keys.is_absolute():
        keys = ROOT / keys
    require(keys.is_file(), "Missing keys_pool/set_keys.sh (or KEYS_FILE)")
    command = r'''
set +x
set -eo pipefail
if ! source "$1" >/dev/null 2>&1; then
  set +x
  echo 'ERROR: failed to load Reader/Judge credentials' >&2
  exit 1
fi
set +x
set +u
if [ -z "$READER_API_KEYS" ]; then export READER_API_KEYS="$OPENAI_API_KEYS"; fi
if [ -z "$READER_API_KEY" ]; then export READER_API_KEY="$OPENAI_API_KEY"; fi
if [ -z "$EVALUATOR_API_KEYS" ]; then export EVALUATOR_API_KEYS="$OPENAI_API_KEYS"; fi
if [ -z "$EVALUATOR_API_KEY" ]; then export EVALUATOR_API_KEY="$OPENAI_API_KEY"; fi
export READER_API_KEYS READER_API_KEY EVALUATOR_API_KEYS EVALUATOR_API_KEY
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$2" "$3" --bootstrapped
'''
    raise SystemExit(subprocess.run(["bash", "-c", command, "enterprise-pilot", str(keys),
        sys.executable, str(Path(__file__).resolve())], cwd=ROOT).returncode)


def explicit_thinking_request(args, messages):
    request = build_reader_request(args, messages)
    extra = dict(request.get("extra_body") or {})
    template = dict(extra.get("chat_template_kwargs") or {})
    template["enable_thinking"] = True
    extra["chat_template_kwargs"] = template
    request["extra_body"] = extra
    return request


async def request_once(job, *, client, args, store):
    previous = store.attempts(job, 1)
    message_hash = payload_sha256(job["messages"])
    require(all(e["messages_sha256"] == message_hash for e in previous), "Review input changed")
    for event in previous:
        if event["status"] == "ok":
            return event
    number = len(previous) + 1
    path = store.root / job["question_id"] / "round_1" / f"attempt_{number:06d}.json"
    require(not path.exists(), "Refusing to overwrite a transport attempt")
    secrets = tuple(load_credentials(keys_env=args.api_keys_env, single_env=args.api_key_env))
    started = time.monotonic()
    result, text = await transport.probe_one(client, args, job["messages"], streaming=True,
        timeout=REQUEST_TIMEOUT_SECONDS, secrets=secrets)
    complete = result.get("complete") is True and bool(text.strip())
    status = "ok" if complete else result["status"]
    body = explicit_thinking_request(args, job["messages"])
    body.pop("timeout", None)
    body.update(body.pop("extra_body", None) or {})
    body["stream"] = True
    event = {
        "round": 1, "attempt": number, "messages_sha256": message_hash,
        "scope": READER_SCOPE, "candidate_answer_visible": True,
        "status": status, "retryable": not complete, "response_raw": text if complete else "",
        "usage": result.get("usage"), "finish_reason": result.get("finish_reason"),
        "duration_seconds": time.monotonic() - started, "timestamp_utc": utc_now_iso(),
        "error_type": result.get("error_type") or (None if complete else status),
        "request_parameters": {k: v for k, v in body.items() if k != "messages"},
        "expected_request_json_sha256": payload_sha256(body), "wire_request_verified": False,
        "http": {"status": result.get("http_status"), "content_type": result.get("content_type"),
                 "response_bytes": result.get("body_bytes")},
        "transport": {k: result.get(k) for k in (
            "status", "complete", "done_marker", "finish_reason", "body_bytes", "content_chars",
            "reasoning_chars", "first_body_byte_seconds", "first_content_seconds", "first_reasoning_seconds",
            "last_body_byte_seconds", "elapsed_seconds", "malformed_events", "upstream_error")},
    }
    store.save(path, job, event)
    if status == "interrupted":
        raise asyncio.CancelledError
    return event


async def diagnose_one(job, *, client, args, store):
    base = {"terminal": True, "decision": None, "candidate_answer": None,
            "candidate_applied": False, "semantic_entailment_checked": False,
            "candidate_answer_visible": True, "scope": READER_SCOPE,
            "provenance_policy": "program_owned_packet_provenance",
            "citation_policy": "no_model_citation_claim",
            "packet_diagnostics": job["packet_diagnostics"]}
    if job["skip_status"]:
        return {**base, "status": job["skip_status"], "skip_detail": job.get("skip_detail")}
    event = await request_once(job, client=client, args=args, store=store)
    if event["status"] != "ok":
        print("[enterprise-conservative-reader] " + json.dumps({"question_id": job["question_id"],
            "status": event["status"], "seconds": round(event["duration_seconds"], 3)}), flush=True)
        return {**base, "status": "review_failed", "terminal": False, "failure_status": event["status"]}
    try:
        proposal = protocol.parse_assessment(event["response_raw"])
        validation = protocol.validate_assessment(proposal, job)
    except (ValueError, TypeError, RecursionError):
        proposal = None
        validation = {"valid": False, "errors": ["invalid_final_answer"], "candidate_answer": None}
    base.update(proposal=proposal, validation=validation)
    if not validation["valid"]:
        return {**base, "status": "invalid_review"}
    decision = validation["decision"]
    answer = validation.get("candidate_answer")
    status = {"KEEP": "kept", "CORRECT": "correction_proposed", "NEED_EVIDENCE": "needs_evidence"}[decision]
    if decision == "CORRECT" and answer == job["candidate_final"]:
        status = "unchanged_proposal"
    return {**base, "status": status, "decision": decision, "candidate_answer": answer,
            "assessment": validation.get("normalized_proposal", proposal)}


async def generate_reviews(args, jobs, store):
    from tqdm import tqdm
    outputs, pending = {}, []
    for qid, job in jobs.items():
        saved = store.result(job)
        if saved and saved["terminal"]:
            outputs[qid] = saved
        elif job["skip_status"]:
            outputs[qid] = store.finish(job, await diagnose_one(job, client=None, args=args, store=store))
        else:
            pending.append(job)
    print(f"[enterprise-conservative-reader] retained={len(outputs)} pending={len(pending)}; one request per pending question", flush=True)
    if not pending:
        return outputs
    original_client = create_async_client(args.base_url, args.api_keys_env, args.api_key_env,
        args.api_key_file, REQUEST_TIMEOUT_SECONDS)
    client = original_client.with_options(max_retries=0)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    old_builder, old_limit = transport.build_reader_request, transport.MAX_BODY_BYTES
    # One isolated event loop owns this adapter, including all concurrent requests.
    transport.build_reader_request, transport.MAX_BODY_BYTES = explicit_thinking_request, MAX_RESPONSE_BYTES
    tasks = []

    async def run(job):
        async with semaphore:
            result = await diagnose_one(job, client=client, args=args, store=store)
            return job["question_id"], store.finish(job, result)

    try:
        tasks = [asyncio.create_task(run(job)) for job in pending]
        with tqdm(total=len(tasks), desc="Enterprise conservative Reader", unit="q") as progress:
            for task in asyncio.as_completed(tasks):
                qid, value = await task
                outputs[qid] = value
                progress.update(1)
        return outputs
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
            await original_client.close()
        finally:
            transport.build_reader_request, transport.MAX_BODY_BYTES = old_builder, old_limit


def backlog_entry(job, result):
    """Only evidence/packet problems enter this queue; transport is separate."""
    status = result["status"]
    if status == "needs_evidence":
        proposal = result["assessment"]
        kind, gap = proposal["gap_type"], proposal["gap"]
        route = "retrieval_candidate"
    elif job["skip_status"]:
        kind = ("no_saved_sources" if status in {"no_saved_sources", "no_raw_saved_sources"}
                else "missing_observation" if status == "source_scope_requires_observation"
                else "saved_packet_integrity")
        gap = job.get("skip_detail") or status
        route = "retrieve_missing_sources" if kind in {"no_saved_sources", "missing_observation"} else "repair_saved_packet_first"
    else:
        return None
    return {"question_id": job["question_id"], "question": job["question"], "gap_type": kind,
        "gap": gap, "route": route, "source_ids": list(job["catalog"]["sources"]),
        "input_sha256": job["input_sha256"], "automatic_retrieval_performed": False,
        "diagnosis_verified": False, "note": "A gap report is not proof the requested feature is absent."}


def correct(row):
    return bool(row["score_bool"] and not row["is_unknown"])


def score_candidates(jobs, outputs, records, prompts, args, destination, fingerprint):
    config, rows, new, reused = make_eval_config(args), [], 0, 0
    for qid, job in jobs.items():
        source, result = records[qid], outputs[qid]
        row = {"question_id": qid, "group": job["group"], "status": result["status"],
            "scope": READER_SCOPE, "candidate_answer_visible": True,
            "baseline_answer": job["candidate_final"], "baseline_score": correct(source),
            "candidate_answer": result.get("candidate_answer"), "candidate_score": None,
            "candidate_applied": False, "outcome": "not_proposed"}
        if result["status"] == "unchanged_proposal":
            row["outcome"] = "unchanged_proposal"
        if result["status"] == "correction_proposed":
            answer = result["candidate_answer"]
            # The complete answer is judged. Reviewer explanations/old claims are
            # excluded so they cannot contradict or rescue a deficient final answer.
            text = "\\boxed{" + answer + "}"
            output_hash = payload_sha256(text)
            path = destination / "score_checkpoints" / f"{qid}.json"
            if path.is_file():
                cached = json.loads(path.read_text())
                require(cached.get("run_fingerprint") == fingerprint and cached.get("question_id") == qid
                    and cached.get("output_sha256") == output_hash and type(cached.get("score_bool")) is bool,
                    "Candidate score checkpoint identity mismatch")
                score = cached["score_bool"]
                reused += 1
            else:
                judge = {k: prompts[qid][k] for k in ("eval_name", "eval_function", "answer_gold", "question_item")
                         if k in prompts[qid]}
                judge.update(response_raw=text, response_parsed_boxed=extract_boxed_answer(text), is_unknown=is_unknown(answer))
                score = bool(score_prediction(judge, config)[0])
                atomic_write_json(path, {"run_fingerprint": fingerprint, "question_id": qid,
                    "output_sha256": output_hash, "score_bool": score})
                new += 1
            row["candidate_score"] = score
            row["outcome"] = ("both_correct" if score else "regressed") if row["baseline_score"] else (
                              "improved" if score else "both_wrong")
        rows.append(row)
    return rows, new, reused


def summarize_rows(rows):
    n, before = len(rows), sum(r["baseline_score"] for r in rows)
    candidates = [r for r in rows if r["candidate_score"] is not None]
    improved = [r["question_id"] for r in candidates if r["outcome"] == "improved"]
    regressed = [r["question_id"] for r in candidates if r["outcome"] == "regressed"]
    after = before + len(improved) - len(regressed)
    return {"selected_questions": n, "statuses": dict(Counter(r["status"] for r in rows)),
        "scope": READER_SCOPE, "candidate_answer_visible": True,
        "kept_answers": sum(r["status"] in {"kept", "unchanged_proposal"} for r in rows),
        "proposed_corrections": sum(r["status"] == "correction_proposed" for r in rows),
        "scored_candidates": len(candidates), "baseline_correct": before,
        "baseline_accuracy": before / n if n else None, "improved": len(improved), "regressed": len(regressed),
        "improved_ids": improved, "regressed_ids": regressed, "net_correct_change": len(improved) - len(regressed),
        "if_proposals_applied_correct": after, "if_proposals_applied_accuracy": after / n if n else None,
        "candidate_correct": sum(r["candidate_score"] for r in candidates),
        "applied_revisions": 0, "counterfactual_only": True}


def run_pilot(*, run_dir=None, output_dir=None, dry_run=False, selection=None):
    source = Path(run_dir or ROOT / "runs" / SOURCE_NAME).expanduser().resolve()
    destination = Path(output_dir or ROOT / "runs" / OUTPUT_NAME).expanduser().resolve()
    require(not destination.is_relative_to(source) and not source.is_relative_to(destination),
            "Pilot output must be a separate directory outside the source")
    require(type(CONCURRENCY) is int and CONCURRENCY > 0, "Invalid concurrency")
    require(type(MAX_TOKENS) is int and MAX_TOKENS > 0, "Invalid token budget")
    require(protocol.CANDIDATE_ANSWER_VISIBLE is True, "Conservative Reader must expose the old answer")
    require(math.isfinite(REQUEST_TIMEOUT_SECONDS) and 0 < REQUEST_TIMEOUT_SECONDS < 500,
            "Pilot deadline must be below the deployment 500-second cutoff")
    paths = {name: source / name for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}
    require(all(path.is_file() for path in paths.values()), f"Source run files are required: {source}")
    source_hashes = {name: file_sha256(path) for name, path in paths.items()}
    records, prompts = load_rows(paths["per_question.jsonl"]), load_rows(paths["prompt_rows.jsonl"])
    _check_saved_run(records, prompts)
    require(all(type(r.get("score_bool")) is bool and type(r.get("is_unknown")) is bool for r in records),
            "Source grades must be complete")
    saved_args = json.loads(paths["run_args.json"].read_text())
    require(saved_args.get("domain") in {None, "enterprise"}, "Enterprise pilot excludes other domains including Web")
    require(saved_args.get("domain") == "enterprise" or any(re.search(r"service[-\s]*now", r["question_text"], re.I)
            for r in prompts), "Enterprise source identity is required")
    by_id, prompt_by_id = {r["question_id"]: r for r in records}, {r["question_id"]: r for r in prompts}
    groups = select_questions(records) if selection is None else selection
    require(isinstance(groups, dict) and bool(groups), "Pilot selection must have groups")
    jobs = {}
    for group, selected in groups.items():
        require(isinstance(group, str) and group and selected, "Invalid pilot group")
        for row in selected:
            qid = row["question_id"]
            require(qid in by_id and row == by_id[qid] and qid not in jobs, "Selected source identity mismatch")
            job = protocol.prepare_job(row, prompt_by_id[qid])
            require(job["packet_diagnostics"].get("candidate_visible") is True,
                    "Conservative Reader packet visibility mismatch")
            require(not is_web_prompt(prompt_by_id[qid], job["catalog"]), "Enterprise pilot excludes Web")
            require(re.search(r"service[-\s]*now", job["question"], re.I) or any(
                re.search(r"^https?://[^/]*\.service-now\.com(?:/|$)", s.get("url", ""), re.I)
                for s in job["catalog"]["sources"].values()), "Selected question lacks Enterprise identity")
            job.update(group=group, route_reasons=["frozen_development_pilot"])
            jobs[qid] = job
    args = reader_args(saved_args, concurrency=CONCURRENCY, max_completion_tokens=MAX_TOKENS)
    args.reader_enable_thinking = True
    args.timeout_seconds = REQUEST_TIMEOUT_SECONDS
    # The same deployment ceiling applies if the configured Judge is self hosted.
    args.evaluator_timeout_seconds = min(args.evaluator_timeout_seconds, REQUEST_TIMEOUT_SECONDS)
    if any(prompt_by_id[qid]["eval_name"] in LLM_EVAL_FUNCTIONS for qid in jobs):
        require(args.evaluator_model and args.evaluator_base_url, "Saved Judge configuration is required")
    settings = vars(args).copy()
    for name in ("base_url", "evaluator_base_url"):
        settings[name + "_sha256"] = payload_sha256(settings.pop(name))
    settings["thinking_request_policy"] = "explicit_chat_template_kwargs_enable_thinking_true"
    policy = {"scope": READER_SCOPE, "candidate_answer_visible": True,
        "concurrency": CONCURRENCY, "max_completion_tokens": MAX_TOKENS,
        "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS, "stream": True, "sdk_retries": 0,
        "transport_attempts_per_invocation": 1, "response_body_limit_bytes": MAX_RESPONSE_BYTES,
        "requires_stop_and_done": True, "automatic_retrieval": False, "automatic_repair_rounds": 0}
    judge_policy = {"unchanged_original_evaluator": True, "sdk_max_retries": OPENAI_MAX_RETRIES,
        "per_request_timeout_seconds": args.evaluator_timeout_seconds,
        "absolute_wall_clock_deadline": False,
        "note": "Reader one-attempt policy does not change the existing Judge SDK retry policy."}
    selection_metadata = ({"policy": SELECTION_POLICY, "provenance": SELECTION_PROVENANCE,
        "case_rationales": {qid: CASE_RATIONALES[qid] for qid in jobs}} if selection is None else
        {"policy": "Explicit development selection; no benchmark generalization claim."})
    identity = {"method": METHOD, "scope": READER_SCOPE,
        "source_files": source_hashes, "settings": settings, "runtime_policy": policy,
        "groups": {name: [r["question_id"] for r in selected] for name, selected in groups.items()},
        "selection_policy": "frozen_dev24" if selection is None else "explicit_development_selection",
        "selection_metadata": selection_metadata, "judge_policy": judge_policy,
        "selected_inputs": {qid: j["input_sha256"] for qid, j in jobs.items()},
        "method_sha256": {name: file_sha256(ROOT / name) for name in METHOD_FILES},
        "launcher_sha256": file_sha256(Path(__file__).resolve()), "candidate_application": "disabled",
        "candidate_answer_visible": True,
        "provenance_policy": "program_owned_packet_provenance",
        "citation_policy": "no_model_citation_claim"}
    fingerprint = payload_sha256(identity)
    plan = {"method": METHOD, "scope": READER_SCOPE,
        "source_run_dir": str(source), "output_dir": str(destination),
        "source_questions": len(records), "source_correct": sum(correct(r) for r in records),
        "selected_questions": len(jobs), "groups": {name: len(rows) for name, rows in groups.items()},
        "reader_model": args.model, "reader_enable_thinking": True,
        "source_reader_enable_thinking": saved_args.get("reader_enable_thinking"),
        "thinking_request_policy": settings["thinking_request_policy"], "runtime_policy": policy,
        "judge_policy": judge_policy,
        "preflight_skips": dict(Counter(j["skip_status"] for j in jobs.values() if j["skip_status"])),
        "candidate_answer_visible": True, "retrieval_analysis_visible": False, "gold_visible": False,
        "provenance_policy": "program_owned_packet_provenance", "citation_policy": "no_model_citation_claim",
        "candidate_application": "disabled", "web_included": False,
        "selection_note": "Development diagnostics with historically audited cases and controls; not an unbiased benchmark."}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    manifest_path = destination / "pilot_manifest.json"
    if manifest_path.is_file():
        saved_manifest = json.loads(manifest_path.read_text())
        require(saved_manifest.get("fingerprint") == fingerprint
                and payload_sha256(saved_manifest["identity"]) == fingerprint,
                "Pilot resume identity changed; use a new output directory")
    else:
        require(not destination.exists() or not any(destination.iterdir()), "New pilot output must be empty")
    require(all(file_sha256(path) == source_hashes[name] for name, path in paths.items()),
            "Source files changed during preparation")
    if dry_run:
        return plan
    # Prevent simultaneous processes from sharing checkpoints, including scoring.
    destination.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock_path = destination.parent / (destination.name + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this pilot output") from exc
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            require(manifest.get("fingerprint") == fingerprint and payload_sha256(manifest["identity"]) == fingerprint,
                    "Pilot resume identity changed; use a new output directory")
            resume = True
        else:
            require(not destination.exists() or not any(destination.iterdir()), "New pilot output must be empty")
            destination.mkdir(parents=True, exist_ok=True)
            manifest = {"fingerprint": fingerprint, "identity": identity, "source_run_dir": str(source),
                        "created_at_utc": utc_now_iso(), "invocations": []}
            resume = False
        invocation = {"timestamp": utc_now_iso(), "resume": resume, "runtime_policy": policy}
        manifest["invocations"].append(invocation)
        atomic_write_json(manifest_path, manifest)
        store = ReviewStore(destination / "review_checkpoints", fingerprint)
        old_counts = {qid: len(store.attempts(job)) for qid, job in jobs.items()}
        started = time.monotonic()
        try:
            outputs = asyncio.run(generate_reviews(args, jobs, store))
            review_seconds = time.monotonic() - started
            atomic_write_jsonl(destination / "review_outputs.jsonl", [
                {"question_id": qid, "review": outputs[qid], "attempts": store.attempts(job)} for qid, job in jobs.items()])
            backlog = [entry for qid, job in jobs.items() if (entry := backlog_entry(job, outputs[qid])) is not None]
            atomic_write_jsonl(destination / "retrieval_backlog.jsonl", backlog)
            atomic_write_jsonl(destination / "validation_backlog.jsonl", [
                {"question_id": qid, "errors": result["validation"]["errors"]}
                for qid, result in outputs.items() if result["status"] == "invalid_review"])
            scoring_started = time.monotonic()
            candidates, scores_new, scores_reused = score_candidates(jobs, outputs, by_id, prompt_by_id,
                args, destination, fingerprint)
            scoring_seconds = time.monotonic() - scoring_started
            atomic_write_jsonl(destination / "candidate_results.jsonl", candidates)
            attempts = [a for job in jobs.values() for a in store.attempts(job)]
            latest = [a for a in attempts if a["attempt"] > old_counts[a["question_id"]]]
            metrics = {"method": METHOD, "scope": READER_SCOPE, "candidate_answer_visible": True,
                "run_fingerprint": fingerprint, "plan": plan,
                "source_baseline": {"count": len(records), "correct": sum(correct(r) for r in records),
                    "accuracy": sum(correct(r) for r in records) / len(records)},
                "pilot": {**summarize_rows(candidates), "groups": {
                    name: summarize_rows([r for r in candidates if r["group"] == name]) for name in groups},
                    "retrieval_backlog_questions": len(backlog), "scores_new": scores_new, "scores_reused": scores_reused},
                "transport": {"requests_started": len(attempts), "requests_started_this_invocation": len(latest),
                    "attempt_statuses": dict(Counter(a["status"] for a in attempts)),
                    "attempt_statuses_this_invocation": dict(Counter(a["status"] for a in latest)),
                    "request_seconds_by_status": {status: sum(a["duration_seconds"] for a in attempts if a["status"] == status)
                                                  for status in sorted({a["status"] for a in attempts})},
                    "attempts_without_usage": sum(a["usage"] is None for a in attempts),
                    "review_wall_seconds_this_invocation": review_seconds,
                    "scoring_wall_seconds_this_invocation": scoring_seconds},
                "notes": ["Conservative boxed revision on a frozen development cohort; the old answer is visible, so these are paired revision metrics, not independent answering accuracy.",
                    "The old answer is supplied to Reader as data. The program compares outputs; retaining it does not certify evidential support, and no gold or score gates a proposed revision.",
                    "Program-owned packet provenance identifies supplied sources; the model generates no citation claim, and semantic entailment is not verified.",
                    "Missing-evidence diagnoses, when present, are unverified retrieval tasks, not automatic retrieval or premise denial.",
                    "Candidate grades use the existing evaluator on the complete boxed answer; no old answer or review metadata.",
                    "Counterfactual metrics retain baseline for non-proposals; no candidate was applied to original results."]}
            require(all(file_sha256(path) == source_hashes[name] for name, path in paths.items()),
                    "Source files changed during pilot")
            atomic_write_json(destination / "aggregated_metrics.json", metrics)
            invocation.update(completed_at_utc=utc_now_iso(), outcome="complete", requests_started=len(latest))
            atomic_write_json(manifest_path, manifest)
            print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
            return metrics
        except BaseException as exc:
            invocation.update(interrupted_at_utc=utc_now_iso(), outcome=type(exc).__name__)
            atomic_write_json(manifest_path, manifest)
            raise


if __name__ == "__main__":
    if DRY_RUN:
        run_pilot(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_pilot()
    else:
        require(len(sys.argv) == 1, "Run this launcher without arguments; edit the constants if needed")
        bootstrap()
