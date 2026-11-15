#!/usr/bin/env python3
"""Select original or frozen v6 candidate; run without arguments as test.py.

Only changed v6 candidates receive a gate request. No third answer is generated.
Generation and gate costs are reported separately. Original results stay intact.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import hashlib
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
OUTPUT_NAME = SOURCE_NAME + "_candidate_gate_v8_dev24_20260918"
GENERATION_NAME = SOURCE_NAME + "_facts_reader_v6_dev24_20260918"
CONCURRENCY = 4
MAX_TOKENS = 8192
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
from memory_modules import enterprise_candidate_gate_v8 as protocol
from memory_modules import enterprise_facts_reader_v6 as generator_protocol
from run_enterprise_facts_reader import engine as frozen_generation_driver
from memory_modules.credential_pool import load_credentials
from memory_modules.web_review_packet import is_web_prompt
from evaluation.qa_eval_metrics import extract_boxed_answer, is_unknown, OPENAI_MAX_RETRIES

METHOD = protocol.METHOD
READER_SCOPE = "candidate_selection_gate"
METHOD_FILES = (
    "run_enterprise_evidence_pilot.py", "run_enterprise_candidate_gate.py",
    "memory_modules/enterprise_candidate_gate_v8.py",
    "run_enterprise_blind_reader.py", "run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py",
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


class GenerationSnapshot:
    """Bind completed v6 outputs and hold the generator's shared lock.

    Selection never reads candidate_results or generation grades. The metrics
    file is consumed only for its transport/cost report after identity checks.
    """
    def __init__(self, directory, source):
        self.directory, self.source = Path(directory).resolve(), Path(source).resolve()
        self.file_hashes, self.reviews, self.attempts = {}, {}, {}
        self.lock = None

    def __enter__(self):
        import fcntl
        require(self.directory.is_dir(), "Completed v6 generation directory is required")
        require(not self.directory.is_relative_to(self.source)
                and not self.source.is_relative_to(self.directory),
                "Generation and source directories must be separate")
        path = self.directory.parent / (self.directory.name + ".lock")
        self.lock = path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            self._load()
        except BaseException:
            self.lock.close()
            self.lock = None
            raise
        return self

    def __exit__(self, *_):
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def _bytes(self, relative):
        path = self.directory / relative
        require(path.is_file() and not path.is_symlink(), "Generation input file is missing or symlinked")
        raw = path.read_bytes()
        self.file_hashes[relative] = hashlib.sha256(raw).hexdigest()
        return raw

    def _load(self):
        manifest = json.loads(self._bytes("pilot_manifest.json"))
        identity, fingerprint = manifest.get("identity"), manifest.get("fingerprint")
        require(isinstance(identity, dict) and payload_sha256(identity) == fingerprint,
                "Generation manifest identity mismatch")
        require(identity.get("method") == generator_protocol.METHOD,
                "Only the frozen v6 generator is accepted")
        invocations = manifest.get("invocations")
        require(isinstance(invocations, list) and bool(invocations), "Generation has no completed invocation")
        latest = invocations[-1]
        require(isinstance(latest, dict) and latest.get("outcome") == "complete"
                and isinstance(latest.get("completed_at_utc"), str) and latest["completed_at_utc"]
                and not latest.get("interrupted_at_utc"), "Latest generation invocation is incomplete")
        from datetime import datetime
        try:
            ended = datetime.fromisoformat(latest["completed_at_utc"])
            started = datetime.fromisoformat(latest["timestamp"])
            require(ended >= started, "Generation completion precedes start")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid generation completion timestamps") from exc
        self.fingerprint, self.identity = fingerprint, identity
        self.source_hashes = identity.get("source_files", {})
        require(set(self.source_hashes) == {"per_question.jsonl", "prompt_rows.jsonl", "run_args.json"},
                "Generation must bind all three original source files")
        self.method_hashes = identity.get("method_sha256", {})
        require(isinstance(self.method_hashes, dict)
                and set(frozen_generation_driver.METHOD_FILES).issubset(self.method_hashes),
                "Generation method dependency list is incomplete")
        require(all(isinstance(name, str) and not Path(name).is_absolute()
                    and ".." not in Path(name).parts for name in self.method_hashes),
                "Invalid generation method path")
        launchers = {self.method_hashes[name] for name in
                     ("run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py")
                     if name in self.method_hashes}
        require(identity.get("launcher_sha256") in launchers, "Generation launcher identity mismatch")
        self.selected_inputs = identity.get("selected_inputs", {})
        require(isinstance(self.selected_inputs, dict) and bool(self.selected_inputs)
                and all(isinstance(qid, str) and re.fullmatch(r"[A-Za-z0-9_-]+", qid)
                        and isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                        for qid, value in self.selected_inputs.items()), "Invalid generation input inventory")
        groups = identity.get("groups")
        require(isinstance(groups, dict) and all(isinstance(ids, list) for ids in groups.values()),
                "Invalid generation group inventory")
        group_ids = [qid for ids in groups.values() for qid in ids]
        require(len(group_ids) == len(set(group_ids)) and set(group_ids) == set(self.selected_inputs),
                "Generation groups and input inventory differ")
        rows = [json.loads(line) for line in self._bytes("review_outputs.jsonl").splitlines() if line.strip()]
        identity_keys = {"run_fingerprint", "question_id", "input_sha256"}
        for row in rows:
            require(isinstance(row, dict), "Invalid generation review row")
            qid, review, attempts = row.get("question_id"), row.get("review"), row.get("attempts")
            require(isinstance(qid, str) and qid in self.selected_inputs and qid not in self.reviews
                    and isinstance(review, dict) and isinstance(attempts, list),
                    "Generation review inventory mismatch")
            expected = {"run_fingerprint": fingerprint, "question_id": qid,
                        "input_sha256": self.selected_inputs[qid]}
            checkpoint = json.loads(self._bytes(f"review_checkpoints/{qid}/result.json"))
            require(isinstance(checkpoint, dict) and all(checkpoint.get(k) == v for k, v in expected.items()),
                    "Generation result checkpoint identity mismatch")
            require(all(k not in review or review[k] == v for k, v in expected.items())
                    and {k: v for k, v in checkpoint.items() if k not in identity_keys}
                    == {k: v for k, v in review.items() if k not in identity_keys},
                    "Generation checkpoint and review output differ")
            require(type(checkpoint.get("terminal")) is bool and isinstance(checkpoint.get("status"), str),
                    "Invalid generation result status")
            for event in attempts:
                require(isinstance(event, dict) and all(event.get(k) == v for k, v in expected.items()),
                        "Generation attempt identity mismatch")
            self.reviews[qid], self.attempts[qid] = checkpoint, attempts
        require(set(self.reviews) == set(self.selected_inputs), "Generation reviews do not cover every input")
        metrics = json.loads(self._bytes("aggregated_metrics.json"))
        require(metrics.get("method") == generator_protocol.METHOD
                and metrics.get("run_fingerprint") == fingerprint and isinstance(metrics.get("transport"), dict),
                "Generation cost report identity mismatch")
        self.transport_cost = metrics["transport"]
        self.report = {"stage": "generation", "method": generator_protocol.METHOD,
            "run_dir": str(self.directory), "run_fingerprint": fingerprint,
            "files_sha256": dict(self.file_hashes), "reused_completed_run": True,
            "generation_selected_questions": len(self.reviews),
            "generation_statuses": dict(Counter(r["status"] for r in self.reviews.values())),
            "transport": self.transport_cost,
            "cost_scope": "Entire completed generation run; latest-invocation wall times are not total pipeline elapsed time.",
            "selection_uses_generation_grades": False}
        self.assert_unchanged()

    def assert_unchanged(self):
        require(all((self.directory / name).is_file() and not (self.directory / name).is_symlink()
                    and file_sha256(self.directory / name) == digest
                    for name, digest in self.file_hashes.items()), "Generation inputs changed")
        require(all((self.source / name).is_file() and file_sha256(self.source / name) == digest
                    for name, digest in self.source_hashes.items()), "Original generation source files changed")
        require(all((ROOT / name).is_file() and file_sha256(ROOT / name) == digest
                    for name, digest in self.method_hashes.items()), "Frozen generation method files changed")

    def validate_inputs(self, records, prompts, question_ids):
        require(set(question_ids) == set(self.reviews), "Gate cohort must match the full generation cohort")
        for qid in question_ids:
            job = generator_protocol.prepare_job(records[qid], prompts[qid])
            require(job["input_sha256"] == self.selected_inputs[qid], "Generation input reconstruction mismatch")
            expected_messages = payload_sha256(job["messages"])
            attempts = self.attempts[qid]
            require(all(e.get("messages_sha256") == expected_messages for e in attempts),
                    "Generation request messages mismatch")
            review = self.reviews[qid]
            if isinstance(review.get("validation"), dict) and "input_sha256" in review["validation"]:
                require(review["validation"].get("input_sha256") == job["input_sha256"],
                        "Generation assessment input mismatch")
            if review["status"] != "correction_proposed":
                continue
            validation = review.get("validation", {})
            candidate = review.get("candidate_answer")
            require(review["terminal"] is True and review.get("decision") == "CORRECT"
                    and validation.get("valid") is True and validation.get("candidate_answer") == candidate
                    and validation.get("input_sha256") == job["input_sha256"]
                    and isinstance(candidate, str) and candidate.strip() and candidate != job["candidate_final"],
                    "Invalid fixed generation candidate")
            matched = False
            for event in attempts:
                transport_stats = event.get("transport", {})
                if (event.get("status") != "ok" or event.get("finish_reason") != "stop"
                        or transport_stats.get("complete") is not True
                        or transport_stats.get("done_marker") is not True
                        or transport_stats.get("finish_reason") != "stop"):
                    continue
                try:
                    parsed = generator_protocol.parse_assessment(event.get("response_raw"))
                    checked = generator_protocol.validate_assessment(parsed, job)
                except (ValueError, TypeError, RecursionError):
                    continue
                matched |= checked.get("valid") is True and checked.get("candidate_answer") == candidate
            require(matched, "Generation candidate has no matching complete final response")
        self.assert_unchanged()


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
            "generation_status": job["generation_status"],
            "generation_input_sha256": job["generation_input_sha256"],
            "gate_can_author_answer": False,
            "provenance_policy": "program_owned_packet_provenance",
            "citation_policy": "no_model_citation_claim",
            "packet_diagnostics": job["packet_diagnostics"]}
    if job["skip_status"]:
        return {**base, "status": job["skip_status"], "skip_detail": job.get("skip_detail")}
    event = await request_once(job, client=client, args=args, store=store)
    if event["status"] != "ok":
        print("[enterprise-candidate-gate] " + json.dumps({"question_id": job["question_id"],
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
    if decision == "CORRECT":
        require(answer == job["gate_candidate_answer"], "Gate attempted to author a third answer")
    status = {"KEEP": "kept", "CORRECT": "correction_proposed", "NEED_EVIDENCE": "needs_evidence"}[decision]
    if decision == "CORRECT" and answer == job["candidate_final"]:
        status = "unchanged_proposal"
    return {**base, "status": status, "decision": decision, "candidate_answer": answer,
            "assessment": validation.get("normalized_proposal", proposal)}


async def generate_reviews(args, jobs, store, *, verify_inputs=None):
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
    print(f"[enterprise-candidate-gate] retained={len(outputs)} pending={len(pending)}; one request per pending question", flush=True)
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
            if verify_inputs is not None:
                verify_inputs()
            result = await diagnose_one(job, client=client, args=args, store=store)
            return job["question_id"], store.finish(job, result)

    try:
        tasks = [asyncio.create_task(run(job)) for job in pending]
        with tqdm(total=len(tasks), desc="Enterprise candidate gate", unit="q") as progress:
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
    if status == "no_changed_candidate":
        return None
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


def score_candidates(jobs, outputs, records, prompts, args, destination, fingerprint, *, verify_inputs=None):
    config, rows, new, reused = make_eval_config(args), [], 0, 0
    for qid, job in jobs.items():
        source, result = records[qid], outputs[qid]
        row = {"question_id": qid, "group": job["group"], "status": result["status"],
            "scope": READER_SCOPE, "candidate_answer_visible": True,
            "generation_status": job["generation_status"],
            "baseline_answer": job["candidate_final"], "baseline_score": correct(source),
            "candidate_answer": result.get("candidate_answer"), "candidate_score": None,
            "candidate_applied": False, "outcome": "not_proposed"}
        if result["status"] == "unchanged_proposal":
            row["outcome"] = "unchanged_proposal"
        if result["status"] == "correction_proposed":
            answer = result["candidate_answer"]
            require(answer == job["gate_candidate_answer"], "Only the fixed selected candidate may be scored")
            if verify_inputs is not None:
                verify_inputs()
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
        "generated_changed_candidates": sum(r["generation_status"] == "correction_proposed" for r in rows),
        "no_changed_candidate_questions": sum(r["status"] == "no_changed_candidate" for r in rows),
        "kept_answers": sum(r["status"] in {"kept", "unchanged_proposal"} for r in rows),
        "proposed_corrections": sum(r["status"] == "correction_proposed" for r in rows),
        "scored_candidates": len(candidates), "baseline_correct": before,
        "baseline_accuracy": before / n if n else None, "improved": len(improved), "regressed": len(regressed),
        "improved_ids": improved, "regressed_ids": regressed, "net_correct_change": len(improved) - len(regressed),
        "if_proposals_applied_correct": after, "if_proposals_applied_accuracy": after / n if n else None,
        "candidate_correct": sum(r["candidate_score"] for r in candidates),
        "applied_revisions": 0, "counterfactual_only": True}


def run_pilot(*, run_dir=None, generation_dir=None, output_dir=None, dry_run=False, selection=None):
    source = Path(run_dir or ROOT / "runs" / SOURCE_NAME).expanduser().resolve()
    generation_path = Path(generation_dir or ROOT / "runs" / GENERATION_NAME).expanduser().resolve()
    destination = Path(output_dir or ROOT / "runs" / OUTPUT_NAME).expanduser().resolve()
    require(not destination.is_relative_to(generation_path) and not generation_path.is_relative_to(destination),
            "Gate output and generation input must be separate directories")
    with GenerationSnapshot(generation_path, source) as generation:
        return _run_pilot(run_dir=source, output_dir=destination, dry_run=dry_run,
                          selection=selection, generation=generation)


def _run_pilot(*, run_dir, output_dir, dry_run, selection, generation):
    source = Path(run_dir or ROOT / "runs" / SOURCE_NAME).expanduser().resolve()
    destination = Path(output_dir or ROOT / "runs" / OUTPUT_NAME).expanduser().resolve()
    require(not destination.is_relative_to(source) and not source.is_relative_to(destination),
            "Pilot output must be a separate directory outside the source")
    require(type(CONCURRENCY) is int and CONCURRENCY > 0, "Invalid concurrency")
    require(type(MAX_TOKENS) is int and MAX_TOKENS > 0, "Invalid token budget")
    require(protocol.CANDIDATE_ANSWER_VISIBLE is True, "Candidate gate must expose the old answer")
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
    selected_ids = [row["question_id"] for selected in groups.values() for row in selected]
    require(len(selected_ids) == len(set(selected_ids)), "Gate selection contains duplicate questions")
    generation.validate_inputs(by_id, prompt_by_id, selected_ids)
    jobs = {}
    for group, selected in groups.items():
        require(isinstance(group, str) and group and selected, "Invalid pilot group")
        for row in selected:
            qid = row["question_id"]
            require(qid in by_id and row == by_id[qid] and qid not in jobs, "Selected source identity mismatch")
            bound_record = {**row, "_generation_review": generation.reviews[qid]}
            job = protocol.prepare_job(bound_record, prompt_by_id[qid])
            require(job["packet_diagnostics"].get("candidate_visible") is True,
                    "Candidate gate packet visibility mismatch")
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
        "generation_inputs": {"run_dir": str(generation.directory),
            "run_fingerprint": generation.fingerprint, "files_sha256": dict(generation.file_hashes)},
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
        "generation_stage": generation.report,
        "gate_eligible_questions": sum(j["generation_status"] == "correction_proposed" for j in jobs.values()),
        "gate_can_author_answer": False,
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
    generation.assert_unchanged()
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
            outputs = asyncio.run(generate_reviews(args, jobs, store, verify_inputs=generation.assert_unchanged))
            review_seconds = time.monotonic() - started
            generation.assert_unchanged()
            atomic_write_jsonl(destination / "review_outputs.jsonl", [
                {"question_id": qid, "review": outputs[qid], "attempts": store.attempts(job)} for qid, job in jobs.items()])
            backlog = [entry for qid, job in jobs.items() if (entry := backlog_entry(job, outputs[qid])) is not None]
            atomic_write_jsonl(destination / "retrieval_backlog.jsonl", backlog)
            atomic_write_jsonl(destination / "validation_backlog.jsonl", [
                {"question_id": qid, "errors": result["validation"]["errors"]}
                for qid, result in outputs.items() if result["status"] == "invalid_review"])
            scoring_started = time.monotonic()
            candidates, scores_new, scores_reused = score_candidates(jobs, outputs, by_id, prompt_by_id,
                args, destination, fingerprint, verify_inputs=generation.assert_unchanged)
            scoring_seconds = time.monotonic() - scoring_started
            atomic_write_jsonl(destination / "candidate_results.jsonl", candidates)
            attempts = [a for job in jobs.values() for a in store.attempts(job)]
            latest = [a for a in attempts if a["attempt"] > old_counts[a["question_id"]]]
            metrics = {"method": METHOD, "scope": READER_SCOPE, "candidate_answer_visible": True,
                "run_fingerprint": fingerprint, "plan": plan,
                "generation_stage": generation.report,
                "source_baseline": {"count": len(records), "correct": sum(correct(r) for r in records),
                    "accuracy": sum(correct(r) for r in records) / len(records)},
                "pilot": {**summarize_rows(candidates), "groups": {
                    name: summarize_rows([r for r in candidates if r["group"] == name]) for name in groups},
                    "retrieval_backlog_questions": len(backlog), "scores_new": scores_new, "scores_reused": scores_reused},
                "transport": {"stage": "gate", "requests_started": len(attempts), "requests_started_this_invocation": len(latest),
                    "attempt_statuses": dict(Counter(a["status"] for a in attempts)),
                    "attempt_statuses_this_invocation": dict(Counter(a["status"] for a in latest)),
                    "request_seconds_by_status": {status: sum(a["duration_seconds"] for a in attempts if a["status"] == status)
                                                  for status in sorted({a["status"] for a in attempts})},
                    "attempts_without_usage": sum(a["usage"] is None for a in attempts),
                    "review_wall_seconds_this_invocation": review_seconds,
                    "scoring_wall_seconds_this_invocation": scoring_seconds},
                "notes": ["Two-stage selection between the original and a frozen v6 candidate; the gate cannot author or rewrite an answer. These are paired revision metrics, not independent answering accuracy.",
                    "Every generation question is verified; only correction_proposed receives a gate request. No generation grade or candidate_results file selects questions or candidates.",
                    "Generation costs report the entire completed generator run separately from gate request and scoring costs. Reusing generation does not make its cost disappear.",
                    "The original answer and fixed candidate are supplied as data. Retaining the original does not certify evidential support.",
                    "Program-owned packet provenance identifies supplied sources; the model generates no citation claim, and semantic entailment is not verified.",
                    "Missing-evidence diagnoses, when present, are unverified retrieval tasks, not automatic retrieval or premise denial.",
                    "Candidate grades use the existing evaluator on the complete boxed answer; no old answer or review metadata.",
                    "Counterfactual metrics retain baseline for non-proposals; no candidate was applied to original results."]}
            metrics["stage_costs"] = {"generation": generation.transport_cost, "gate": metrics["transport"]}
            require(all(file_sha256(path) == source_hashes[name] for name, path in paths.items()),
                    "Source files changed during pilot")
            generation.assert_unchanged()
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
