#!/usr/bin/env python3
"""One evidence re-answer and one independent selection over frozen v11 results."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.enterprise_generation_snapshot import GenerationSnapshot
from evaluation.harness import (build_reader_request, create_async_client, make_eval_config,
                                score_prediction, utc_now_iso)
from evaluation.prompt_checkpoints import atomic_write_json, atomic_write_jsonl, file_sha256, payload_sha256, require
from evaluation.qa_eval_metrics import extract_boxed_answer, is_unknown
from evaluation.replay_reader import _check_saved_run, load_rows, reader_args
from memory_modules.credential_pool import load_credentials
from memory_modules import abstention_evidence_v12 as protocol

METHOD = protocol.METHOD
LAUNCHER = Path(__file__).name
CONCURRENCY = 8
MAX_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 450
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
CONTROL_SEED = "abstention_v12_controls_20260921"
EXPECTED_COUNTS = {"enterprise": {"total": 211, "abstention": 56}, "web": {"total": 240, "abstention": 72}}
DEFAULT_SOURCES = {
    "enterprise": ROOT / "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050",
    "web": ROOT / "analysis/imported_web_full_v11_128k_c8_20260921/runs/upstream_gateway_web_prefilter_top10_20260901_130444",
}
DEFAULT_BASELINES = {
    "enterprise": ROOT / "analysis/imported_enterprise_full_v11_128k_c8_20260921/enterprise_full_v11_v5_128k_c8_20260920",
    "web": ROOT / "analysis/imported_web_full_v11_128k_c8_20260921/runs/web_full_v11_v5_128k_c8_20260921",
}


def private_module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    require(spec is not None and spec.loader is not None, "Missing dependency: " + path)
    module = importlib.util.module_from_spec(spec)
    # Some entrypoints deliberately expose their module as engine.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


transport = private_module("evaluation/probe_review_http.py", "_abstention_v12_sse")


def explicit_request(args, messages):
    request = build_reader_request(args, messages)
    extra = dict(request.get("extra_body") or {})
    extra["chat_template_kwargs"] = {**extra.get("chat_template_kwargs", {}), "enable_thinking": True}
    request["extra_body"] = extra
    return request


transport.build_reader_request = explicit_request
transport.MAX_BODY_BYTES = MAX_RESPONSE_BYTES


def indexed(path):
    values = load_rows(path)
    require(all(isinstance(row.get("question_id"), str) and re.fullmatch(r"[A-Za-z0-9_-]+", row["question_id"])
                for row in values), "Invalid question identifier")
    rows = {row["question_id"]: row for row in values}
    require(len(rows) == len(values), "Duplicate question IDs: " + str(path))
    return rows


def read_json(path):
    return json.loads(path.read_text())


def tree_hashes(directory):
    require(directory.is_dir() and not directory.is_symlink(), "Missing or linked frozen directory")
    result = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink(), "Linked frozen input is not supported")
        if path.is_file():
            result[str(path.relative_to(directory))] = file_sha256(path)
    return result


def original_answer(record):
    from memory_modules.enterprise_evidence_pilot import _candidate
    return _candidate(record)


def correct_source(record):
    return bool(record["score_bool"] and not record["is_unknown"])


def judge_signature(args):
    config = make_eval_config(args)
    # Environment-variable names identify credentials, not evaluator semantics.
    return {key: value for key, value in config.items() if key not in {
        "evaluator_api_keys_env", "evaluator_api_key_env"}}


def saved_judge_signature(settings):
    return {key: settings.get(key) for key in (
        "evaluator_model", "evaluator_reasoning_effort", "evaluator_max_completion_tokens", "evaluator_timeout_seconds")}


class FrozenInput:
    def __init__(self, domain, source, baseline, stack, counts, controls):
        self.domain, self.source, self.baseline = domain, Path(source).resolve(), Path(baseline).resolve()
        print(json.dumps({"phase": "verify_frozen_inputs", "domain": domain, "timestamp": utc_now_iso()}), flush=True)
        self.source_files = {name: file_sha256(self.source / name) for name in
                             ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}
        self.records, self.prompts = indexed(self.source / "per_question.jsonl"), indexed(self.source / "prompt_rows.jsonl")
        _check_saved_run(list(self.records.values()), list(self.prompts.values()))
        self.saved_args = read_json(self.source / "run_args.json")
        require(self.saved_args.get("domain") == domain, "Saved source domain mismatch")
        require(all(type(row.get("score_bool")) is bool and type(row.get("is_unknown")) is bool
                    for row in self.records.values()), "Source scores must be complete")
        absolute = [qid for qid, prompt in self.prompts.items() if prompt.get("is_abstention_problem") is True]
        require(len(self.records) == counts["total"] and len(absolute) == counts["abstention"],
                "Source total/abstention count differs from the declared complete cohort: " + domain)
        normal = [qid for qid in self.records if qid not in set(absolute)]
        require(controls <= len(normal), "Not enough normal control questions")
        chosen = sorted(normal, key=lambda qid: payload_sha256([CONTROL_SEED, domain, qid]))[:controls]
        self.groups = {qid: "abstention" for qid in absolute}
        self.groups.update({qid: "normal_control" for qid in chosen})
        self.selected = [qid for qid in self.records if qid in self.groups]
        full_path = self.baseline / "full_manifest.json"
        self.full = read_json(full_path)
        identity = self.full["identity"]
        expected_method = ("enterprise" if domain == "enterprise" else "web") + "_full_saved_evidence_v11_v5_128k_c8"
        require(identity.get("method") == expected_method and self.full.get("outcome") == "complete"
                and payload_sha256(identity) == self.full["fingerprint"], "Invalid completed v11 identity")
        require(identity["source_files"] == self.source_files and set(identity["selected_ids"]) == set(self.records),
                "Frozen v11 does not match the complete source")
        self.bound = {full_path: file_sha256(full_path)}
        for name, digest in self.full["final_files"].items():
            require(name in {"candidate_results.jsonl", "predictions.jsonl", "aggregated_metrics.json"}, "Unexpected final input")
            path = self.baseline / name
            require(not path.is_symlink() and file_sha256(path) == digest, "Frozen v11 final output changed")
            self.bound[path] = digest
        require(set(self.full["final_files"]) == {"candidate_results.jsonl", "predictions.jsonl", "aggregated_metrics.json"},
                "Incomplete v11 final file inventory")
        module = private_module("run_" + domain + "_full_v11_128k_c8.py", "_v12_frozen_" + domain)
        self.stages = module.make_stages()
        require({"v5", "v6", "v9", "v10"}.issubset(self.full["stages"]), "Missing frozen v11 stages")
        for name, receipt in self.full["stages"].items():
            require(name in module.STAGE_DIRS, "Unknown frozen stage")
            directory = self.baseline / module.STAGE_DIRS[name]
            require(tree_hashes(directory) == receipt["files_sha256"], "Frozen stage receipt differs")
            self.bound.update({directory / relative: digest for relative, digest in receipt["files_sha256"].items()})
            manifest = read_json(directory / "pilot_manifest.json")
            require(manifest["fingerprint"] == receipt["run_fingerprint"]
                    and payload_sha256(manifest["identity"]) == manifest["fingerprint"]
                    and manifest["identity"]["source_files"] == self.source_files
                    and manifest["invocations"][-1].get("outcome") == "complete", "Invalid frozen stage identity")
        self.method_hashes = dict(identity["method_sha256"])
        require(all(not Path(name).is_absolute() and ".." not in Path(name).parts
                    and file_sha256(ROOT / name) == digest for name, digest in self.method_hashes.items()),
                "Frozen v11 implementation differs")
        self.predictions = indexed(self.baseline / "predictions.jsonl")
        require(set(self.predictions) == set(self.records), "Incomplete v11 prediction inventory")
        combined = indexed(self.baseline / "candidate_results.jsonl")
        for qid, prediction in self.predictions.items():
            row = combined[qid]
            answer = row["candidate_answer"] if row.get("candidate_score") is not None else row["baseline_answer"]
            score = row["candidate_score"] if row.get("candidate_score") is not None else row["baseline_score"]
            require(isinstance(prediction.get("answer"), str) and type(prediction.get("score_bool")) is bool
                    and prediction["answer"] == answer and prediction["score_bool"] is score,
                    "Effective v11 answer/score differs from the frozen merged result")
        self.args = reader_args(self.saved_args, concurrency=CONCURRENCY, max_completion_tokens=MAX_TOKENS)
        self.args.reader_enable_thinking = True
        self.args.timeout_seconds = REQUEST_TIMEOUT_SECONDS
        self.args.evaluator_timeout_seconds = min(self.args.evaluator_timeout_seconds, REQUEST_TIMEOUT_SECONDS)
        self.frozen_answers, self.snapshots = {}, {}
        for name in ("v5", "v6"):
            wrapper = self.stages[name]
            snapshot = stack.enter_context(GenerationSnapshot(self.baseline / module.STAGE_DIRS[name], self.source,
                protocol=wrapper.engine.protocol, required_method_files=wrapper.engine.METHOD_FILES,
                allowed_launchers=(module.LAUNCHER,)))
            snapshot.validate_inputs(self.records, self.prompts, list(self.records))
            for qid, attempts in snapshot.attempts.items():
                for event in attempts:
                    path = snapshot.directory / "review_checkpoints" / qid / ("round_" + str(event["round"])) / ("attempt_%06d.json" % event["attempt"])
                    require(read_json(path) == event, "Frozen attempt file differs from its published review")
            self.snapshots[name] = snapshot
            self.frozen_answers[name] = {qid: review.get("candidate_answer")
                for qid, review in snapshot.reviews.items()
                if review.get("status") in {"correction_proposed", "unchanged_proposal"}}
        self.jobs = {qid: protocol.build_generation_job(self.records[qid], self.prompts[qid],
            self.predictions[qid]["answer"], domain=domain) for qid in self.selected}
        self.identity = {"source_run": str(self.source), "source_files": self.source_files,
            "v11_run": str(self.baseline), "v11_fingerprint": self.full["fingerprint"],
            "v11_files_sha256": {str(path.relative_to(self.baseline)): digest for path, digest in self.bound.items()},
            "selected": self.groups, "generation_inputs": {qid: job["input_sha256"] for qid, job in self.jobs.items()},
            "reader_settings": {key: value for key, value in vars(self.args).items() if key not in {"base_url", "evaluator_base_url"}},
            "base_url_sha256": payload_sha256(self.args.base_url), "evaluator_base_url_sha256": payload_sha256(self.args.evaluator_base_url)}
        self.verify()

    def verify(self):
        require(all(file_sha256(self.source / name) == value for name, value in self.source_files.items()), "Source changed")
        require(all(path.is_file() and not path.is_symlink() and file_sha256(path) == value for path, value in self.bound.items()),
                "Frozen v11 input changed")
        require(all(file_sha256(ROOT / name) == value for name, value in self.method_hashes.items()), "Frozen method changed")

    def exact_score(self, qid, answer):
        signature = judge_signature(self.args)
        prior_settings = self.snapshots["v5"].identity["settings"]
        prior_matches = (saved_judge_signature(prior_settings) == {k: signature[k] for k in saved_judge_signature(prior_settings)}
                         and prior_settings["evaluator_base_url_sha256"] == payload_sha256(self.args.evaluator_base_url))
        current = self.predictions[qid]
        if answer == current["answer"] and prior_matches:
            path = self.baseline / "predictions.jsonl"
            return current["score_bool"], "v11", path, self.bound[path]
        if answer == original_answer(self.records[qid]) and judge_signature(reader_args(self.saved_args)) == signature:
            path = self.source / "per_question.jsonl"
            return correct_source(self.records[qid]), "source", path, self.source_files[path.name]
        for name in ("v6", "v5"):
            snapshot = self.snapshots[name]
            settings = snapshot.identity["settings"]
            if (saved_judge_signature(settings) != {k: signature[k] for k in saved_judge_signature(settings)}
                    or settings["evaluator_base_url_sha256"] != payload_sha256(self.args.evaluator_base_url)):
                continue
            review = snapshot.reviews[qid]
            if review.get("status") != "correction_proposed" or review.get("candidate_answer") != answer:
                continue
            path = snapshot.directory / "score_checkpoints" / (qid + ".json")
            require(path in self.bound, "Exact candidate score was not frozen")
            cached = read_json(path)
            require(cached.get("question_id") == qid and cached.get("run_fingerprint") == snapshot.fingerprint
                    and cached.get("output_sha256") == payload_sha256("\\boxed{" + answer + "}")
                    and type(cached.get("score_bool")) is bool, "Frozen exact score identity differs")
            return cached["score_bool"], name, path, self.bound[path]
        return None


def checkpoint_read(path, job, fingerprint):
    value = read_json(path)
    require(value.get("run_fingerprint") == fingerprint and value.get("input_sha256") == job["input_sha256"]
            and value.get("question_id") == job["question_id"], "v12 checkpoint identity differs")
    return value


async def request_job(phase, context, job, destination, fingerprint, clients):
    directory = destination / phase / context.domain / job["question_id"]
    result_path = directory / "result.json"
    if result_path.is_file():
        return checkpoint_read(result_path, job, fingerprint)
    base = {"run_fingerprint": fingerprint, "input_sha256": job["input_sha256"],
            "question_id": job["question_id"], "domain": context.domain, "phase": phase}
    if job.get("skip_status"):
        result = {**base, "status": "skipped", "answer": None, "skip_status": job["skip_status"],
                  "skip_detail": job.get("skip_detail"), "timestamp_utc": utc_now_iso()}
        atomic_write_json(result_path, result)
        return result
    attempts = [checkpoint_read(path, job, fingerprint) for path in sorted(directory.glob("attempt_*.json"))]
    message_hash = payload_sha256(job["messages"])
    require(all(event["messages_sha256"] == message_hash for event in attempts), "Checkpoint messages changed")
    event = next((item for item in reversed(attempts) if item["status"] != "interrupted"), None)
    if event is None:
        if context.domain not in clients:
            original = create_async_client(context.args.base_url, context.args.api_keys_env, context.args.api_key_env,
                                           context.args.api_key_file, REQUEST_TIMEOUT_SECONDS)
            clients[context.domain] = original, original.with_options(max_retries=0)
        started = time.monotonic()
        diagnostics, content = await transport.probe_one(clients[context.domain][1], context.args, job["messages"],
            streaming=True, timeout=REQUEST_TIMEOUT_SECONDS,
            secrets=tuple(load_credentials(keys_env=context.args.api_keys_env, single_env=context.args.api_key_env)))
        complete = diagnostics.get("complete") is True and bool(content.strip())
        body = explicit_request(context.args, job["messages"])
        body.pop("timeout", None)
        body.update(body.pop("extra_body", None) or {})
        body["stream"] = True
        event = {**base, "attempt": len(attempts) + 1, "messages_sha256": message_hash,
            "status": "ok" if complete else diagnostics["status"], "response_raw": content if complete else "",
            "usage": diagnostics.get("usage"), "finish_reason": diagnostics.get("finish_reason"),
            "duration_seconds": time.monotonic() - started, "timestamp_utc": utc_now_iso(),
            "error_type": diagnostics.get("error_type"), "wire_request_verified": False,
            "request_parameters": {k: v for k, v in body.items() if k != "messages"},
            "expected_request_json_sha256": payload_sha256(body),
            "transport": {k: diagnostics.get(k) for k in ("complete", "done_marker", "finish_reason", "http_status",
                "content_type", "body_bytes", "content_chars", "reasoning_chars", "first_body_byte_seconds",
                "first_content_seconds", "first_reasoning_seconds", "last_body_byte_seconds", "upstream_error")}}
        atomic_write_json(directory / ("attempt_%06d.json" % event["attempt"]), event)
        if event["status"] == "interrupted":
            raise asyncio.CancelledError
    if event["status"] != "ok":
        parsed = {"status": "failed", "answer": None, "transport_status": event["status"]}
    else:
        try:
            parsed = (protocol.parse_generation if phase == "generation" else protocol.parse_selection)(event["response_raw"], job)
        except (ValueError, TypeError, RecursionError) as exc:
            parsed = {"status": "invalid", "answer": None, "error_type": type(exc).__name__}
        require(isinstance(parsed, dict), "Protocol returned a non-object result")
        if phase == "selection" and parsed.get("status") == "selected":
            require(parsed.get("answer") in job["gate_answers"].values(), "Selector authored an answer outside the fixed pool")
    result = {**base, **parsed, "timestamp_utc": utc_now_iso()}
    atomic_write_json(result_path, result)
    return result


async def run_phase(phase, inputs, jobs, destination, fingerprint):
    clients, tasks, output = {}, [], {}
    semaphore = asyncio.Semaphore(CONCURRENCY)
    async def one(key, job):
        async with semaphore:
            result = await request_job(phase, inputs[key[0]], job, destination, fingerprint, clients)
            return key, result
    try:
        tasks = [asyncio.create_task(one(key, job)) for key, job in jobs.items()]
        for task in asyncio.as_completed(tasks):
            key, result = await task
            output[key] = result
            print(json.dumps({"phase": phase, "completed": len(output), "total": len(tasks),
                              "domain": key[0], "question_id": key[1], "status": result["status"]}), flush=True)
        return output
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for original, _ in clients.values():
            await original.close()


def score_answer(context, qid, answer, destination, fingerprint, counts):
    text = "\\boxed{" + answer + "}"
    output_hash = payload_sha256(text)
    path = destination / "score_checkpoints" / context.domain / qid / (output_hash + ".json")
    expected = {"run_fingerprint": fingerprint, "domain": context.domain, "question_id": qid,
                "output_sha256": output_hash, "judge_sha256": payload_sha256(judge_signature(context.args))}
    if path.is_file():
        cached = read_json(path)
        require(all(cached.get(k) == v for k, v in expected.items()) and type(cached.get("score_bool")) is bool,
                "Resumed score identity differs")
        counts["own_cache"] += 1
        return cached["score_bool"], cached.get("origin", "own_cache")
    cached = context.exact_score(qid, answer)
    if cached is not None:
        score, origin, previous, digest = cached
        value = {**expected, "score_bool": score, "origin": origin,
                 "reused_from": str(previous), "reused_from_sha256": digest}
        counts["reused_" + origin] += 1
    else:
        prompt = context.prompts[qid]
        judge = {key: prompt[key] for key in ("eval_name", "eval_function", "answer_gold", "question_item") if key in prompt}
        judge.update(response_raw=text, response_parsed_boxed=extract_boxed_answer(text), is_unknown=is_unknown(answer))
        score = bool(score_prediction(judge, make_eval_config(context.args))[0])
        value = {**expected, "score_bool": score, "origin": "new_judge"}
        counts["new"] += 1
    atomic_write_json(path, value)
    return value["score_bool"], value["origin"]


def paired(rows, answer_kind):
    field = answer_kind + "_score"
    improved = [row["question_id"] for row in rows if row[field] and not row["baseline_score"]]
    regressed = [row["question_id"] for row in rows if not row[field] and row["baseline_score"]]
    return {"count": len(rows), "baseline_correct": sum(row["baseline_score"] for row in rows),
        "correct": sum(row[field] for row in rows), "accuracy": sum(row[field] for row in rows) / len(rows) if rows else None,
        "improved": len(improved), "regressed": len(regressed), "net_correct_change": len(improved) - len(regressed),
        "improved_ids": improved, "regressed_ids": regressed}


def run(*, output_dir, sources=None, baselines=None, domains=("enterprise", "web"),
        controls_per_domain=12, dry_run=False, expected_counts=None):
    domains = tuple(domains)
    require(domains and len(set(domains)) == len(domains) and set(domains).issubset(DEFAULT_SOURCES), "Invalid domains")
    require(type(controls_per_domain) is int and controls_per_domain >= 0, "Invalid normal control count")
    require(type(CONCURRENCY) is int and CONCURRENCY > 0 and 0 < REQUEST_TIMEOUT_SECONDS < 500, "Invalid runtime limits")
    source_paths, baseline_paths = {**DEFAULT_SOURCES, **(sources or {})}, {**DEFAULT_BASELINES, **(baselines or {})}
    destination = Path(output_dir).expanduser().resolve()
    for domain in domains:
        for path in (source_paths[domain], baseline_paths[domain]):
            path = Path(path).expanduser().resolve()
            require(not path.is_relative_to(destination) and not destination.is_relative_to(path), "Output overlaps frozen inputs")
    counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    with ExitStack() as stack:
        inputs = {domain: FrozenInput(domain, source_paths[domain], baseline_paths[domain], stack,
                                     counts[domain], controls_per_domain) for domain in domains}
        method_names = {LAUNCHER, "memory_modules/abstention_evidence_v12.py"}
        for context in inputs.values():
            method_names.update(context.method_hashes)
        method_hashes = {name: file_sha256(ROOT / name) for name in sorted(method_names)}
        identity = {"method": METHOD, "domains": domains, "control_seed": CONTROL_SEED,
            "controls_per_domain": controls_per_domain, "inputs": {domain: context.identity for domain, context in inputs.items()},
            "method_sha256": method_hashes, "runtime": {"concurrency": CONCURRENCY, "max_tokens": MAX_TOKENS,
                "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS, "response_body_limit_bytes": MAX_RESPONSE_BYTES,
                "thinking": True, "sdk_retries": 0, "automatic_transport_retries": 0},
            "selection_policy": "all_abstention_and_fixed_hash_normal_controls_without_scores",
            "prediction_policy": "apply_v12_only_to_abstention_keep_normal_controls_diagnostic",
            "cache_priority": ["v11", "source", "v6", "v5"], "stages": ["generation", "selection"]}
        fingerprint = payload_sha256(identity)
        def verify():
            for context in inputs.values():
                context.verify()
            require(all(file_sha256(ROOT / name) == digest for name, digest in method_hashes.items()), "v12 method changed")
        plan = {"method": METHOD, "run_fingerprint": fingerprint, "output_dir": str(destination),
            "selected": {domain: dict(Counter(context.groups.values())) for domain, context in inputs.items()},
            "selected_total": sum(len(context.selected) for context in inputs.values()), "runtime": identity["runtime"],
            "dry_run": dry_run, "model_requests": 0 if dry_run else "at most one per usable question per stage"}
        manifest_path = destination / "v12_manifest.json"
        def load_manifest():
            value = read_json(manifest_path) if manifest_path.is_file() else None
            if value is not None:
                require(value.get("fingerprint") == fingerprint and payload_sha256(value["identity"]) == fingerprint,
                        "v12 resume identity changed; choose a new output directory")
            else:
                require(not destination.exists() or not any(destination.iterdir()), "New v12 output must be empty")
            return value
        manifest = load_manifest()
        verify()
        if dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
            return plan
        destination.parent.mkdir(parents=True, exist_ok=True)
        import fcntl
        lock = stack.enter_context((destination.parent / (destination.name + ".lock")).open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = load_manifest()
        if manifest and manifest.get("outcome") == "complete":
            require({name: digest for name, digest in tree_hashes(destination).items() if name != "v12_manifest.json"}
                    == manifest["output_files"],
                    "Completed v12 output changed")
            return read_json(destination / "aggregated_metrics.json")
        if manifest is None:
            manifest = {"identity": identity, "fingerprint": fingerprint, "created_at_utc": utc_now_iso(), "invocations": []}
        invocation = {"timestamp": utc_now_iso(), "resume": manifest_path.exists()}
        manifest["invocations"].append(invocation)
        manifest["outcome"] = "running"
        atomic_write_json(manifest_path, manifest)
        started = time.monotonic()
        try:
            generation_jobs = {(domain, qid): context.jobs[qid] for domain, context in inputs.items() for qid in context.selected}
            gen_started = time.monotonic()
            generation = asyncio.run(run_phase("generation", inputs, generation_jobs, destination, fingerprint))
            generation_seconds = time.monotonic() - gen_started
            verify()
            selection_jobs = {}
            for key, source_job in generation_jobs.items():
                domain, qid = key; context = inputs[domain]; current = context.predictions[qid]["answer"]
                proposed = generation[key].get("answer") if generation[key]["status"] == "proposal" else None
                pool = [current, original_answer(context.records[qid]), context.frozen_answers["v6"].get(qid),
                        context.frozen_answers["v5"].get(qid), proposed]
                answers = list(dict.fromkeys(answer for answer in pool if isinstance(answer, str)
                    and (answer == current or answer.strip() and not is_unknown(answer))))
                require(len(answers) <= 5, "Candidate pool exceeded its fixed five sources")
                job = protocol.build_selection_job(source_job, answers, current, domain=domain)
                if len(answers) <= 1 and not job.get("skip_status"):
                    job = {**job, "skip_status": "no_distinct_candidate"}
                selection_jobs[key] = job
            sel_started = time.monotonic()
            selection = asyncio.run(run_phase("selection", inputs, selection_jobs, destination, fingerprint))
            selection_seconds = time.monotonic() - sel_started
            verify()
            # All model choices are frozen before any new grades become available.
            scoring_started = time.monotonic(); score_counts = Counter(); rows = []
            for domain, context in inputs.items():
                for qid, source in context.records.items():
                    current = context.predictions[qid]
                    row = {"domain": domain, "question_id": qid, "selected": qid in context.groups,
                        "group": context.groups.get(qid, "unselected_normal"),
                        "baseline_answer": current["answer"], "baseline_score": current["score_bool"],
                        "source_baseline_answer": original_answer(source), "source_baseline_score": correct_source(source),
                        "generation_answer": current["answer"], "generation_score": current["score_bool"],
                        "final_answer": current["answer"], "final_score": current["score_bool"]}
                    if qid in context.groups:
                        gen, sel = generation[domain, qid], selection[domain, qid]
                        row.update(generation_status=gen["status"], selection_status=sel["status"])
                        for kind, value, accepted in (("generation", gen, "proposal"), ("final", sel, "selected")):
                            answer = value.get("answer") if value["status"] == accepted else current["answer"]
                            require(isinstance(answer, str), "Accepted answer is not text")
                            row[kind + "_answer"] = answer
                            if answer != current["answer"]:
                                score, origin = score_answer(context, qid, answer, destination, fingerprint, score_counts)
                                row[kind + "_score"], row[kind + "_score_origin"] = score, origin
                            else:
                                row[kind + "_score_origin"] = "v11_unchanged"
                    apply_v12 = row["group"] == "abstention"
                    row.update(applied_answer=row["final_answer"] if apply_v12 else row["baseline_answer"],
                               applied_score=row["final_score"] if apply_v12 else row["baseline_score"],
                               application_scope="abstention" if apply_v12 else "retained_v11_normal")
                    rows.append(row)
            scoring_seconds = time.monotonic() - scoring_started
            verify()
            cohorts = {}
            for domain in domains:
                domain_rows = [row for row in rows if row["domain"] == domain]
                full_rows = [row if row["group"] == "abstention" else
                    {**row, "generation_answer": row["baseline_answer"], "generation_score": row["baseline_score"],
                     "final_answer": row["baseline_answer"], "final_score": row["baseline_score"]} for row in domain_rows]
                cohorts[domain] = {group: {kind: paired(subset, kind) for kind in ("generation", "final")}
                    for group, subset in {"full": full_rows, "abs_only_full_set": full_rows,
                        "selected": [r for r in domain_rows if r["selected"]],
                        "abstention": [r for r in domain_rows if r["group"] == "abstention"],
                        "normal_controls": [r for r in domain_rows if r["group"] == "normal_control"]}.items()}
            attempts = {phase: [read_json(path) for path in (destination / phase).glob("*/*/attempt_*.json")]
                        for phase in ("generation", "selection")}
            transport_cost = {phase: {"requests": len(events), "statuses": dict(Counter(e["status"] for e in events)),
                "request_seconds": sum(e["duration_seconds"] for e in events),
                "usage_missing": sum(e.get("usage") is None for e in events),
                "known_usage": {key: sum((e.get("usage") or {}).get(key, 0) for e in events)
                                for key in ("prompt_tokens", "completion_tokens", "total_tokens")}}
                              for phase, events in attempts.items()}
            metrics = {"method": METHOD, "run_fingerprint": fingerprint, "selected_total": plan["selected_total"],
                "cohorts": cohorts, "transport": transport_cost, "score_calls": dict(score_counts),
                "runtime_seconds_this_invocation": {"generation": generation_seconds, "selection": selection_seconds,
                    "scoring": scoring_seconds, "total": time.monotonic() - started}, "applied_to_source": False,
                "notes": ["Development experiment: all abstention labels and fixed normal controls; labels and grades are excluded from model messages.",
                    "Generation direct application and independent selector application are reported separately against the frozen v11 baseline.",
                    "Full-set metrics and predictions apply v12 only to abstention questions; normal controls retain v11 in the full set and have separate diagnostic results.",
                    "One request per phase; completed failures retain the baseline and are not resampled on resume.",
                    "Exact score reuse priority is v11, original source, v6, v5; scores never determine candidates or selection."]}
            atomic_write_jsonl(destination / "candidate_results.jsonl", rows)
            atomic_write_jsonl(destination / "predictions.jsonl", [{"domain": r["domain"], "question_id": r["question_id"],
                "answer": r["applied_answer"], "score_bool": r["applied_score"], "selected": r["selected"],
                "application_scope": r["application_scope"]} for r in rows])
            atomic_write_json(destination / "aggregated_metrics.json", metrics)
            invocation.update(completed_at_utc=utc_now_iso(), outcome="complete")
            manifest.update(outcome="complete", completed_at_utc=utc_now_iso(), output_files={
                name: digest for name, digest in tree_hashes(destination).items() if name != "v12_manifest.json"})
            atomic_write_json(manifest_path, manifest)
            print(json.dumps({"output_dir": str(destination), "cohorts": cohorts, "transport": transport_cost}, indent=2), flush=True)
            return metrics
        except BaseException as exc:
            invocation.update(interrupted_at_utc=utc_now_iso(), outcome=type(exc).__name__)
            atomic_write_json(manifest_path, manifest)
            raise


def bootstrap(argv):
    keys = Path(os.environ.get("KEYS_FILE", ROOT / "keys_pool/set_keys.sh")).expanduser().resolve()
    require(keys.is_file(), "Set KEYS_FILE to the existing Reader/Judge credential script")
    command = r'''
set +x
set -eo pipefail
source "$1" >/dev/null 2>&1
set +x
set +u
if [ -z "$READER_API_KEYS" ]; then export READER_API_KEYS="$OPENAI_API_KEYS"; fi
if [ -z "$READER_API_KEY" ]; then export READER_API_KEY="$OPENAI_API_KEY"; fi
if [ -z "$EVALUATOR_API_KEYS" ]; then export EVALUATOR_API_KEYS="$OPENAI_API_KEYS"; fi
if [ -z "$EVALUATOR_API_KEY" ]; then export EVALUATOR_API_KEY="$OPENAI_API_KEY"; fi
export READER_API_KEYS READER_API_KEY EVALUATOR_API_KEYS EVALUATOR_API_KEY
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$2" "$3" --bootstrapped "${@:4}"
'''
    raise SystemExit(subprocess.run(["bash", "-c", command, "abstention-v12", str(keys), sys.executable,
                                   str(ROOT / LAUNCHER), *argv], cwd=Path.cwd()).returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", choices=tuple(DEFAULT_SOURCES), default=list(DEFAULT_SOURCES))
    parser.add_argument("--controls-per-domain", type=int, default=12)
    for domain in DEFAULT_SOURCES:
        parser.add_argument("--" + domain + "-source", type=Path, default=DEFAULT_SOURCES[domain])
        parser.add_argument("--" + domain + "-v11", type=Path, default=DEFAULT_BASELINES[domain])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrapped", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.dry_run and not args.bootstrapped:
        bootstrap(sys.argv[1:])
    run(output_dir=args.output_dir, domains=args.domains, controls_per_domain=args.controls_per_domain, dry_run=args.dry_run,
        sources={domain: getattr(args, domain + "_source") for domain in args.domains},
        baselines={domain: getattr(args, domain + "_v11") for domain in args.domains})


if __name__ == "__main__":
    main()
