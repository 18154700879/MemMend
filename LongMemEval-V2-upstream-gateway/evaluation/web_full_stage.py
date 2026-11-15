"""Web orchestration for the frozen Reader and candidate-selection engines.

Only the domain checks and stage metadata live here. Requests, validation,
checkpoints and Judge scoring remain owned by the supplied engine/protocol.
"""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import json
import math
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

from memory_modules.web_review_packet import is_web_prompt


class _WebProgressStream:
    """Translate only the frozen engines' leading progress labels."""
    LABELS = {"[enterprise-blind-reader] ": "[web-blind-reader] ",
              "[enterprise-candidate-gate] ": "[web-candidate-gate] ",
              "Enterprise blind Reader:": "Web blind Reader:",
              "Enterprise candidate gate:": "Web candidate gate:"}

    def __init__(self, stream):
        self.stream = stream

    def write(self, value):
        start = int(value.startswith("\r"))
        for old, new in self.LABELS.items():
            if value.startswith(old, start):
                self.stream.write(value[:start] + new + value[start + len(old):])
                return len(value)
        return self.stream.write(value)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _has_enterprise_identity(question, sources):
    if re.search(r"\bservice[-\s]*now\b", question, re.I):
        return True
    for source in sources.values():
        try:
            host = urlsplit(source.get("url") or "").hostname or ""
        except ValueError:
            continue
        if host == "service-now.com" or host.endswith(".service-now.com"):
            return True
    return False


def run_stage(engine, *, run_dir, output_dir, dry_run=False, selection, generation=None):
    """Run one Web stage with engine-owned I/O and an optional frozen generator."""
    preparation_started = time.monotonic()
    print(json.dumps({"phase": "web_stage_preparation_started", "timestamp": engine.utc_now_iso(),
                      "method": engine.METHOD}), flush=True)
    require = engine.require
    source, destination = Path(run_dir).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    require(not destination.is_relative_to(source) and not source.is_relative_to(destination),
            "Web stage output must be a separate directory outside the source")
    require(type(engine.CONCURRENCY) is int and engine.CONCURRENCY > 0, "Invalid Web concurrency")
    require(type(engine.MAX_TOKENS) is int and engine.MAX_TOKENS > 0, "Invalid Web token budget")
    require(type(engine.MAX_RESPONSE_BYTES) is int and engine.MAX_RESPONSE_BYTES > 0,
            "Invalid Web response byte limit")
    require(math.isfinite(engine.REQUEST_TIMEOUT_SECONDS) and 0 < engine.REQUEST_TIMEOUT_SECONDS < 500,
            "Web deadline must be below the deployment 500-second cutoff")
    gate = generation is not None
    require(engine.protocol.CANDIDATE_ANSWER_VISIBLE is gate, "Web stage candidate visibility mismatch")
    require(engine.METHOD == engine.protocol.METHOD, "Web protocol identity mismatch")
    paths = {name: source / name for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}
    require(all(path.is_file() for path in paths.values()), f"Web source run files are required: {source}")
    source_hashes = {name: engine.file_sha256(path) for name, path in paths.items()}
    records, prompts = engine.load_rows(paths["per_question.jsonl"]), engine.load_rows(paths["prompt_rows.jsonl"])
    engine._check_saved_run(records, prompts)
    require(records and all(type(row.get("score_bool")) is bool and type(row.get("is_unknown")) is bool
                            for row in records), "Web source grades must be complete")
    saved_args = json.loads(paths["run_args.json"].read_text())
    require(isinstance(saved_args, dict) and saved_args.get("domain") == "web",
            "Web stages require saved domain=web; Enterprise sources are excluded")
    by_id, prompt_by_id = {row["question_id"]: row for row in records}, {row["question_id"]: row for row in prompts}
    require(len(by_id) == len(records) and len(prompt_by_id) == len(prompts), "Duplicate Web source question IDs")
    require(isinstance(selection, dict) and bool(selection), "Web selection must have groups")
    selected_ids = []
    for group, rows in selection.items():
        require(group in {"all_web", "observable_v9_unknown"} and isinstance(rows, list) and bool(rows),
                "Invalid Web selection group")
        for row in rows:
            require(isinstance(row, dict) and row.get("question_id") in by_id
                    and row == by_id[row["question_id"]], "Selected Web source identity mismatch")
            selected_ids.append(row["question_id"])
    require(len(selected_ids) == len(set(selected_ids)), "Web selection contains duplicate questions")
    if "all_web" in selection:
        require(set(selected_ids) == set(by_id), "all_web must cover every saved question")
    if gate:
        generation.validate_inputs(by_id, prompt_by_id, selected_ids)
    jobs = {}
    for group, rows in selection.items():
        for row in rows:
            qid = row["question_id"]
            bound = {**row, "_generation_review": generation.reviews[qid]} if gate else row
            job = engine.protocol.prepare_job(bound, prompt_by_id[qid])
            sources = job["catalog"]["sources"]
            require(not _has_enterprise_identity(job["question"], sources),
                    "Web stage excludes Enterprise/ServiceNow questions and sources")
            if sources:
                require(is_web_prompt(prompt_by_id[qid], job["catalog"]), "Selected question lacks Web identity")
            else:
                require(bool(job["skip_status"]), "Empty Web sources must produce a preflight skip")
            require(job["packet_diagnostics"].get("candidate_visible") is gate,
                    "Web packet candidate visibility mismatch")
            job.update(group=group, route_reasons=[group])
            jobs[qid] = job
    args = engine.reader_args(saved_args, concurrency=engine.CONCURRENCY,
                              max_completion_tokens=engine.MAX_TOKENS)
    args.reader_enable_thinking = True
    args.timeout_seconds = engine.REQUEST_TIMEOUT_SECONDS
    args.evaluator_timeout_seconds = min(args.evaluator_timeout_seconds, engine.REQUEST_TIMEOUT_SECONDS)
    if any(prompt_by_id[qid]["eval_name"] in engine.LLM_EVAL_FUNCTIONS for qid in jobs):
        require(args.evaluator_model and args.evaluator_base_url, "Saved Web Judge configuration is required")
    settings = vars(args).copy()
    for name in ("base_url", "evaluator_base_url"):
        settings[name + "_sha256"] = engine.payload_sha256(settings.pop(name))
    settings["thinking_request_policy"] = "explicit_chat_template_kwargs_enable_thinking_true"
    scope = engine.READER_SCOPE if gate else "blind_reader_answering"
    policy = {"scope": scope, "concurrency": engine.CONCURRENCY, "max_completion_tokens": engine.MAX_TOKENS,
        "request_timeout_seconds": engine.REQUEST_TIMEOUT_SECONDS, "stream": True, "sdk_retries": 0,
        "transport_attempts_per_invocation": 1, "response_body_limit_bytes": engine.MAX_RESPONSE_BYTES,
        "requires_stop_and_done": True, "automatic_retrieval": False, "automatic_repair_rounds": 0}
    if gate:
        policy["candidate_answer_visible"] = True
    judge_policy = {"unchanged_original_evaluator": True, "sdk_max_retries": engine.OPENAI_MAX_RETRIES,
        "per_request_timeout_seconds": args.evaluator_timeout_seconds, "absolute_wall_clock_deadline": False,
        "note": "Reader one-attempt policy does not change the existing Judge SDK retry policy."}
    selection_policy = "all_saved_web_questions" if "all_web" in selection else "observable_v9_unknown"
    visibility = {"candidate_application": "disabled", "candidate_answer_visible": gate,
        "provenance_policy": "program_owned_packet_provenance", "citation_policy": "no_model_citation_claim"}
    method_paths = {name: engine.ROOT / name for name in engine.METHOD_FILES}
    method_hashes = {name: engine.file_sha256(path) for name, path in method_paths.items()}
    launcher_path = Path(engine.__file__).resolve()
    launcher_hash = engine.file_sha256(launcher_path)
    identity = {"method": engine.METHOD, "source_files": source_hashes, "settings": settings,
        "runtime_policy": policy, "groups": {name: [row["question_id"] for row in rows]
            for name, rows in selection.items()}, "selection_policy": selection_policy,
        "selection_metadata": {"policy": selection_policy, "selection_uses_grades": False},
        "judge_policy": judge_policy, "selected_inputs": {qid: job["input_sha256"] for qid, job in jobs.items()},
        "method_sha256": method_hashes, "launcher_sha256": launcher_hash, **visibility}
    if gate:
        identity.update(scope=scope, generation_inputs={"run_dir": str(generation.directory),
            "run_fingerprint": generation.fingerprint, "files_sha256": dict(generation.file_hashes)})
    fingerprint = engine.payload_sha256(identity)
    baseline_correct = sum(engine.correct(row) for row in records)
    plan = {"method": engine.METHOD, "source_run_dir": str(source), "output_dir": str(destination),
        "source_questions": len(records), "source_correct": baseline_correct, "selected_questions": len(jobs),
        "groups": {name: len(rows) for name, rows in selection.items()}, "reader_model": args.model,
        "reader_enable_thinking": True, "source_reader_enable_thinking": saved_args.get("reader_enable_thinking"),
        "thinking_request_policy": settings["thinking_request_policy"], "runtime_policy": policy,
        "judge_policy": judge_policy, "preflight_skips": dict(Counter(job["skip_status"]
            for job in jobs.values() if job["skip_status"])), "retrieval_analysis_visible": False,
        "gold_visible": False, "web_included": True, "domain": "web", "selection_note": selection_policy, **visibility}
    if gate:
        plan.update(scope=scope, generation_stage=generation.report, gate_can_author_answer=False,
            gate_eligible_questions=sum(job["generation_status"] == "correction_proposed" for job in jobs.values()))
    manifest_path = destination / "pilot_manifest.json"

    def read_manifest():
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            require(manifest.get("fingerprint") == fingerprint
                    and engine.payload_sha256(manifest.get("identity")) == fingerprint,
                    "Web stage resume identity changed; use a new output directory")
            return manifest
        require(not destination.exists() or not any(destination.iterdir()), "New Web stage output must be empty")
        return None

    def verify_inputs():
        require(all(engine.file_sha256(path) == source_hashes[name] for name, path in paths.items()),
                "Web source files changed during stage")
        require(all(engine.file_sha256(path) == method_hashes[name] for name, path in method_paths.items())
                and engine.file_sha256(launcher_path) == launcher_hash, "Web stage method files changed")
        if gate:
            generation.assert_unchanged()

    read_manifest()
    verify_inputs()
    plan["preparation_wall_seconds"] = time.monotonic() - preparation_started
    console_plan = {key: value for key, value in plan.items() if key != "generation_stage"}
    if gate:
        console_plan["generation_stage"] = {"run_dir": str(generation.directory),
            "run_fingerprint": generation.fingerprint, "selected_questions": len(generation.reviews)}
    print(json.dumps({"phase": "web_stage_preparation_complete", "timestamp": engine.utc_now_iso(),
                      **console_plan}, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        return plan
    import fcntl
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / (destination.name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this Web stage output") from exc
        manifest = read_manifest()
        resume = manifest is not None
        verify_inputs()
        if manifest is None:
            destination.mkdir(parents=True, exist_ok=True)
            manifest = {"fingerprint": fingerprint, "identity": identity, "source_run_dir": str(source),
                        "created_at_utc": engine.utc_now_iso(), "invocations": []}
        invocation = {"timestamp": engine.utc_now_iso(), "resume": resume, "runtime_policy": policy}
        manifest["invocations"].append(invocation)
        engine.atomic_write_json(manifest_path, manifest)
        # Blind engines have no per-request callback interface.
        callbacks = {"verify_inputs": verify_inputs} if gate else {}
        try:
            store = engine.ReviewStore(destination / "review_checkpoints", fingerprint)
            old_counts = {qid: len(store.attempts(job)) for qid, job in jobs.items()}
            started = time.monotonic()
            with redirect_stdout(_WebProgressStream(sys.stdout)), redirect_stderr(_WebProgressStream(sys.stderr)):
                outputs = engine.asyncio.run(engine.generate_reviews(args, jobs, store, **callbacks))
            review_seconds = time.monotonic() - started
            verify_inputs()
            engine.atomic_write_jsonl(destination / "review_outputs.jsonl", [
                {"question_id": qid, "review": outputs[qid], "attempts": store.attempts(job)} for qid, job in jobs.items()])
            backlog = [entry for qid, job in jobs.items()
                       if (entry := engine.backlog_entry(job, outputs[qid])) is not None]
            engine.atomic_write_jsonl(destination / "retrieval_backlog.jsonl", backlog)
            engine.atomic_write_jsonl(destination / "validation_backlog.jsonl", [
                {"question_id": qid, "errors": result["validation"]["errors"]}
                for qid, result in outputs.items() if result["status"] == "invalid_review"])
            started = time.monotonic()
            candidates, scores_new, scores_reused = engine.score_candidates(
                jobs, outputs, by_id, prompt_by_id, args, destination, fingerprint, **callbacks)
            scoring_seconds = time.monotonic() - started
            verify_inputs()
            engine.atomic_write_jsonl(destination / "candidate_results.jsonl", candidates)
            attempts = [attempt for job in jobs.values() for attempt in store.attempts(job)]
            latest = [attempt for attempt in attempts if attempt["attempt"] > old_counts[attempt["question_id"]]]
            transport = {"requests_started": len(attempts), "requests_started_this_invocation": len(latest),
                "attempt_statuses": dict(Counter(attempt["status"] for attempt in attempts)),
                "attempt_statuses_this_invocation": dict(Counter(attempt["status"] for attempt in latest)),
                "request_seconds_by_status": {status: sum(attempt["duration_seconds"] for attempt in attempts
                    if attempt["status"] == status) for status in sorted({attempt["status"] for attempt in attempts})},
                "attempts_without_usage": sum(attempt["usage"] is None for attempt in attempts),
                "review_wall_seconds_this_invocation": review_seconds,
                "scoring_wall_seconds_this_invocation": scoring_seconds}
            metrics = {"method": engine.METHOD, "run_fingerprint": fingerprint, "plan": plan,
                "source_baseline": {"count": len(records), "correct": baseline_correct,
                    "accuracy": baseline_correct / len(records)},
                "pilot": {**engine.summarize_rows(candidates), "groups": {name: engine.summarize_rows(
                    [row for row in candidates if row["group"] == name]) for name in selection},
                    "retrieval_backlog_questions": len(backlog), "scores_new": scores_new, "scores_reused": scores_reused},
                "transport": transport,
                "notes": ["Web saved-evidence stage; original answers and grades are not modified.",
                    "Gold and grades stay outside Reader messages and candidate routing.",
                    "Program-owned packet provenance identifies supplied sources; semantic entailment is not verified.",
                    "Missing-evidence diagnoses are unverified retrieval tasks, not automatic retrieval.",
                    "Paired metrics retain baseline for non-proposals; they are not independent-answer accuracy.",
                    "The existing evaluator scores the complete boxed answer without review metadata."]}
            if gate:
                transport["stage"] = "gate"
                metrics.update(scope=scope, candidate_answer_visible=True, generation_stage=generation.report,
                    stage_costs={"generation": generation.transport_cost, "gate": transport})
                metrics["notes"].append("The gate selects only fixed answers; generation costs remain reported separately.")
            else:
                metrics["notes"].append("The old answer is excluded from Reader messages and retained for paired scoring.")
            verify_inputs()
            engine.atomic_write_json(destination / "aggregated_metrics.json", metrics)
            invocation.update(completed_at_utc=engine.utc_now_iso(), outcome="complete", requests_started=len(latest))
            engine.atomic_write_json(manifest_path, manifest)
            print(json.dumps({"phase": "web_stage_complete", "timestamp": engine.utc_now_iso(),
                "method": engine.METHOD, "output_dir": str(destination), "pilot": metrics["pilot"],
                "transport": transport}, ensure_ascii=False, indent=2), flush=True)
            return metrics
        except BaseException as exc:
            invocation.update(interrupted_at_utc=engine.utc_now_iso(), outcome=type(exc).__name__)
            engine.atomic_write_json(manifest_path, manifest)
            raise
