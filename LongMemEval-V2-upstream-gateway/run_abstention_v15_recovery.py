#!/usr/bin/env python3
"""Recover only v15 network failures, preserving every completed generation.

Uses a new output tree and the same v13 answer baseline, v15 prompts and runtime.
Old non-network-failure results are explicitly reused with receipts; their
HTTP attempts are not copied or counted as new requests. New selection jobs use
the frozen/recovered v15 generation result and only the current/new answer pair.
"""
from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAUNCHER = Path(__file__).name
METHOD = "abstention_single_state_relations_v15_network_recovery"
SOURCE_METHOD = "abstention_single_state_relations_v15"
DEFAULT_RECOVERY_SOURCE = ROOT / "runs/abstention_v15_20260921"
SCORE_PRIORITY = ("v15", "v13", "v11", "source", "v6", "v5")

_spec = importlib.util.spec_from_file_location("_v15_network_recovery_base", ROOT / "run_abstention_v15.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen v15 runner")
previous = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = previous
_spec.loader.exec_module(previous)
engine, protocol = previous.engine, previous.protocol
_BaseFrozenInput = previous.FrozenInput
_base_request_job = engine.request_job
_base_run = previous.run
_hash = engine.payload_sha256
_write_json = previous._write_json


def network_failure(event):
    if event is None or event.get("status") != "request_failed":
        return False
    transport = event.get("transport") or {}
    if transport.get("complete") is True:
        return False
    return ((event.get("error_type") == "APIConnectionError" and transport.get("http_status") is None)
            or (event.get("error_type") == "ReadError" and transport.get("http_status") in {None, 200}))


def source_stage(context, phase, qid, job):
    directory = context.recovery_root / phase / "enterprise" / qid
    path = directory / "result.json"
    result = engine.read_json(path)
    expected = {"run_fingerprint": context.recovery_fingerprint, "domain": "enterprise",
        "question_id": qid, "phase": phase, "input_sha256": job["input_sha256"]}
    engine.require(all(result.get(key) == value for key, value in expected.items()), "Frozen v15 stage identity differs")
    paths = sorted(directory.glob("attempt_*.json"))
    attempts = [engine.read_json(path) for path in paths]
    body = engine.explicit_request(context.args, job["messages"])
    body.pop("timeout", None)
    body.update(body.pop("extra_body", None) or {})
    body["stream"] = True
    engine.require([event["attempt"] for event in attempts] == list(range(1, len(attempts) + 1)), "Frozen v15 attempt sequence differs")
    for event in attempts:
        engine.require(all(event.get(key) == value for key, value in expected.items())
            and event["messages_sha256"] == engine.payload_sha256(job["messages"])
            and event["request_parameters"] == {key: value for key, value in body.items() if key != "messages"}
            and event["expected_request_json_sha256"] == engine.payload_sha256(body), "Frozen v15 request binding differs")
    terminal = None
    if job["skip_status"]:
        engine.require(not attempts and result["status"] == "skipped" and result["answer"] is None
            and result["skip_status"] == job["skip_status"], "Frozen v15 skip differs")
    else:
        completed = [event for event in attempts if event["status"] != "interrupted"]
        engine.require(len(completed) == 1 and attempts[-1] is completed[0], "Frozen v15 terminal attempt differs")
        terminal = completed[0]
        if terminal["status"] == "ok":
            engine.require(terminal["transport"]["complete"] is True and terminal["transport"]["done_marker"] is True
                and terminal["finish_reason"] == "stop" and bool(terminal["response_raw"].strip()), "Frozen v15 success is incomplete")
            parser = protocol.parse_generation if phase == "generation" else protocol.parse_selection
            parsed = parser(terminal["response_raw"], job)
            engine.require(all(result.get(key) == value for key, value in parsed.items()), "Frozen v15 parsed response differs")
        else:
            # Failed/empty responses are never parsed into proposals.
            engine.require(result["status"] == "failed" and result["answer"] is None
                and result["transport_status"] == terminal["status"], "Frozen v15 transport failure differs")
    return {"job": job, "result": result, "result_path": path, "attempt_paths": paths,
            "terminal": terminal, "recoverable": network_failure(terminal)}


class FrozenInput(_BaseFrozenInput):
    def __init__(self, domain, source, baseline, stack, counts, controls):
        super().__init__(domain, source, baseline, stack, counts, controls)
        self.recovery_root = Path(DEFAULT_RECOVERY_SOURCE).expanduser().resolve()
        for frozen in (self.source, self.baseline, self.overlay_root):
            engine.require(not self.recovery_root.is_relative_to(frozen) and not frozen.is_relative_to(self.recovery_root),
                           "Recovery source overlaps prior frozen inputs")
        lock_path = self.recovery_root.parent / (self.recovery_root.name + ".lock")
        if lock_path.exists():
            import fcntl
            engine.require(lock_path.is_file() and not lock_path.is_symlink(), "Invalid v15 recovery source lock")
            lock = stack.enter_context(lock_path.open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        manifest = engine.read_json(self.recovery_root / "v12_manifest.json")
        identity = manifest["identity"]
        engine.require(manifest.get("outcome") == "complete" and identity.get("method") == SOURCE_METHOD
            and engine.payload_sha256(identity) == manifest["fingerprint"] and identity.get("domains") == ["enterprise"]
            and manifest["invocations"][-1].get("outcome") == "complete"
            and bool(manifest["invocations"][-1].get("completed_at_utc")) and bool(manifest.get("completed_at_utc")),
            "Recovery source must be completed v15")
        self.recovery_files = engine.tree_hashes(self.recovery_root)
        engine.require({name: sha for name, sha in self.recovery_files.items() if name != "v12_manifest.json"}
            == manifest["output_files"], "Frozen v15 output inventory/hash differs")
        engine.require(identity["inputs"]["enterprise"] == self.identity, "Recovery changed v15 source, baseline or generation inputs")
        expected_runtime = {"concurrency": engine.CONCURRENCY, "max_tokens": engine.MAX_TOKENS,
            "request_timeout_seconds": engine.REQUEST_TIMEOUT_SECONDS, "response_body_limit_bytes": engine.MAX_RESPONSE_BYTES,
            "thinking": True, "sdk_retries": 0, "automatic_transport_retries": 0}
        engine.require(identity["runtime"] == expected_runtime and identity["controls_per_domain"] == controls
            and identity["prediction_policy"] == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic"
            and identity["current_baseline"] == "completed_v13_abs_only", "Recovery changed v15 runtime or application policy")
        methods = identity["method_sha256"]
        engine.require(all(not Path(name).is_absolute() and ".." not in Path(name).parts
            and engine.file_sha256(ROOT / name) == sha for name, sha in methods.items())
            and all(methods.get(name) == sha for name, sha in self.method_hashes.items()), "Frozen v15 method dependencies changed")
        self.recovery_fingerprint = manifest["fingerprint"]
        self.recovery_binding = identity["inputs"]["enterprise"]
        self.recovery_stages, self.recovery_scores = {}, {}
        old_rows = engine.indexed(self.recovery_root / "candidate_results.jsonl")
        self.recovery_predictions = engine.indexed(self.recovery_root / "predictions.jsonl")
        engine.require(set(old_rows) == set(self.recovery_predictions) == set(self.records) == set(self.jobs), "Frozen v15 cohort differs")
        score_paths = set()
        for qid, job in self.jobs.items():
            engine.require(job["input_sha256"] == self.recovery_binding["generation_inputs"][qid], "Recovery generation input changed")
            gen = source_stage(self, "generation", qid, job)
            self.recovery_stages["generation", qid] = gen
            generated = gen["result"]
            current = self.predictions[qid]
            proposed = generated.get("answer") if generated["status"] == "proposal" else None
            shadow = {**job, "v15_generation_result": {"status": generated["status"], "answer": generated.get("answer")}}
            gate = protocol.build_selection_job(shadow, [current["answer"]] + ([proposed] if proposed is not None else []),
                                                current["answer"], domain=domain)
            sel = source_stage(self, "selection", qid, gate)
            self.recovery_stages["selection", qid] = sel
            selected = sel["result"]
            final = selected.get("answer") if selected["status"] == "selected" else current["answer"]
            row, prediction = old_rows[qid], self.recovery_predictions[qid]
            group = self.groups[qid]
            engine.require(row["domain"] == prediction["domain"] == "enterprise" and row["selected"] is True
                and prediction["selected"] is True and row["group"] == group and row["baseline_origin"] == "v13_applied_predictions"
                and (row["baseline_answer"], row["baseline_score"]) == (current["answer"], current["score_bool"])
                and row["generation_answer"] == (proposed if proposed is not None else current["answer"])
                and row["final_answer"] == final and row["generation_status"] == generated["status"]
                and row["selection_status"] == selected["status"], "Frozen v15 row differs from its frozen source/decisions")
            for kind in ("generation", "final"):
                answer, score = row[kind + "_answer"], row[kind + "_score"]
                engine.require(isinstance(answer, str) and type(score) is bool, "Incomplete frozen v15 grade")
                if answer == current["answer"]:
                    engine.require(score == current["score_bool"] and row[kind + "_score_origin"] == "v13_unchanged", "Frozen unchanged v15 grade differs")
                    continue
                output_hash = engine.payload_sha256("\\boxed{" + answer + "}")
                relative = "score_checkpoints/enterprise/" + qid + "/" + output_hash + ".json"
                score_paths.add(relative)
                path = self.recovery_root / relative
                cached = engine.read_json(path)
                engine.require(relative in self.recovery_files and cached["run_fingerprint"] == self.recovery_fingerprint
                    and cached["domain"] == "enterprise" and cached["question_id"] == qid
                    and cached["output_sha256"] == output_hash and type(cached["score_bool"]) is bool and cached["score_bool"] == score
                    and cached["origin"] == row[kind + "_score_origin"], "Frozen v15 score checkpoint binding differs")
                if previous.same_judge(self.recovery_binding, self.args):
                    engine.require(cached["judge_sha256"] == engine.payload_sha256(engine.judge_signature(self.args)), "Frozen v15 Judge signature differs")
                existing = self.recovery_scores.get((qid, answer))
                engine.require(existing is None or existing[0] == score, "Conflicting exact v15 grades")
                self.recovery_scores[qid, answer] = score, path, self.recovery_files[relative], cached["judge_sha256"]
            applied = (final, row["final_score"]) if group == "abstention" else (current["answer"], current["score_bool"])
            scope = "abstention" if group == "abstention" else "retained_v11_normal"
            engine.require((row["applied_answer"], row["applied_score"]) == applied
                and (prediction["answer"], prediction["score_bool"]) == applied and type(prediction["score_bool"]) is bool
                and row["application_scope"] == prediction["application_scope"] == scope, "Frozen v15 applied a normal diagnostic proposal")
        engine.require({name for name in self.recovery_files if name.startswith("score_checkpoints/") and name.endswith(".json")}
            == score_paths, "Unexpected frozen v15 score checkpoints")
        self.recoverable_generation_ids = {qid for (phase, qid), stage in self.recovery_stages.items() if phase == "generation" and stage["recoverable"]}
        self.method_hashes.update(methods)
        self.method_hashes[LAUNCHER] = engine.file_sha256(ROOT / LAUNCHER)
        stage_counts = {phase: dict(Counter("recover_network_failure" if stage["recoverable"] else
            "reuse_skipped" if stage["result"]["status"] == "skipped" else "reuse_completed"
            for (name, _), stage in self.recovery_stages.items() if name == phase)) for phase in ("generation", "selection")}
        self.identity["recovery_source"] = {"run_dir": str(self.recovery_root), "method": SOURCE_METHOD,
            "run_fingerprint": self.recovery_fingerprint, "files_sha256": dict(self.recovery_files),
            "recover_only": {"status": "request_failed", "network_error_types": ["APIConnectionError", "ReadError"],
                "APIConnectionError_http_status": [None], "ReadError_http_status": [None, 200]},
            "source_stage_counts": stage_counts, "source_is_answer_baseline": False, "score_reuse_priority": list(SCORE_PRIORITY)}
        self.identity["recovery_method_sha256"] = {LAUNCHER: self.method_hashes[LAUNCHER]}
        self.verify()
        print(engine.json.dumps({"phase": "recovery_preflight", "source": str(self.recovery_root),
            "baseline": "completed_v13_abs_only", "source_stage_counts": stage_counts,
            "selection_inputs_rebuilt_after_generation": True}), flush=True)

    def verify(self):
        super().verify()
        if hasattr(self, "recovery_files"):
            engine.require(engine.tree_hashes(self.recovery_root) == self.recovery_files, "Frozen v15 recovery source changed")

    def exact_score(self, qid, answer):
        if previous.same_judge(self.recovery_binding, self.args):
            current = self.recovery_predictions[qid]
            if answer == current["answer"]:
                return current["score_bool"], "v15", self.recovery_root / "predictions.jsonl", self.recovery_files["predictions.jsonl"]
            cached = self.recovery_scores.get((qid, answer))
            if cached and cached[3] == engine.payload_sha256(engine.judge_signature(self.args)):
                return cached[0], "v15", cached[1], cached[2]
        return super().exact_score(qid, answer)


async def request_job(phase, context, job, destination, fingerprint, clients):
    qid = job["question_id"]
    directory = destination / phase / context.domain / qid
    result_path, receipt_path = directory / "result.json", directory / "reuse_receipt.json"
    old = context.recovery_stages[phase, qid]
    identical = (job["input_sha256"] == old["job"]["input_sha256"]
                 and job["messages"] == old["job"]["messages"])
    if phase == "generation":
        engine.require(identical, "Recovery must not alter a generation prompt")
    elif not identical:
        engine.require(qid in context.recoverable_generation_ids, "Selection changed without recovered generation")
    if result_path.exists():
        saved = engine.read_json(result_path)
        engine.require(saved.get("run_fingerprint") == fingerprint and saved.get("input_sha256") == job["input_sha256"]
            and saved.get("domain") == context.domain and saved.get("question_id") == qid and saved.get("phase") == phase,
            "Recovery resume identity differs")
        if "reused_from" in saved:
            engine.require(receipt_path.is_file() and engine.file_sha256(receipt_path) == saved["reuse_receipt_sha256"]
                and saved["reused_from"] == str(old["result_path"])
                and saved["reused_from_sha256"] == engine.file_sha256(old["result_path"]), "Recovery reuse receipt differs")
            engine.require(identical and not old["recoverable"]
                and saved.get("source_timestamp_utc") == old["result"]["timestamp_utc"]
                and all(saved.get(key) == value for key, value in old["result"].items()
                        if key not in {"run_fingerprint", "timestamp_utc"}), "Resumed reused result differs from frozen v15 content")
        return await _base_request_job(phase, context, job, destination, fingerprint, clients)
    if identical and not old["recoverable"]:
        relative = str(old["result_path"].relative_to(context.recovery_root))
        engine.require(engine.file_sha256(old["result_path"]) == context.recovery_files[relative], "Frozen result changed before reuse")
        receipt = {"schema_version": 1, "run_fingerprint": fingerprint, "domain": context.domain, "question_id": qid,
            "phase": phase, "input_sha256": job["input_sha256"], "messages_sha256": engine.payload_sha256(job["messages"]),
            "source_run_dir": str(context.recovery_root), "source_run_fingerprint": context.recovery_fingerprint,
            "source_result": {"path": relative, "sha256": context.recovery_files[relative]},
            "source_attempts": {str(path.relative_to(context.recovery_root)): context.recovery_files[str(path.relative_to(context.recovery_root))]
                                for path in old["attempt_paths"]},
            "source_result_status": old["result"]["status"], "source_transport_status": (old["terminal"] or {}).get("status"),
            "new_model_request": False, "kind": "frozen_non_network_failure_result"}
        _write_json(receipt_path, receipt)
        result = {**old["result"], "run_fingerprint": fingerprint, "timestamp_utc": engine.utc_now_iso(),
            "source_timestamp_utc": old["result"]["timestamp_utc"], "reused_from": str(old["result_path"]),
            "reused_from_sha256": context.recovery_files[relative], "reuse_receipt_sha256": engine.file_sha256(receipt_path)}
        _write_json(result_path, result)
        return result
    # Exactly the inherited one-attempt policy. A frozen output limit is never
    # treated as a network failure and never reaches this branch for generation.
    return await _base_request_job(phase, context, job, destination, fingerprint, clients)


def payload_sha256(value):
    if (isinstance(value, dict) and value.get("method") == METHOD
            and isinstance(value.get("inputs"), dict) and isinstance(value.get("runtime"), dict)):
        value["cache_priority"] = list(SCORE_PRIORITY)
        value["current_baseline"] = "completed_v13_abs_only"
        value["recovery_policy"] = "reuse_all_other_results_recover_request_failed_APIConnectionError_or_ReadError_only"
    return _hash(value)


def write_json(path, value):
    if Path(path).name == "aggregated_metrics.json" and value.get("method") == METHOD:
        value["current_baseline"] = "completed_v13_abs_only"
        value["score_reuse_priority"] = list(SCORE_PRIORITY)
        value["transport_scope"] = "new_requests_only; frozen result reuse is reported separately"
        root = Path(path).parent
        receipts = {phase: [engine.read_json(p) for p in (root / phase).glob("*/*/reuse_receipt.json")]
                    for phase in ("generation", "selection")}
        value["checkpoint_reuse"] = {phase: {"results": len(items),
            "source_result_statuses": dict(Counter(item["source_result_status"] for item in items)),
            "source_transport_statuses": dict(Counter(str(item["source_transport_status"]) for item in items))}
            for phase, items in receipts.items()}
        value["notes"] = [note.replace("frozen v11 baseline", "completed v13 applied baseline")
            .replace("apply v12 only", "apply v15 recovery only")
            .replace("normal controls retain v11", "normal controls retain the applied v13 baseline")
            .replace("priority is v11, original source, v6, v5", "priority is v15, v13, v11, original source, v6, v5")
            for note in value.get("notes", [])]
        value["notes"].append("Frozen v15 non-network-failure results have explicit reuse receipts; no historical HTTP attempts are copied into new request costs.")
    return _write_json(path, value)


def run(*, output_dir, domains=("enterprise",), **kwargs):
    destination, source = Path(output_dir).expanduser().resolve(), Path(DEFAULT_RECOVERY_SOURCE).expanduser().resolve()
    engine.require(not destination.is_relative_to(source) and not source.is_relative_to(destination), "Recovery output overlaps frozen v15 source")
    return _base_run(output_dir=output_dir, domains=domains, **kwargs)


engine.METHOD, engine.LAUNCHER = METHOD, LAUNCHER
engine.FrozenInput, engine.request_job, engine.run = FrozenInput, request_job, run
engine.payload_sha256, engine.atomic_write_json = payload_sha256, write_json
main, bootstrap = engine.main, engine.bootstrap


if __name__ == "__main__":
    main()
