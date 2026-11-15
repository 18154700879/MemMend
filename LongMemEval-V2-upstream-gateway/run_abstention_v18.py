#!/usr/bin/env python3
"""Blind model proposals over the completed, applied v17 Enterprise baseline.

The private engine keeps v12_manifest.json for compatibility. The inherited
source/v11/v13 chain and the complete v17 run are read-only, hash-bound inputs.
Only abstention changes are applied; all 155 ordinary questions are diagnostics.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAUNCHER = Path(__file__).name
DEFAULT_OVERLAY = ROOT / "runs/abstention_v17_20260922"
OVERLAY_METHOD = "abstention_compact_sort_verification_v17"
SCORE_PRIORITY = ("v17", "v13", "v11", "source", "v6", "v5")
EXTENSION_METHOD_FILES = (LAUNCHER, "run_abstention_v17.py", "memory_modules/abstention_evidence_v18.py")

_spec = importlib.util.spec_from_file_location("_abstention_v18_private_wrapper", ROOT / "run_abstention_v17.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen v17 wrapper")
_previous = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _previous
_spec.loader.exec_module(_previous)
engine = _previous.engine

from memory_modules import abstention_evidence_v18 as protocol

METHOD = protocol.METHOD
_BaseFrozenInput = _previous.FrozenInput
_base_run_phase, _base_run = _previous._base_run_phase, _previous._base_run
_write_jsonl, _write_json = _previous._write_jsonl, _previous._write_json
_payload_sha256 = _previous._payload_sha256
# Restore the actual model path saved before v17 installed its program-only
# generation override. No v17 deterministic request handler is inherited.
request_job = _previous._base_request_job
same_judge = _previous.same_judge


def _check_current_overlay(context, directory):
    """Validate v17 against the independently loaded v13 applied baseline."""
    manifest = engine.read_json(directory / "v12_manifest.json")
    identity = manifest["identity"]
    engine.require(manifest.get("outcome") == "complete" and identity.get("method") == OVERLAY_METHOD
        and _payload_sha256(identity) == manifest["fingerprint"] and identity.get("domains") == ["enterprise"]
        and identity.get("stages") == ["generation", "selection"], "Invalid completed v17 overlay identity")
    invocations = manifest.get("invocations")
    engine.require(isinstance(invocations, list) and invocations and invocations[-1].get("outcome") == "complete"
        and invocations[-1].get("completed_at_utc") and manifest.get("completed_at_utc"),
        "v17 overlay has no completed invocation")
    engine.require(identity.get("prediction_policy") == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic"
        and identity.get("current_baseline") == "completed_v13_abs_only"
        and identity.get("cache_priority") == list(_previous.SCORE_PRIORITY), "v17 overlay baseline/application policy differs")
    files = engine.tree_hashes(directory)
    engine.require({name: sha for name, sha in files.items() if name != "v12_manifest.json"} == manifest["output_files"],
                   "v17 overlay output inventory/hash mismatch")
    binding = identity["inputs"]["enterprise"]
    engine.require(binding["source_files"] == context.source_files
        and binding["v11_fingerprint"] == context.full["fingerprint"]
        and binding["v11_files_sha256"] == {str(path.relative_to(context.baseline)): sha for path, sha in context.bound.items()}
        and Path(binding["source_run"]).resolve() == context.source
        and Path(binding["v11_run"]).resolve() == context.baseline
        and binding["current_baseline"] == context.identity["current_baseline"],
        "v17 overlay source/v11/v13 chain binding mismatch")
    methods = identity["method_sha256"]
    required = {"run_abstention_v17.py", "memory_modules/abstention_evidence_v17.py",
        "memory_modules/abstention_sort_candidates.py", "memory_modules/abstention_sort_candidates_v2.py"}
    engine.require(required.issubset(methods)
        and all(methods.get(name) == sha for name, sha in context.method_hashes.items()),
        "v17 overlay inherited method binding mismatch")
    engine.require(all(not Path(name).is_absolute() and ".." not in Path(name).parts
        and engine.file_sha256(ROOT / name) == sha for name, sha in methods.items()), "Frozen v17 overlay method changed")
    predictions = engine.indexed(directory / "predictions.jsonl")
    combined = engine.indexed(directory / "candidate_results.jsonl")
    engine.require(set(predictions) == set(combined) == set(context.records) == set(binding["selected"])
        and binding["selected"] == context.groups, "v17 overlay must contain the complete Enterprise cohort")
    scores, expected_score_paths = {}, set()
    for qid, row in combined.items():
        current, prediction = context.predictions[qid], predictions[qid]
        absolute = context.prompts[qid].get("is_abstention_problem") is True
        scope = "abstention" if absolute else "retained_v11_normal"
        engine.require(row.get("domain") == prediction.get("domain") == "enterprise"
            and row.get("selected") is True and prediction.get("selected") is True
            and row.get("group") == binding["selected"][qid]
            and row.get("baseline_origin") == "v13_applied_predictions",
            "v17 overlay cohort/baseline metadata mismatch")
        engine.require((row["baseline_answer"], row["baseline_score"]) == (current["answer"], current["score_bool"]),
                       "v17 overlay does not start from applied v13 answers")
        engine.require(all(type(row[name]) is bool for name in ("baseline_score", "generation_score", "final_score", "applied_score")),
                       "v17 overlay contains an incomplete grade")
        for kind in ("generation", "final"):
            answer, score = row[kind + "_answer"], row[kind + "_score"]
            engine.require(isinstance(answer, str), "Invalid v17 answer")
            if answer == current["answer"]:
                engine.require(score == current["score_bool"] and row[kind + "_score_origin"] == "v13_unchanged",
                               "Unchanged v17 answer grade/origin differs")
                continue
            output_hash = _payload_sha256("\\boxed{" + answer + "}")
            relative = "score_checkpoints/enterprise/" + qid + "/" + output_hash + ".json"
            expected_score_paths.add(relative)
            engine.require(relative in files, "Missing bound v17 score checkpoint")
            path = directory / relative
            cached = engine.read_json(path)
            engine.require(cached.get("run_fingerprint") == manifest["fingerprint"] and cached.get("domain") == "enterprise"
                and cached.get("question_id") == qid and cached.get("output_sha256") == output_hash
                and type(cached.get("score_bool")) is bool and cached["score_bool"] == score
                and row[kind + "_score_origin"] == cached.get("origin"), "v17 answer/score checkpoint binding mismatch")
            if same_judge(binding, context.args):
                engine.require(cached.get("judge_sha256") == _payload_sha256(engine.judge_signature(context.args)),
                               "v17 score evaluator binding mismatch")
            cached_before = scores.get((qid, answer))
            engine.require(cached_before is None or cached_before[0] == score, "Conflicting exact v17 scores")
            scores[qid, answer] = score, path, files[relative], cached["judge_sha256"]
        if row["final_answer"] != current["answer"]:
            selected = engine.read_json(directory / "selection/enterprise" / qid / "result.json")
            attempts = [engine.read_json(path) for path in sorted((directory / "selection/enterprise" / qid).glob("attempt_*.json"))]
            terminal = [event for event in attempts if event["status"] != "interrupted"]
            engine.require(row["selection_status"] == selected.get("status") == "selected"
                and selected.get("answer") == row["final_answer"] and selected.get("run_fingerprint") == manifest["fingerprint"]
                and selected.get("domain") == "enterprise" and selected.get("question_id") == qid
                and selected.get("phase") == "selection" and len(terminal) == 1 and terminal[0] == attempts[-1],
                "Applied v17 change lacks a bound selector result")
            event = terminal[0]
            engine.require(event.get("run_fingerprint") == manifest["fingerprint"] and event.get("question_id") == qid
                and event.get("domain") == "enterprise" and event.get("phase") == "selection"
                and event.get("input_sha256") == selected.get("input_sha256") and event.get("status") == "ok"
                and event.get("finish_reason") == "stop" and event.get("transport", {}).get("complete") is True
                and event.get("transport", {}).get("done_marker") is True and bool(event.get("response_raw", "").strip()),
                "Applied v17 change lacks successful selector transport")
        applied = (row["final_answer"], row["final_score"]) if absolute else (current["answer"], current["score_bool"])
        engine.require((row["applied_answer"], row["applied_score"]) == applied
            and type(prediction.get("score_bool")) is bool and (prediction["answer"], prediction["score_bool"]) == applied
            and row.get("application_scope") == prediction.get("application_scope") == scope,
            "v17 overlay violates abstention-only application")
    engine.require({name for name in files if name.startswith("score_checkpoints/") and name.endswith(".json")}
        == expected_score_paths, "Unexpected v17 score checkpoint inventory")
    metrics = engine.read_json(directory / "aggregated_metrics.json")
    ordered = [combined[qid] for qid in context.records]
    full = [row if row["group"] == "abstention" else {**row,
        "generation_score": row["baseline_score"], "final_score": row["baseline_score"]} for row in ordered]
    expected = {group: {kind: engine.paired(values, kind) for kind in ("generation", "final")}
        for group, values in {"full": full, "abs_only_full_set": full, "selected": ordered,
            "abstention": [row for row in ordered if row["group"] == "abstention"],
            "normal_controls": [row for row in ordered if row["group"] == "normal_control"]}.items()}
    engine.require(metrics["method"] == OVERLAY_METHOD and metrics["run_fingerprint"] == manifest["fingerprint"]
        and metrics["selected_total"] == len(ordered) and metrics["cohorts"] == {"enterprise": expected},
        "v17 overlay metrics identity/arithmetic mismatch")
    return manifest, files, predictions, scores


class FrozenInput(_BaseFrozenInput):
    def __init__(self, domain, source, baseline, stack, counts, controls):
        super().__init__(domain, source, baseline, stack, counts, controls)
        engine.require(set(self.selected) == set(self.records), "v18 requires every ordinary question as a diagnostic")
        self.v13_predictions = self.predictions
        self.current_root = Path(DEFAULT_OVERLAY).expanduser().resolve()
        engine.require(all(not self.current_root.is_relative_to(path) and not path.is_relative_to(self.current_root)
            for path in (self.source, self.baseline, self.overlay_root)), "v17 overlay overlaps prior frozen inputs")
        lock_path = self.current_root.parent / (self.current_root.name + ".lock")
        if lock_path.exists():
            import fcntl
            engine.require(lock_path.is_file() and not lock_path.is_symlink(), "Invalid v17 overlay lock")
            lock = stack.enter_context(lock_path.open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        manifest, files, predictions, scores = _check_current_overlay(self, self.current_root)
        self.current_files, self.current_scores = files, scores
        self.current_binding = manifest["identity"]["inputs"]["enterprise"]
        self.current_fingerprint = manifest["fingerprint"]
        self.predictions = predictions
        self.jobs = {qid: protocol.build_generation_job(self.records[qid], self.prompts[qid], predictions[qid]["answer"],
            domain=domain) for qid in self.selected}
        self.method_hashes.update(manifest["identity"]["method_sha256"])
        additional = {name: engine.file_sha256(ROOT / name) for name in EXTENSION_METHOD_FILES}
        self.method_hashes.update(additional)
        self.identity["extension_method_sha256"] = additional
        self.identity["generation_inputs"] = {qid: job["input_sha256"] for qid, job in self.jobs.items()}
        self.identity["prior_v13_baseline"] = copy.deepcopy(self.identity["current_baseline"])
        self.identity["current_baseline"] = {"method": OVERLAY_METHOD, "run_dir": str(self.current_root),
            "run_fingerprint": self.current_fingerprint, "files_sha256": dict(files),
            "score_reuse_priority": list(SCORE_PRIORITY), "count": len(predictions),
            "correct": sum(row["score_bool"] for row in predictions.values()),
            "abstention_count": sum(self.prompts[qid].get("is_abstention_problem") is True for qid in predictions),
            "abstention_correct": sum(row["score_bool"] for qid, row in predictions.items()
                if self.prompts[qid].get("is_abstention_problem") is True)}
        self.verify()

    def verify(self):
        super().verify()
        if hasattr(self, "current_files"):
            engine.require(engine.tree_hashes(self.current_root) == self.current_files, "Frozen v17 overlay changed")

    def exact_score(self, qid, answer):
        if same_judge(self.current_binding, self.args):
            current = self.predictions[qid]
            if answer == current["answer"]:
                return current["score_bool"], "v17", self.current_root / "predictions.jsonl", self.current_files["predictions.jsonl"]
            cached = self.current_scores.get((qid, answer))
            if cached and cached[3] == _payload_sha256(engine.judge_signature(self.args)):
                return cached[0], "v17", cached[1], cached[2]
        previous = copy.copy(self)
        previous.predictions = self.v13_predictions
        return _BaseFrozenInput.exact_score(previous, qid, answer)


async def run_phase(phase, inputs, jobs, destination, fingerprint):
    results = await _base_run_phase(phase, inputs, jobs, destination, fingerprint)
    if phase == "generation":
        engine.require(set(results) == set(jobs), "v18 generation results do not match jobs")
        for key, job in jobs.items():
            job["v18_generation_result"] = {"status": results[key]["status"], "answer": results[key].get("answer")}
    return results


def write_jsonl(path, values):
    if Path(path).name == "candidate_results.jsonl":
        values = [{**row, "baseline_origin": "v17_applied_predictions",
            **{key: "v17_unchanged" for key in ("generation_score_origin", "final_score_origin")
                if row.get(key) == "v11_unchanged"}} for row in values]
    return _write_jsonl(path, values)


def payload_sha256(value):
    if isinstance(value, dict) and value.get("method") == METHOD and isinstance(value.get("inputs"), dict) and isinstance(value.get("runtime"), dict):
        value["cache_priority"] = list(SCORE_PRIORITY)
        value["current_baseline"] = "completed_v17_abs_only"
    return _payload_sha256(value)


def write_json(path, value):
    if Path(path).name == "aggregated_metrics.json" and value.get("method") == METHOD:
        value["current_baseline"] = "completed_v17_abs_only"
        value["generation_policy"] = "blind_model_generation; current_new_only_model_selection"
        value["score_reuse_priority"] = list(SCORE_PRIORITY)
        value["notes"] = [note.replace("frozen v11 baseline", "completed v17 applied baseline")
            .replace("apply v12 only", "apply v18 only")
            .replace("normal controls retain v11", "normal controls retain their applied v17 baseline")
            .replace("priority is v11, original source, v6, v5", "priority is v17, v13, v11, original source, v6, v5")
            for note in value.get("notes", [])]
    return _write_json(path, value)


def run(*, output_dir, domains=("enterprise",), **kwargs):
    engine.require(tuple(domains) == ("enterprise",), "v18 only supports Enterprise")
    kwargs.setdefault("controls_per_domain", 155)
    engine.require(kwargs["controls_per_domain"] == 155, "v18 requires all 155 ordinary diagnostic questions")
    destination = Path(output_dir).expanduser().resolve()
    for overlay in (Path(DEFAULT_OVERLAY).expanduser().resolve(), Path(_previous.DEFAULT_OVERLAY).expanduser().resolve()):
        engine.require(not destination.is_relative_to(overlay) and not overlay.is_relative_to(destination), "Output overlaps frozen overlay")
    return _base_run(output_dir=output_dir, domains=domains, **kwargs)


engine.METHOD, engine.LAUNCHER, engine.protocol = METHOD, LAUNCHER, protocol
engine.FrozenInput, engine.run_phase, engine.run = FrozenInput, run_phase, run
engine.request_job = request_job
engine.atomic_write_jsonl, engine.atomic_write_json, engine.payload_sha256 = write_jsonl, write_json, payload_sha256
bootstrap = engine.bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", choices=("enterprise",), default=["enterprise"])
    parser.add_argument("--controls-per-domain", type=int, choices=(155,), default=155)
    parser.add_argument("--enterprise-source", type=Path, default=engine.DEFAULT_SOURCES["enterprise"])
    parser.add_argument("--enterprise-v11", type=Path, default=engine.DEFAULT_BASELINES["enterprise"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrapped", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.dry_run and not args.bootstrapped:
        bootstrap(sys.argv[1:])
    run(output_dir=args.output_dir, domains=args.domains, controls_per_domain=args.controls_per_domain,
        dry_run=args.dry_run, sources={"enterprise": args.enterprise_source}, baselines={"enterprise": args.enterprise_v11})


if __name__ == "__main__":
    main()
