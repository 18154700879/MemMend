#!/usr/bin/env python3
"""Web recorded-sort candidates over the frozen, applied Web v13 answer baseline.

Use a new output directory and --controls-per-domain 168 for all 240 questions.
The private v12 engine retains the compatibility filename v12_manifest.json.
The identity records the v13 overlay and its score-cache precedence.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAUNCHER = Path(__file__).name
DEFAULT_OVERLAY = ROOT / "runs/web_v13_fresh_input_required"
OVERLAY_METHOD = "abstention_state_comparison_v13"
SCORE_PRIORITY = ("v13", "v11", "source", "v6", "v5")
EXTENSION_METHOD_FILES = (LAUNCHER, "run_abstention_v13.py", "run_abstention_v12.py",
    "memory_modules/abstention_evidence_v17.py", "memory_modules/abstention_state_index.py",
    "memory_modules/abstention_evidence_v14.py", "memory_modules/abstention_single_state_index.py",
    "memory_modules/abstention_sort_candidates.py", "memory_modules/abstention_sort_candidates_v2.py")

_spec = importlib.util.spec_from_file_location("_abstention_v17_private_wrapper", ROOT / "run_abstention_v13.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen v13 wrapper")
_previous = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _previous
_spec.loader.exec_module(_previous)
engine = _previous.engine

from memory_modules import abstention_evidence_v17 as protocol

METHOD = protocol.METHOD
engine.METHOD, engine.LAUNCHER, engine.protocol = METHOD, LAUNCHER, protocol
engine.DEFAULT_SOURCES = {"web": engine.DEFAULT_SOURCES["web"]}
engine.DEFAULT_BASELINES = {"web": engine.DEFAULT_BASELINES["web"]}
_BaseFrozenInput = engine.FrozenInput
_base_run_phase = _previous._base_run_phase
_base_run = engine.run
_write_jsonl = engine.atomic_write_jsonl
_write_json = engine.atomic_write_json
_payload_sha256 = engine.payload_sha256


def same_judge(binding, args):
    signature = engine.judge_signature(args)
    saved = engine.saved_judge_signature(binding["reader_settings"])
    return (saved == {key: signature[key] for key in saved}
            and binding["evaluator_base_url_sha256"] == engine.payload_sha256(args.evaluator_base_url))


class FrozenInput(_BaseFrozenInput):
    def __init__(self, domain, source, baseline, stack, counts, controls):
        engine.require(domain == "web", "Web v17 only supports Web")
        super().__init__(domain, source, baseline, stack, counts, controls)
        self.v11_predictions = self.predictions
        self.overlay_root = Path(DEFAULT_OVERLAY).expanduser().resolve()
        engine.require(all(not self.overlay_root.is_relative_to(path) and not path.is_relative_to(self.overlay_root)
                           for path in (self.source, self.baseline)), "v13 overlay overlaps source/v11 inputs")
        lock_path = self.overlay_root.parent / (self.overlay_root.name + ".lock")
        if lock_path.exists():
            import fcntl
            engine.require(lock_path.is_file() and not lock_path.is_symlink(), "Invalid v13 overlay lock")
            lock = stack.enter_context(lock_path.open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        manifest_path = self.overlay_root / "v12_manifest.json"
        manifest = engine.read_json(manifest_path)
        identity = manifest["identity"]
        engine.require(manifest.get("outcome") == "complete" and identity.get("method") == OVERLAY_METHOD
            and engine.payload_sha256(identity) == manifest["fingerprint"]
            and identity.get("domains") == ["web"], "Invalid completed Web v13 overlay identity")
        invocations = manifest.get("invocations")
        engine.require(isinstance(invocations, list) and bool(invocations)
            and invocations[-1].get("outcome") == "complete" and bool(invocations[-1].get("completed_at_utc"))
            and bool(manifest.get("completed_at_utc")), "v13 overlay has no completed invocation")
        engine.require(identity.get("prediction_policy") == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic",
                       "v13 overlay is not an abstention-only applied baseline")
        self.overlay_files = engine.tree_hashes(self.overlay_root)
        engine.require({name: digest for name, digest in self.overlay_files.items() if name != "v12_manifest.json"}
                       == manifest["output_files"], "v13 overlay output inventory/hash mismatch")
        binding = identity["inputs"]["web"]
        self.overlay_binding, self.overlay_fingerprint = binding, manifest["fingerprint"]
        engine.require(binding["source_files"] == self.source_files and binding["v11_fingerprint"] == self.full["fingerprint"]
            and binding["v11_files_sha256"] == {str(path.relative_to(self.baseline)): digest for path, digest in self.bound.items()}
            and Path(binding["source_run"]).resolve() == self.source and Path(binding["v11_run"]).resolve() == self.baseline,
            "v13 overlay source/v11 binding mismatch")
        required_overlay_methods = {"run_abstention_v12.py", "run_abstention_v13.py",
            "memory_modules/abstention_evidence_v12.py", "memory_modules/abstention_evidence_v13.py",
            "memory_modules/abstention_state_index.py"}
        methods = identity["method_sha256"]
        engine.require(required_overlay_methods.issubset(methods), "Incomplete v13 overlay method dependencies")
        engine.require(all(not Path(name).is_absolute() and ".." not in Path(name).parts
                           and engine.file_sha256(ROOT / name) == digest for name, digest in methods.items()),
                       "Frozen v13 overlay method changed")
        engine.require(all(methods.get(name) == digest for name, digest in self.method_hashes.items()),
                       "v13 overlay inherited method binding mismatch")
        predictions = engine.indexed(self.overlay_root / "predictions.jsonl")
        combined = engine.indexed(self.overlay_root / "candidate_results.jsonl")
        engine.require(set(predictions) == set(combined) == set(self.records) == set(binding["selected"]),
                       "v13 overlay must contain the complete Web cohort")
        self.overlay_scores = {}
        expected_score_paths = set()
        for qid, row in combined.items():
            original, prediction = self.v11_predictions[qid], predictions[qid]
            absolute = self.prompts[qid].get("is_abstention_problem") is True
            group = "abstention" if absolute else "normal_control"
            engine.require(row.get("domain") == prediction.get("domain") == "web"
                and row.get("selected") is True and prediction.get("selected") is True
                and row.get("group") == binding["selected"][qid] == group,
                "v13 overlay cohort metadata mismatch")
            engine.require((row["baseline_answer"], row["baseline_score"]) == (original["answer"], original["score_bool"]),
                           "v13 overlay does not start from the frozen v11 answer")
            engine.require(all(type(row[name]) is bool for name in ("baseline_score", "generation_score", "final_score", "applied_score")),
                           "v13 overlay contains an incomplete grade")
            for kind in ("generation", "final"):
                answer, score = row[kind + "_answer"], row[kind + "_score"]
                engine.require(isinstance(answer, str), "Invalid v13 answer")
                if answer == original["answer"]:
                    engine.require(score == original["score_bool"], "Unchanged v13 answer has a changed grade")
                    continue
                output_hash = engine.payload_sha256("\\boxed{" + answer + "}")
                relative = "score_checkpoints/web/" + qid + "/" + output_hash + ".json"
                expected_score_paths.add(relative)
                engine.require(relative in self.overlay_files, "Missing bound v13 score checkpoint")
                score_path = self.overlay_root / relative
                cached = engine.read_json(score_path)
                engine.require(cached.get("run_fingerprint") == manifest["fingerprint"] and cached.get("domain") == "web"
                    and cached.get("question_id") == qid and cached.get("output_sha256") == output_hash
                    and type(cached.get("score_bool")) is bool and cached["score_bool"] == score,
                    "v13 answer/score checkpoint binding mismatch")
                if same_judge(binding, self.args):
                    engine.require(cached.get("judge_sha256") == engine.payload_sha256(engine.judge_signature(self.args)),
                                   "v13 score evaluator binding mismatch")
                previous = self.overlay_scores.get((qid, answer))
                engine.require(previous is None or previous[0] == score, "Conflicting v13 grades for the same exact answer")
                self.overlay_scores[qid, answer] = score, score_path, self.overlay_files[relative], cached["judge_sha256"]
            applied = (row["final_answer"], row["final_score"]) if absolute else (original["answer"], original["score_bool"])
            scope = "abstention" if absolute else "retained_v11_normal"
            engine.require((row["applied_answer"], row["applied_score"]) == applied
                and type(prediction.get("score_bool")) is bool and (prediction.get("answer"), prediction["score_bool"]) == applied
                and row.get("application_scope") == prediction.get("application_scope") == scope,
                "v13 overlay prediction violates its abstention-only application")
        engine.require({name for name in self.overlay_files if name.startswith("score_checkpoints/") and name.endswith(".json")}
                       == expected_score_paths, "Unexpected v13 score checkpoint inventory")
        metrics = engine.read_json(self.overlay_root / "aggregated_metrics.json")
        engine.require(metrics["method"] == OVERLAY_METHOD and metrics["run_fingerprint"] == manifest["fingerprint"]
                       and metrics["selected_total"] == len(combined), "v13 overlay metrics identity mismatch")
        ordered = [combined[qid] for qid in self.records]
        full_rows = [row if row["group"] == "abstention" else {**row,
            "generation_score": row["baseline_score"], "final_score": row["baseline_score"]} for row in ordered]
        expected_cohorts = {group: {kind: engine.paired(values, kind) for kind in ("generation", "final")}
            for group, values in {"full": full_rows, "abs_only_full_set": full_rows, "selected": ordered,
                "abstention": [r for r in ordered if r["group"] == "abstention"],
                "normal_controls": [r for r in ordered if r["group"] == "normal_control"]}.items()}
        engine.require(metrics["cohorts"] == {"web": expected_cohorts}, "v13 overlay score arithmetic mismatch")
        self.predictions = predictions
        self.jobs = {qid: protocol.build_generation_job(self.records[qid], self.prompts[qid], predictions[qid]["answer"],
                                                       domain=domain) for qid in self.selected}
        self.method_hashes.update(methods)
        additional = {name: engine.file_sha256(ROOT / name) for name in EXTENSION_METHOD_FILES}
        self.method_hashes.update(additional)
        self.identity["extension_method_sha256"] = additional
        self.identity["generation_inputs"] = {qid: job["input_sha256"] for qid, job in self.jobs.items()}
        self.identity["current_baseline"] = {"method": OVERLAY_METHOD, "run_dir": str(self.overlay_root),
            "run_fingerprint": self.overlay_fingerprint, "files_sha256": dict(self.overlay_files),
            "score_reuse_priority": list(SCORE_PRIORITY), "count": len(predictions),
            "correct": sum(row["score_bool"] for row in predictions.values()),
            "abstention_count": sum(self.prompts[qid].get("is_abstention_problem") is True for qid in predictions),
            "abstention_correct": sum(row["score_bool"] for qid, row in predictions.items()
                if self.prompts[qid].get("is_abstention_problem") is True)}
        self.verify()

    def verify(self):
        super().verify()
        if hasattr(self, "overlay_files"):
            engine.require(engine.tree_hashes(self.overlay_root) == self.overlay_files, "Frozen v13 overlay changed")

    def exact_score(self, qid, answer):
        if same_judge(self.overlay_binding, self.args):
            current = self.predictions[qid]
            if answer == current["answer"]:
                path = self.overlay_root / "predictions.jsonl"
                return current["score_bool"], "v13", path, self.overlay_files["predictions.jsonl"]
            cached = self.overlay_scores.get((qid, answer))
            if cached and cached[3] == engine.payload_sha256(engine.judge_signature(self.args)):
                return cached[0], "v13", cached[1], cached[2]
        # The inherited implementation labels its prediction cache as v11.
        # Give it a separate view with genuine v11 answers, never this overlay.
        previous = copy.copy(self)
        previous.predictions = self.v11_predictions
        return _BaseFrozenInput.exact_score(previous, qid, answer)


async def run_phase(phase, inputs, jobs, destination, fingerprint):
    results = await _base_run_phase(phase, inputs, jobs, destination, fingerprint)
    if phase == "generation":
        engine.require(set(results) == set(jobs), "v17 generation results do not match the jobs")
        for key, job in jobs.items():
            job["v17_generation_result"] = {"status": results[key]["status"], "answer": results[key].get("answer")}
    return results


def write_jsonl(path, values):
    if Path(path).name == "candidate_results.jsonl":
        values = [{**row, "baseline_origin": "v13_applied_predictions",
            **{key: "v13_unchanged" for key in ("generation_score_origin", "final_score_origin")
               if row.get(key) == "v11_unchanged"}} for row in values]
    return _write_jsonl(path, values)


def payload_sha256(value):
    if (isinstance(value, dict) and value.get("method") == METHOD
            and isinstance(value.get("inputs"), dict) and isinstance(value.get("runtime"), dict)):
        # The identity is created by the inherited runner. Apply v17 metadata
        # before its first hash; repeated validation is byte-for-byte stable.
        value["cache_priority"] = list(SCORE_PRIORITY)
        value["current_baseline"] = "completed_v13_abs_only"
        value["verification_policy"] = copy.deepcopy(protocol.VERIFICATION_POLICY)
    return _payload_sha256(value)


def write_json(path, value):
    if Path(path).name == "aggregated_metrics.json" and value.get("method") == METHOD:
        value["generation_policy"] = "program_sort_candidate_no_model_call; complete_component_and_all_original_images_selection"
        value["selection_evidence_policy"] = "complete_recorded_sort_components_all_original_tasks_all_original_images; outside_component_AX_text_omitted"
        value["verification_policy"] = copy.deepcopy(protocol.VERIFICATION_POLICY)
        value["current_baseline"] = "completed_v13_abs_only"
        value["score_reuse_priority"] = list(SCORE_PRIORITY)
        value["notes"] = [note.replace("frozen v11 baseline", "completed v13 applied baseline")
            .replace("apply v12 only", "apply v17 only")
            .replace("normal controls retain v11", "normal controls retain their applied v13 baseline")
            .replace("priority is v11, original source, v6, v5", "priority is v13, v11, original source, v6, v5")
            for note in value.get("notes", [])]
    return _write_json(path, value)


def run(*, output_dir, domains=("web",), **kwargs):
    engine.require(tuple(domains) == ("web",), "Web v17 only supports Web")
    destination, overlay = Path(output_dir).expanduser().resolve(), Path(DEFAULT_OVERLAY).expanduser().resolve()
    engine.require(not destination.is_relative_to(overlay) and not overlay.is_relative_to(destination), "Output overlaps frozen v13 overlay")
    kwargs.setdefault("controls_per_domain", 168)
    engine.require(kwargs["controls_per_domain"] == 168, "Web v17 requires all 168 ordinary diagnostic questions")
    return _base_run(output_dir=output_dir, domains=domains, **kwargs)


_base_request_job = engine.request_job


async def request_job(phase, context, job, destination, fingerprint, clients):
    if phase != "generation":
        return await _base_request_job(phase, context, job, destination, fingerprint, clients)
    directory = destination / phase / context.domain / job["question_id"]
    path = directory / "result.json"
    engine.require(not list(directory.glob("attempt_*.json")), "Program generation must not contain HTTP attempts")
    expected = {"run_fingerprint": fingerprint, "domain": context.domain, "phase": phase,
        "question_id": job["question_id"], "input_sha256": job["input_sha256"],
        "generation_kind": "deterministic_recorded_sort_candidate", "model_request": False}
    if job["skip_status"]:
        expected.update(status="skipped", answer=None, skip_status=job["skip_status"])
    else:
        proposal = job["program_sort_candidate"]
        engine.require(proposal["status"] == "candidate", "Missing checked program candidate")
        expected.update(status="kept" if proposal["answer"] == job["candidate_final"] else "proposal",
            answer=proposal["answer"], program_proof=proposal["proof"], program_proof_sha256=proposal["proof_sha256"])
    if path.exists():
        saved = engine.read_json(path)
        engine.require(all(saved.get(key) == value for key, value in expected.items()), "Program generation checkpoint differs")
        return saved
    result = {**expected, "timestamp_utc": engine.utc_now_iso()}
    _write_json(path, result)
    return result


engine.FrozenInput, engine.run_phase, engine.run = FrozenInput, run_phase, run
engine.request_job = request_job
engine.atomic_write_jsonl = write_jsonl
engine.atomic_write_json, engine.payload_sha256 = write_json, payload_sha256
main, bootstrap = engine.main, engine.bootstrap


if __name__ == "__main__":
    main()
