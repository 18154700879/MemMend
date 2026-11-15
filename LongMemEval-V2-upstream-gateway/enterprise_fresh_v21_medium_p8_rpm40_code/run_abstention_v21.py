#!/usr/bin/env python3
"""Select narrow program candidates over the accepted v17 Enterprise baseline."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAUNCHER = Path(__file__).name
_spec = importlib.util.spec_from_file_location("_abstention_v21_private_wrapper", ROOT / "run_abstention_v20.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing isolated baseline wrapper")
_previous = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _previous
_spec.loader.exec_module(_previous)
engine = _previous.engine

from memory_modules import abstention_evidence_v21 as protocol

METHOD = protocol.METHOD
SCORE_PRIORITY = _previous.SCORE_PRIORITY
_write_json = _previous._write_json
_payload_sha256 = _previous._payload_sha256
EXTENSION_METHOD_FILES = (LAUNCHER, "run_abstention_v20.py", "memory_modules/abstention_evidence_v21.py",
    "memory_modules/abstention_retained_field_candidates_v2.py", "memory_modules/abstention_component_view_v20.py", "memory_modules/abstention_focus_selection_v21.py", "memory_modules/abstention_owned_button_candidates.py",
    "memory_modules/abstention_field_inventory_candidates.py", "memory_modules/abstention_completion_link_candidates.py")
_base_run_phase = _previous._base_run_phase
_model_request_job = _previous._model_request_job


class FrozenInput(_previous.FrozenInput):
    def __init__(self, domain, source, baseline, stack, counts, controls):
        super().__init__(domain, source, baseline, stack, counts, controls)
        self.jobs = {qid: protocol.build_generation_job(self.records[qid], self.prompts[qid],
            self.predictions[qid]["answer"], domain=domain) for qid in self.selected}
        additional = {name: engine.file_sha256(ROOT / name) for name in EXTENSION_METHOD_FILES}
        self.method_hashes.update(additional)
        self.identity["extension_method_sha256"].update(additional)
        self.identity["generation_inputs"] = {qid: job["input_sha256"] for qid, job in self.jobs.items()}
        self.identity["generation_policy"] = "zero_model_program_candidates; focused_component_all_original_images_model_selection"
        self.verify()


async def run_phase(phase, inputs, jobs, destination, fingerprint):
    results = await _base_run_phase(phase, inputs, jobs, destination, fingerprint)
    if phase == "generation":
        engine.require(set(results) == set(jobs), "v21 generation results do not match jobs")
        for key, job in jobs.items():
            job["v21_generation_result"] = {"status": results[key]["status"], "answer": results[key].get("answer")}
    return results


async def request_job(phase, context, job, destination, fingerprint, clients):
    if phase != "generation":
        return await _model_request_job(phase, context, job, destination, fingerprint, clients)
    protocol.validate_program_job(job)
    directory = destination / phase / context.domain / job["question_id"]
    path = directory / "result.json"
    engine.require(not list(directory.glob("attempt_*.json")), "Program generation must not contain HTTP attempts")
    expected = {"run_fingerprint": fingerprint, "domain": context.domain, "phase": phase,
        "question_id": job["question_id"], "input_sha256": job["input_sha256"],
        "generation_kind": "deterministic_structural_witness_candidate", "model_request": False}
    if job["skip_status"]:
        expected.update(status="skipped", answer=None, skip_status=job["skip_status"])
    else:
        candidate = job["program_candidate"]
        engine.require(candidate["status"] == "candidate", "Missing checked structural candidate")
        expected.update(status="kept" if candidate["answer"] == job["candidate_final"] else "proposal",
            answer=candidate["answer"], program_proof=candidate["proof"], program_proof_sha256=candidate["proof_sha256"])
    if path.exists():
        saved = engine.read_json(path)
        engine.require(all(saved.get(key) == value for key, value in expected.items()), "Program generation checkpoint differs")
        return saved
    result = {**expected, "timestamp_utc": engine.utc_now_iso()}
    _write_json(path, result)
    return result


def payload_sha256(value):
    if isinstance(value, dict) and value.get("method") == METHOD and isinstance(value.get("inputs"), dict) and isinstance(value.get("runtime"), dict):
        value["cache_priority"] = list(SCORE_PRIORITY)
        value["current_baseline"] = "completed_v17_abs_only"
    return _payload_sha256(value)


def write_json(path, value):
    if Path(path).name == "aggregated_metrics.json" and value.get("method") == METHOD:
        value["current_baseline"] = "completed_v17_abs_only"
        value["generation_policy"] = "zero_model_program_candidates; focused_component_all_original_images_model_selection"
        value["score_reuse_priority"] = list(SCORE_PRIORITY)
        value["notes"] = [note.replace("frozen v11 baseline", "completed v17 applied baseline")
            .replace("apply v12 only", "apply v21 only")
            .replace("normal controls retain v11", "normal controls retain their applied v17 baseline")
            .replace("priority is v11, original source, v6, v5", "priority is v17, v13, v11, original source, v6, v5")
            for note in value.get("notes", [])]
    return _write_json(path, value)


engine.METHOD, engine.LAUNCHER, engine.protocol = METHOD, LAUNCHER, protocol
engine.FrozenInput, engine.run_phase, engine.request_job = FrozenInput, run_phase, request_job
engine.payload_sha256, engine.atomic_write_json = payload_sha256, write_json
# The inherited baseline/apply wrapper loads accepted v17, never v18/v19/v20 results.
run, main, bootstrap = _previous.run, _previous.main, _previous.bootstrap


if __name__ == "__main__":
    main()
