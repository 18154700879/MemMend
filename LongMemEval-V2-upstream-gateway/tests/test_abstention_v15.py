"""Offline v13 overlay integrity, score provenance, metadata and v15 resume."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import run_abstention_v13 as frozen


def frozen_state():
    return (frozen.engine.METHOD, frozen.engine.LAUNCHER, frozen.engine.protocol,
            frozen.engine.FrozenInput, frozen.engine.run_phase, frozen.engine.run,
            frozen.engine.atomic_write_json, frozen.engine.atomic_write_jsonl,
            frozen.engine.payload_sha256, dict(frozen.engine.DEFAULT_SOURCES))


FROZEN_STATE = frozen_state()

# v15 imports one pure image helper from the v14 protocol. Its runner and
# completed output must remain independent of the v15 experiment.
import run_abstention_v14 as previous_runner

PREVIOUS_RUNNER_STATE = (previous_runner.engine.METHOD, previous_runner.engine.LAUNCHER,
                         previous_runner.engine.protocol, previous_runner.engine.FrozenInput,
                         previous_runner.engine.run_phase, previous_runner.engine.run)

import run_abstention_v15 as runner


class V15OverlayTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            self.enterContext(patch.object(runner.engine, name, side_effect=AssertionError(name + " forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.v11, self.overlay = self.root / "source", self.root / "v11", self.root / "v13"
        self.enterContext(patch.object(runner, "DEFAULT_OVERLAY", self.overlay))
        self.stack = self.enterContext(ExitStack())
        self.ids = ("abs_gain", "abs_keep", "normal_changed", "normal_keep")
        self.old = {qid: {"question_id": qid, "answer": answer, "score_bool": score}
            for qid, answer, score in zip(self.ids,
                ("v11 wrong", "v11 retained", "v11 normal", "v11 other"), (False, True, True, False))}
        self.prompts = {qid: {"question_id": qid, "is_abstention_problem": qid.startswith("abs")} for qid in self.ids}
        self.records = {qid: {"question_id": qid, "score_bool": row["score_bool"], "is_unknown": False} for qid, row in self.old.items()}
        self.groups = {qid: "abstention" if qid.startswith("abs") else "normal_control" for qid in self.ids}
        saved = {"domain": "enterprise", "model": "fixture_reader", "base_url": "https://gateway.test/v1",
            "evaluator_model": "fixture_judge", "evaluator_base_url": "https://judge.test/v1", "reader_enable_thinking": True,
            "temperature": .6, "top_p": .95, "top_k": 20, "evaluator_timeout_seconds": 450}
        self.args = runner.engine.reader_args(saved, concurrency=8, max_completion_tokens=16384)
        self.args.timeout_seconds = self.args.evaluator_timeout_seconds = 450
        self.write(self.source / "per_question.jsonl", list(self.records.values()), lines=True)
        self.write(self.source / "prompt_rows.jsonl", list(self.prompts.values()), lines=True)
        self.write(self.source / "run_args.json", saved)
        self.source_files = {name: runner.engine.file_sha256(self.source / name)
            for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}
        self.write(self.v11 / "full_manifest.json", {"fingerprint": "fixture-v11"})
        self.write(self.v11 / "predictions.jsonl", list(self.old.values()), lines=True)
        self.bound = {self.v11 / name: runner.engine.file_sha256(self.v11 / name)
                      for name in ("full_manifest.json", "predictions.jsonl")}
        self.methods = {name: runner.engine.file_sha256(runner.ROOT / name) for name in (
            "run_abstention_v12.py", "run_abstention_v13.py", "memory_modules/abstention_evidence_v12.py",
            "memory_modules/abstention_evidence_v13.py", "memory_modules/abstention_state_index.py")}
        self.binding = {"source_run": str(self.source), "source_files": self.source_files,
            "v11_run": str(self.v11), "v11_fingerprint": "fixture-v11",
            "v11_files_sha256": {path.name: sha for path, sha in self.bound.items()}, "selected": self.groups,
            "generation_inputs": {qid: "fixture" for qid in self.ids},
            "reader_settings": {key: value for key, value in vars(self.args).items() if key not in {"base_url", "evaluator_base_url"}},
            "evaluator_base_url_sha256": runner.engine.payload_sha256(self.args.evaluator_base_url)}
        identity = {"method": runner.OVERLAY_METHOD, "domains": ["enterprise"],
            "prediction_policy": "apply_v12_only_to_abstention_keep_normal_controls_diagnostic",
            "inputs": {"enterprise": self.binding}, "method_sha256": self.methods}
        self.fingerprint = runner.engine.payload_sha256(identity)
        self.rows, predictions = [], []
        proposals = {"abs_gain": ("v13 correct", True), "abs_keep": ("v13 rejected", False),
                     "normal_changed": ("v13 diagnostic", False)}
        for qid, old in self.old.items():
            answer, score = proposals.get(qid, (old["answer"], old["score_bool"]))
            final_answer, final_score = (old["answer"], old["score_bool"]) if qid == "abs_keep" else (answer, score)
            absolute = self.groups[qid] == "abstention"
            applied_answer, applied_score = (final_answer, final_score) if absolute else (old["answer"], old["score_bool"])
            scope = "abstention" if absolute else "retained_v11_normal"
            row = {"domain": "enterprise", "question_id": qid, "selected": True, "group": self.groups[qid],
                "baseline_answer": old["answer"], "baseline_score": old["score_bool"],
                "generation_answer": answer, "generation_score": score, "final_answer": final_answer, "final_score": final_score,
                "applied_answer": applied_answer, "applied_score": applied_score, "application_scope": scope}
            self.rows.append(row)
            predictions.append({"domain": "enterprise", "question_id": qid, "answer": applied_answer,
                                "score_bool": applied_score, "selected": True, "application_scope": scope})
            if answer != old["answer"]:
                output_hash = runner.engine.payload_sha256("\\boxed{" + answer + "}")
                self.write(self.overlay / "score_checkpoints/enterprise" / qid / (output_hash + ".json"), {
                    "run_fingerprint": self.fingerprint, "domain": "enterprise", "question_id": qid,
                    "output_sha256": output_hash, "score_bool": score, "origin": "new_judge",
                    "judge_sha256": runner.engine.payload_sha256(runner.engine.judge_signature(self.args))})
        self.write(self.overlay / "candidate_results.jsonl", self.rows, lines=True)
        self.write(self.overlay / "predictions.jsonl", predictions, lines=True)
        full = [row if row["group"] == "abstention" else {**row, "generation_score": row["baseline_score"], "final_score": row["baseline_score"]} for row in self.rows]
        cohorts = {group: {kind: runner.engine.paired(values, kind) for kind in ("generation", "final")}
            for group, values in {"full": full, "abs_only_full_set": full, "selected": self.rows,
                "abstention": self.rows[:2], "normal_controls": self.rows[2:]}.items()}
        self.write(self.overlay / "aggregated_metrics.json", {"method": runner.OVERLAY_METHOD,
            "run_fingerprint": self.fingerprint, "selected_total": 4, "cohorts": {"enterprise": cohorts}})
        self.manifest = {"identity": identity, "fingerprint": self.fingerprint, "outcome": "complete",
            "invocations": [{"outcome": "complete", "completed_at_utc": "2026-09-21T00:00:01+00:00"}],
            "completed_at_utc": "2026-09-21T00:00:01+00:00", "output_files": runner.engine.tree_hashes(self.overlay)}
        self.write(self.overlay / "v12_manifest.json", self.manifest)

    @staticmethod
    def write(path, value, *, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(row) for row in value) + "\n" if lines else json.dumps(value))

    def reseal(self, *, identity=False):
        if identity:
            self.manifest["fingerprint"] = runner.engine.payload_sha256(self.manifest["identity"])
        self.manifest["output_files"] = {name: sha for name, sha in runner.engine.tree_hashes(self.overlay).items() if name != "v12_manifest.json"}
        self.write(self.overlay / "v12_manifest.json", self.manifest)

    def fake_parent(self, context, domain, source, baseline, stack, counts, controls):
        context.domain, context.source, context.baseline = domain, self.source, self.v11
        context.source_files, context.bound = dict(self.source_files), dict(self.bound)
        context.full = {"fingerprint": "fixture-v11"}
        context.method_hashes = dict(self.methods)
        context.predictions, context.records = copy.deepcopy(self.old), copy.deepcopy(self.records)
        context.prompts, context.groups = copy.deepcopy(self.prompts), dict(self.groups)
        context.selected, context.args = list(self.ids), copy.deepcopy(self.args)
        context.identity, context.snapshots = copy.deepcopy(self.binding), {}

    def build(self):
        def parent(context, *args, **kwargs):
            self.fake_parent(context, *args, **kwargs)
        def job(record, prompt, current, *, domain):
            return {"question_id": record["question_id"], "candidate_final": current,
                    "input_sha256": runner.engine.payload_sha256([record["question_id"], current]), "messages": []}
        with patch.object(runner._BaseFrozenInput, "__init__", parent), \
             patch.object(runner.protocol, "build_generation_job", side_effect=job):
            return runner.FrozenInput("enterprise", self.source, self.v11, self.stack, {"total": 4, "abstention": 2}, 2)

    def test_overlay_rebuilds_current_jobs_and_keeps_normal_diagnostics_unapplied(self):
        context = self.build()
        self.assertEqual(context.predictions["abs_gain"]["answer"], "v13 correct")
        self.assertEqual(context.v11_predictions["abs_gain"]["answer"], "v11 wrong")
        self.assertEqual(context.jobs["abs_gain"]["candidate_final"], "v13 correct")
        self.assertEqual(context.predictions["normal_changed"]["answer"], "v11 normal")
        self.assertEqual((context.identity["current_baseline"]["correct"], context.identity["current_baseline"]["abstention_correct"]), (3, 2))
        self.assertEqual(context.identity["generation_inputs"], {qid: job["input_sha256"] for qid, job in context.jobs.items()})
        self.assertEqual(context.identity["current_baseline"]["score_reuse_priority"], list(runner.SCORE_PRIORITY))
        self.assertTrue(set(runner.EXTENSION_METHOD_FILES).issubset(context.method_hashes))
        self.assertEqual(frozen_state(), FROZEN_STATE)

    def test_new_method_dependencies_are_bound_without_v14_output_overlay(self):
        context = self.build()
        dependencies = set(context.identity["extension_method_sha256"])
        self.assertTrue({"run_abstention_v15.py", "memory_modules/abstention_evidence_v15.py",
                         "memory_modules/abstention_single_state_index.py",
                         "memory_modules/abstention_evidence_v14.py"}.issubset(dependencies))
        self.assertNotIn("run_abstention_v14.py", dependencies)
        self.assertEqual(context.overlay_root, self.overlay)
        self.assertEqual(context.identity["current_baseline"]["method"], "abstention_state_comparison_v13")
        self.assertEqual((previous_runner.engine.METHOD, previous_runner.engine.LAUNCHER,
                          previous_runner.engine.protocol, previous_runner.engine.FrozenInput,
                          previous_runner.engine.run_phase, previous_runner.engine.run), PREVIOUS_RUNNER_STATE)
        path = "memory_modules/abstention_single_state_index.py"
        real_digest = runner.engine.file_sha256
        with patch.object(runner.engine, "file_sha256", side_effect=lambda name:
                "changed" if Path(name) == runner.ROOT / path else real_digest(name)):
            with self.assertRaisesRegex(RuntimeError, "Frozen method changed"):
                context.verify()

    def test_incomplete_changed_or_extra_overlay_files_are_rejected(self):
        path = self.overlay / "v12_manifest.json"
        self.manifest["outcome"] = "running"
        self.write(path, self.manifest)
        with self.assertRaisesRegex(RuntimeError, "completed v13 overlay"):
            self.build()
        self.manifest["outcome"] = "complete"
        self.write(path, self.manifest)
        self.write(self.overlay / "unexpected.json", {})
        with self.assertRaisesRegex(RuntimeError, "inventory/hash"):
            self.build()
        (self.overlay / "unexpected.json").unlink()
        (self.overlay / "predictions.jsonl").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "inventory/hash"):
            self.build()

    def test_rehashed_wrong_source_binding_and_normal_application_still_fail(self):
        self.manifest["identity"]["inputs"]["enterprise"]["v11_fingerprint"] = "wrong-parent"
        self.reseal(identity=True)
        with self.assertRaisesRegex(RuntimeError, "source/v11 binding"):
            self.build()
        self.manifest["identity"]["inputs"]["enterprise"]["v11_fingerprint"] = "fixture-v11"
        self.reseal(identity=True)
        predictions = runner.engine.indexed(self.overlay / "predictions.jsonl")
        predictions["normal_changed"].update(answer="v13 diagnostic", score_bool=False)
        self.write(self.overlay / "predictions.jsonl", list(predictions.values()), lines=True)
        self.reseal()
        with self.assertRaisesRegex(RuntimeError, "abstention-only application"):
            self.build()

    def test_overlay_grade_binding_and_post_load_integrity_are_enforced(self):
        path = next((self.overlay / "score_checkpoints/enterprise/abs_gain").glob("*.json"))
        cached = runner.engine.read_json(path)
        cached["output_sha256"] = "wrong-answer"
        self.write(path, cached)
        self.reseal()
        with self.assertRaisesRegex(RuntimeError, "score checkpoint binding"):
            self.build()
        cached["output_sha256"] = path.stem
        self.write(path, cached)
        self.reseal()
        context = self.build()
        self.write(self.overlay / "late-file.json", {})
        with self.assertRaisesRegex(RuntimeError, "overlay changed"):
            context.verify()

    def test_score_reuse_prefers_exact_v13_answer_including_rejected_diagnostics(self):
        context = self.build()
        with patch.object(runner._BaseFrozenInput, "exact_score", side_effect=AssertionError("Unexpected v11 lookup")):
            current = context.exact_score("abs_gain", "v13 correct")
            self.assertEqual(current[:2], (True, "v13"))
            self.assertEqual(current[2], self.overlay / "predictions.jsonl")
            rejected = context.exact_score("abs_keep", "v13 rejected")
            self.assertEqual(rejected[:2], (False, "v13"))
            self.assertIn("score_checkpoints", str(rejected[2]))

    def test_judge_mismatch_and_nonexact_answers_use_a_genuine_v11_view(self):
        context = self.build()
        seen = []
        def prior(view, qid, answer):
            seen.append((view.predictions[qid]["answer"], answer))
            return False, "v11", self.v11 / "predictions.jsonl", self.bound[self.v11 / "predictions.jsonl"]
        with patch.object(runner._BaseFrozenInput, "exact_score", prior):
            context.exact_score("abs_gain", "v13 correct ")
            context.args.evaluator_model = "different_judge"
            context.exact_score("abs_gain", "v13 correct")
        self.assertEqual(seen, [("v11 wrong", "v13 correct "), ("v11 wrong", "v13 correct")])
        self.assertEqual(context.predictions["abs_gain"]["answer"], "v13 correct")

    def test_identity_metadata_rewrite_is_specific_and_idempotent(self):
        value = {"method": runner.METHOD, "inputs": {}, "runtime": {}, "cache_priority": ["v11"]}
        first = runner.payload_sha256(value)
        once = copy.deepcopy(value)
        self.assertEqual(value["cache_priority"], list(runner.SCORE_PRIORITY))
        self.assertEqual(value["current_baseline"], "completed_v13_abs_only")
        self.assertEqual(runner.payload_sha256(value), first)
        self.assertEqual(value, once)
        for other in ({"method": runner.OVERLAY_METHOD, "inputs": {}, "runtime": {}},
                      {"method": runner.METHOD, "inputs": {}}, {"messages": []}, "answer text"):
            before = copy.deepcopy(other)
            self.assertEqual(runner.payload_sha256(other), runner._payload_sha256(other))
            self.assertEqual(other, before)

    def test_new_output_metadata_names_v13_without_changing_answers_or_scores(self):
        row = {"question_id": "q", "baseline_score": True, "generation_answer": "same", "final_answer": "same",
               "generation_score_origin": "v11_unchanged", "final_score_origin": "v11_unchanged"}
        path = self.root / "new-run/candidate_results.jsonl"
        runner.write_jsonl(path, [row])
        saved = json.loads(path.read_text())
        self.assertEqual(saved["baseline_score"], row["baseline_score"])
        self.assertEqual(saved["final_answer"], row["final_answer"])
        self.assertEqual(saved["generation_score_origin"], "v13_unchanged")
        self.assertEqual(row["generation_score_origin"], "v11_unchanged")
        metrics = {"method": runner.METHOD, "notes": ["Against the frozen v11 baseline.",
            "Exact score reuse priority is v11, original source, v6, v5."]}
        runner.write_json(path.parent / "aggregated_metrics.json", metrics)
        self.assertIn("completed v13 applied baseline", metrics["notes"][0])
        self.assertIn("priority is v13, v11", metrics["notes"][1])

    def test_resume_hook_restores_v15_generation_outcome_without_parsing_or_calling_model(self):
        key = "enterprise", "cached"
        job = {"question_id": key[1], "input_sha256": "input", "messages": []}
        saved = {"run_fingerprint": "run", "input_sha256": "input", "question_id": key[1],
                 "domain": key[0], "phase": "generation", "status": "proposal", "answer": "new answer"}
        path = self.root / "fresh/generation/enterprise/cached/result.json"
        self.write(path, saved)
        jobs = {key: copy.deepcopy(job)}
        with patch.object(runner.protocol, "parse_generation", side_effect=AssertionError("Unexpected reparse")), redirect_stdout(io.StringIO()):
            result = asyncio.run(runner.run_phase("generation", {"enterprise": SimpleNamespace(domain="enterprise")}, jobs, self.root / "fresh", "run"))
        self.assertEqual(result[key], saved)
        self.assertEqual(jobs[key]["v15_generation_result"], {"status": "proposal", "answer": "new answer"})
        self.assertNotIn("v13_generation_result", jobs[key])
        self.assertNotIn("v14_generation_result", jobs[key])
        self.assertEqual(jobs[key]["input_sha256"], job["input_sha256"])
        with patch.object(runner, "_base_run_phase", new=AsyncMock(return_value={key: saved})):
            fresh = {key: copy.deepcopy(job)}
            asyncio.run(runner.run_phase("generation", {}, fresh, self.root, "run"))
            self.assertEqual(fresh[key]["v15_generation_result"], jobs[key]["v15_generation_result"])

    def test_domain_overlap_guards_and_bootstrap_use_v15(self):
        with self.assertRaisesRegex(RuntimeError, "only supports Enterprise"):
            runner.run(output_dir=self.root / "out", domains=("web",), dry_run=True)
        with self.assertRaisesRegex(RuntimeError, "overlaps frozen v13"):
            runner.run(output_dir=self.overlay / "nested", dry_run=True)
        keys = self.root / "keys fixture.sh"
        keys.write_text(": # never executed\n")
        argv = ["--output-dir", str(self.root / "new run"), "--controls-per-domain", "155"]
        with patch.dict(runner.engine.os.environ, {"KEYS_FILE": str(keys)}), \
             patch.object(runner.engine.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as launch:
            with self.assertRaises(SystemExit):
                runner.bootstrap(argv)
        command = launch.call_args.args[0]
        self.assertEqual(command[5], sys.executable)
        self.assertEqual(command[6], str(runner.ROOT / "run_abstention_v15.py"))
        self.assertEqual(command[7:], argv)


if __name__ == "__main__":
    unittest.main()
