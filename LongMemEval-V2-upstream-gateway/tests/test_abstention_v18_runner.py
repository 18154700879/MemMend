"""Offline v17-overlay, score-priority and model-path contracts for v18."""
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

import run_abstention_v13 as frozen_v13
import run_abstention_v17 as frozen_v17


def state(module):
    engine = module.engine
    return (engine, engine.METHOD, engine.LAUNCHER, engine.protocol, engine.FrozenInput,
        engine.run, engine.run_phase, engine.request_job, engine.atomic_write_json,
        engine.atomic_write_jsonl, engine.payload_sha256, dict(engine.DEFAULT_SOURCES))


V13_STATE, V17_STATE = state(frozen_v13), state(frozen_v17)
import run_abstention_v18 as runner


class V18RunnerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            self.enterContext(patch.object(runner.engine, name, side_effect=AssertionError(name + " forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.v11, self.v13, self.overlay = [self.root / name for name in ("source", "v11", "v13", "v17")]
        self.enterContext(patch.object(runner, "DEFAULT_OVERLAY", self.overlay))
        self.stack = self.enterContext(ExitStack())
        self.ids = ("abs_gain", "abs_keep", "normal_changed", "normal_keep")
        self.current = {qid: {"question_id": qid, "answer": answer, "score_bool": score}
            for qid, answer, score in zip(self.ids,
                ("v13 wrong", "v13 retained", "v13 normal", "v13 other"), (False, True, True, False))}
        self.prompts = {qid: {"question_id": qid, "is_abstention_problem": qid.startswith("abs")} for qid in self.ids}
        self.records = {qid: {"question_id": qid, "score_bool": row["score_bool"], "is_unknown": False,
            "response_raw": "source " + qid, "response_parsed_boxed": "source " + qid} for qid, row in self.current.items()}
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
        self.write(self.v11 / "predictions.jsonl", list(self.current.values()), lines=True)
        self.bound = {self.v11 / name: runner.engine.file_sha256(self.v11 / name)
            for name in ("full_manifest.json", "predictions.jsonl")}
        self.write(self.v13 / "predictions.jsonl", list(self.current.values()), lines=True)
        self.v13_files = runner.engine.tree_hashes(self.v13)
        self.v13_receipt = {"method": "abstention_state_comparison_v13", "run_dir": str(self.v13),
            "run_fingerprint": "fixture-v13", "files_sha256": self.v13_files,
            "score_reuse_priority": ["v13", "v11", "source", "v6", "v5"], "count": 4, "correct": 2,
            "abstention_count": 2, "abstention_correct": 1}
        self.methods = {name: runner.engine.file_sha256(runner.ROOT / name) for name in (
            "run_abstention_v12.py", "run_abstention_v13.py", "run_abstention_v17.py",
            "memory_modules/abstention_evidence_v12.py", "memory_modules/abstention_evidence_v13.py",
            "memory_modules/abstention_evidence_v17.py", "memory_modules/abstention_sort_candidates.py",
            "memory_modules/abstention_sort_candidates_v2.py", "memory_modules/abstention_state_index.py")}
        self.binding = {"source_run": str(self.source), "source_files": self.source_files,
            "v11_run": str(self.v11), "v11_fingerprint": "fixture-v11",
            "v11_files_sha256": {path.name: sha for path, sha in self.bound.items()}, "selected": self.groups,
            "generation_inputs": {qid: "fixture" for qid in self.ids}, "current_baseline": self.v13_receipt,
            "reader_settings": {key: value for key, value in vars(self.args).items() if key not in {"base_url", "evaluator_base_url"}},
            "evaluator_base_url_sha256": runner.engine.payload_sha256(self.args.evaluator_base_url)}
        self.parent_binding = copy.deepcopy(self.binding)
        identity = {"method": runner.OVERLAY_METHOD, "domains": ["enterprise"], "stages": ["generation", "selection"],
            "prediction_policy": "apply_v12_only_to_abstention_keep_normal_controls_diagnostic",
            "current_baseline": "completed_v13_abs_only", "cache_priority": list(runner._previous.SCORE_PRIORITY),
            "inputs": {"enterprise": self.binding}, "method_sha256": self.methods}
        self.fingerprint = runner.engine.payload_sha256(identity)
        self.rows, predictions = [], []
        proposals = {"abs_gain": ("v17 correct", True), "abs_keep": ("v17 rejected", False),
            "normal_changed": ("v17 diagnostic", False)}
        for qid, current in self.current.items():
            answer, score = proposals.get(qid, (current["answer"], current["score_bool"]))
            final, final_score = (current["answer"], current["score_bool"]) if qid == "abs_keep" else (answer, score)
            absolute = self.groups[qid] == "abstention"
            applied, applied_score = (final, final_score) if absolute else (current["answer"], current["score_bool"])
            scope = "abstention" if absolute else "retained_v11_normal"
            row = {"domain": "enterprise", "question_id": qid, "selected": True, "group": self.groups[qid],
                "baseline_origin": "v13_applied_predictions", "baseline_answer": current["answer"], "baseline_score": current["score_bool"],
                "generation_answer": answer, "generation_score": score, "final_answer": final, "final_score": final_score,
                "generation_score_origin": "new_judge" if answer != current["answer"] else "v13_unchanged",
                "final_score_origin": "new_judge" if final != current["answer"] else "v13_unchanged",
                "selection_status": "selected" if final != current["answer"] else "kept",
                "applied_answer": applied, "applied_score": applied_score, "application_scope": scope}
            self.rows.append(row)
            predictions.append({"domain": "enterprise", "question_id": qid, "answer": applied, "score_bool": applied_score,
                "selected": True, "application_scope": scope})
            if answer != current["answer"]:
                output_hash = runner.engine.payload_sha256("\\boxed{" + answer + "}")
                self.write(self.overlay / "score_checkpoints/enterprise" / qid / (output_hash + ".json"), {
                    "run_fingerprint": self.fingerprint, "domain": "enterprise", "question_id": qid,
                    "output_sha256": output_hash, "score_bool": score, "origin": "new_judge",
                    "judge_sha256": runner.engine.payload_sha256(runner.engine.judge_signature(self.args))})
            if final != current["answer"]:
                base = {"run_fingerprint": self.fingerprint, "domain": "enterprise", "question_id": qid,
                    "phase": "selection", "input_sha256": "selector-" + qid}
                self.write(self.overlay / "selection/enterprise" / qid / "result.json", {
                    **base, "status": "selected", "answer": final})
                self.write(self.overlay / "selection/enterprise" / qid / "attempt_000001.json", {
                    **base, "status": "ok", "finish_reason": "stop", "response_raw": "\\boxed{ANSWER_1}",
                    "transport": {"complete": True, "done_marker": True}})
        self.write(self.overlay / "candidate_results.jsonl", self.rows, lines=True)
        self.write(self.overlay / "predictions.jsonl", predictions, lines=True)
        full = [row if row["group"] == "abstention" else {**row, "generation_score": row["baseline_score"], "final_score": row["baseline_score"]} for row in self.rows]
        cohorts = {group: {kind: runner.engine.paired(values, kind) for kind in ("generation", "final")}
            for group, values in {"full": full, "abs_only_full_set": full, "selected": self.rows,
                "abstention": self.rows[:2], "normal_controls": self.rows[2:]}.items()}
        self.write(self.overlay / "aggregated_metrics.json", {"method": runner.OVERLAY_METHOD,
            "run_fingerprint": self.fingerprint, "selected_total": 4, "cohorts": {"enterprise": cohorts}})
        self.manifest = {"identity": identity, "fingerprint": self.fingerprint, "outcome": "complete",
            "invocations": [{"outcome": "complete", "completed_at_utc": "2026-09-22T00:00:01+00:00"}],
            "completed_at_utc": "2026-09-22T00:00:01+00:00", "output_files": runner.engine.tree_hashes(self.overlay)}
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
        context.full, context.method_hashes = {"fingerprint": "fixture-v11"}, dict(self.methods)
        context.predictions, context.records = copy.deepcopy(self.current), copy.deepcopy(self.records)
        context.prompts, context.groups = copy.deepcopy(self.prompts), dict(self.groups)
        context.selected, context.args = list(self.ids), copy.deepcopy(self.args)
        context.identity, context.snapshots = copy.deepcopy(self.parent_binding), {}
        context.overlay_root, context.overlay_files = self.v13, dict(self.v13_files)
        context.v11_predictions = {qid: {**row, "answer": "v11 " + qid} for qid, row in self.current.items()}

    @staticmethod
    def job(record, prompt, current, *, domain):
        return {"question_id": record["question_id"], "candidate_final": current, "domain": domain,
            "input_sha256": runner.engine.payload_sha256([record["question_id"], current]),
            "messages": [{"role": "user", "content": "blind saved evidence"}], "skip_status": None}

    def build(self):
        def parent(context, *args, **kwargs):
            self.fake_parent(context, *args, **kwargs)
        with patch.object(runner._BaseFrozenInput, "__init__", parent), \
             patch.object(runner.protocol, "build_generation_job", side_effect=self.job):
            return runner.FrozenInput("enterprise", self.source, self.v11, self.stack, {"total": 4, "abstention": 2}, 2)

    def test_v17_applied_answers_are_the_only_current_baseline(self):
        context = self.build()
        self.assertEqual(context.predictions["abs_gain"]["answer"], "v17 correct")
        self.assertEqual(context.v13_predictions["abs_gain"]["answer"], "v13 wrong")
        self.assertEqual(context.jobs["abs_gain"]["candidate_final"], "v17 correct")
        self.assertEqual(context.predictions["normal_changed"]["answer"], "v13 normal")
        self.assertEqual(context.current_root, self.overlay)
        self.assertEqual(context.overlay_root, self.v13)
        self.assertEqual(context.identity["current_baseline"]["method"], runner.OVERLAY_METHOD)
        self.assertEqual(context.identity["current_baseline"]["score_reuse_priority"], list(runner.SCORE_PRIORITY))
        self.assertEqual(context.identity["prior_v13_baseline"], self.v13_receipt)
        self.assertEqual((context.identity["current_baseline"]["correct"], context.identity["current_baseline"]["abstention_correct"]), (3, 2))
        self.assertEqual(context.identity["generation_inputs"], {qid: job["input_sha256"] for qid, job in context.jobs.items()})

    def test_old_engines_and_new_method_dependencies_are_isolated(self):
        context = self.build()
        self.assertEqual(state(frozen_v13), V13_STATE)
        self.assertEqual(state(frozen_v17), V17_STATE)
        self.assertIsNot(runner.engine, frozen_v17.engine)
        self.assertIs(runner.engine.request_job, runner._previous._base_request_job)
        self.assertIsNot(runner.engine.request_job, runner._previous.request_job)
        self.assertTrue(set(runner.EXTENSION_METHOD_FILES).issubset(context.method_hashes))
        self.assertIn("run_abstention_v17.py", context.method_hashes)
        self.assertNotIn("run_abstention_v15_recovery.py", context.method_hashes)

    def test_incomplete_or_changed_overlay_files_fail_before_use(self):
        self.manifest["outcome"] = "running"
        self.write(self.overlay / "v12_manifest.json", self.manifest)
        with self.assertRaisesRegex(RuntimeError, "completed v17 overlay"):
            self.build()
        self.manifest["outcome"] = "complete"
        self.write(self.overlay / "v12_manifest.json", self.manifest)
        self.write(self.overlay / "unexpected.json", {})
        with self.assertRaisesRegex(RuntimeError, "inventory/hash"):
            self.build()

    def test_rehashed_wrong_v13_chain_is_rejected(self):
        self.manifest["identity"]["inputs"]["enterprise"]["current_baseline"]["run_fingerprint"] = "wrong-v13"
        self.reseal(identity=True)
        with self.assertRaisesRegex(RuntimeError, "source/v11/v13 chain"):
            self.build()

    def test_ordinary_diagnostic_answer_cannot_become_current(self):
        values = runner.engine.indexed(self.overlay / "predictions.jsonl")
        values["normal_changed"].update(answer="v17 diagnostic", score_bool=False)
        self.write(self.overlay / "predictions.jsonl", list(values.values()), lines=True)
        self.reseal()
        with self.assertRaisesRegex(RuntimeError, "abstention-only application"):
            self.build()

    def test_changed_v17_answer_requires_successful_selection(self):
        path = self.overlay / "selection/enterprise/abs_gain/attempt_000001.json"
        event = runner.engine.read_json(path)
        event.update(status="output_token_limit", finish_reason="length")
        event["transport"]["complete"] = False
        self.write(path, event)
        self.reseal()
        with self.assertRaisesRegex(RuntimeError, "successful selector transport"):
            self.build()

    def test_score_binding_and_post_load_hashes_are_checked(self):
        path = next((self.overlay / "score_checkpoints/enterprise/abs_gain").glob("*.json"))
        saved = runner.engine.read_json(path)
        self.write(path, {**saved, "output_sha256": "other-answer"})
        self.reseal()
        with self.assertRaisesRegex(RuntimeError, "score checkpoint binding"):
            self.build()
        self.write(path, saved)
        self.reseal()
        context = self.build()
        self.write(self.overlay / "late.json", {})
        with self.assertRaisesRegex(RuntimeError, "Frozen v17 overlay changed"):
            context.verify()

    def test_v17_score_priority_includes_rejected_exact_answers(self):
        context = self.build()
        with patch.object(runner._BaseFrozenInput, "exact_score", side_effect=AssertionError("Unexpected v13 lookup")):
            current = context.exact_score("abs_gain", "v17 correct")
            self.assertEqual(current[:2], (True, "v17"))
            self.assertEqual(current[2], self.overlay / "predictions.jsonl")
            rejected = context.exact_score("abs_keep", "v17 rejected")
            self.assertEqual(rejected[:2], (False, "v17"))
            self.assertIn("score_checkpoints", str(rejected[2]))

    def test_nonexact_or_different_judge_falls_back_to_a_genuine_v13_view(self):
        context = self.build()
        seen = []
        def previous(view, qid, answer):
            seen.append((view.predictions[qid]["answer"], answer))
            return None
        with patch.object(runner._BaseFrozenInput, "exact_score", previous):
            self.assertIsNone(context.exact_score("abs_gain", "v17 correct "))
            context.args.evaluator_model = "different_judge"
            self.assertIsNone(context.exact_score("abs_gain", "v17 correct"))
        self.assertEqual(seen, [("v13 wrong", "v17 correct "), ("v13 wrong", "v17 correct")])
        self.assertEqual(context.predictions["abs_gain"]["answer"], "v17 correct")

    def test_metadata_is_v18_specific_idempotent_and_names_v17(self):
        value = {"method": runner.METHOD, "inputs": {}, "runtime": {}}
        first = runner.payload_sha256(value)
        expected = copy.deepcopy(value)
        self.assertEqual(value["current_baseline"], "completed_v17_abs_only")
        self.assertEqual(value["cache_priority"], list(runner.SCORE_PRIORITY))
        self.assertEqual(runner.payload_sha256(value), first)
        self.assertEqual(value, expected)
        old_identity = {"method": runner.OVERLAY_METHOD, "inputs": {}, "runtime": {}}
        old_copy = copy.deepcopy(old_identity)
        runner.payload_sha256(old_identity)
        self.assertEqual(old_identity, old_copy)
        path = self.root / "new/candidate_results.jsonl"
        row = {"question_id": "q", "final_answer": "unchanged", "final_score_origin": "v11_unchanged"}
        runner.write_jsonl(path, [row])
        written = json.loads(path.read_text())
        self.assertEqual(written["baseline_origin"], "v17_applied_predictions")
        self.assertEqual(written["final_score_origin"], "v17_unchanged")
        self.assertEqual(written["final_answer"], row["final_answer"])

    def test_actual_generation_uses_model_transport_and_resumes_without_another_call(self):
        context = SimpleNamespace(domain="enterprise", args=self.args)
        job = self.job(self.records["abs_gain"], self.prompts["abs_gain"], "v17 correct", domain="enterprise")
        diagnostics = {"status": "complete", "complete": True, "done_marker": True,
            "finish_reason": "stop", "http_status": 200, "content_chars": 18,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        with patch.object(runner.engine.transport, "probe_one", new=AsyncMock(return_value=(diagnostics, "\\boxed{new answer}"))) as transport, \
             patch.object(runner.engine, "load_credentials", return_value=("fixture",)), \
             patch.object(runner.protocol, "parse_generation", return_value={"status": "proposal", "answer": "new answer"}) as parser:
            first = asyncio.run(runner.request_job("generation", context, job, self.root / "model", "run", {"enterprise": (None, object())}))
            second = asyncio.run(runner.request_job("generation", context, job, self.root / "model", "run", {}))
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "proposal")
        transport.assert_awaited_once()
        parser.assert_called_once()
        path = self.root / "model/generation/enterprise/abs_gain/attempt_000001.json"
        event = runner.engine.read_json(path)
        self.assertEqual(event["status"], "ok")
        self.assertTrue(event["request_parameters"]["stream"])
        self.assertTrue(event["request_parameters"]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(event["request_parameters"]["max_tokens"], 16384)
        self.assertNotIn("model_request", first)

    def test_fresh_and_cached_phase_outcomes_populate_only_v18_selector_binding(self):
        key = "enterprise", "cached"
        original = {"question_id": key[1], "input_sha256": "input", "messages": []}
        saved = {"run_fingerprint": "run", "input_sha256": "input", "question_id": key[1],
            "domain": key[0], "phase": "generation", "status": "proposal", "answer": "new"}
        self.write(self.root / "cached/generation/enterprise/cached/result.json", saved)
        jobs = {key: copy.deepcopy(original)}
        with redirect_stdout(io.StringIO()):
            result = asyncio.run(runner.run_phase("generation", {"enterprise": SimpleNamespace(domain="enterprise")}, jobs, self.root / "cached", "run"))
        self.assertEqual(result[key], saved)
        self.assertEqual(jobs[key]["v18_generation_result"], {"status": "proposal", "answer": "new"})
        self.assertFalse({"v13_generation_result", "v17_generation_result"} & set(jobs[key]))
        with patch.object(runner, "_base_run_phase", new=AsyncMock(return_value={key: saved})):
            fresh = {key: copy.deepcopy(original)}
            asyncio.run(runner.run_phase("generation", {}, fresh, self.root, "run"))
        self.assertEqual(fresh[key]["v18_generation_result"], jobs[key]["v18_generation_result"])

    def test_full_runner_never_applies_normal_diagnostic_selection(self):
        context = self.build()
        context.frozen_answers = {"v5": {}, "v6": {}}
        context.verify = lambda: None
        phases = []
        async def request(phase, ctx, job, destination, fingerprint, clients):
            phases.append(phase)
            return {"status": "proposal" if phase == "generation" else "selected", "answer": "v18 new " + job["question_id"]}
        def select(job, answers, current, *, domain):
            return {**job, "gate_answers": {"ANSWER_1": current, "ANSWER_2": job["v18_generation_result"]["answer"]}}
        with patch.object(runner.engine, "FrozenInput", return_value=context), \
             patch.object(runner.engine, "request_job", side_effect=request), \
             patch.object(runner.protocol, "build_selection_job", side_effect=select), \
             patch.object(runner.engine, "score_answer", side_effect=lambda ctx, qid, *args: (qid.startswith("abs"), "fixture")), \
             redirect_stdout(io.StringIO()):
            runner.run(output_dir=self.root / "new", controls_per_domain=155,
                sources={"enterprise": self.source}, baselines={"enterprise": self.v11},
                expected_counts={"enterprise": {"total": 4, "abstention": 2}})
        self.assertEqual(phases.count("generation"), 4)
        self.assertEqual(phases.count("selection"), 4)
        values = runner.engine.indexed(self.root / "new/candidate_results.jsonl")
        self.assertEqual(values["normal_changed"]["final_answer"], "v18 new normal_changed")
        self.assertEqual(values["normal_changed"]["applied_answer"], "v13 normal")
        self.assertTrue(values["normal_changed"]["applied_score"])
        self.assertEqual(values["abs_gain"]["baseline_answer"], "v17 correct")
        self.assertEqual(values["abs_gain"]["applied_answer"], "v18 new abs_gain")

    def test_domains_controls_output_overlap_and_default_cli_are_guarded(self):
        with self.assertRaisesRegex(RuntimeError, "only supports Enterprise"):
            runner.run(output_dir=self.root / "out", domains=("web",), dry_run=True)
        with self.assertRaisesRegex(RuntimeError, "all 155"):
            runner.run(output_dir=self.root / "out", controls_per_domain=12, dry_run=True)
        with self.assertRaisesRegex(RuntimeError, "overlaps frozen overlay"):
            runner.run(output_dir=self.overlay / "nested", dry_run=True)
        with patch.object(sys, "argv", ["run_abstention_v18.py", "--output-dir", str(self.root / "new"), "--dry-run"]), \
             patch.object(runner, "run") as run:
            runner.main()
        self.assertEqual(run.call_args.kwargs["controls_per_domain"], 155)
        self.assertEqual(run.call_args.kwargs["domains"], ["enterprise"])


if __name__ == "__main__":
    unittest.main()
