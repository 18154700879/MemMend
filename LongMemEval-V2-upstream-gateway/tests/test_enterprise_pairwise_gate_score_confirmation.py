"""Offline paired-score confirmation over real v6 generation and v9 A/B choices."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import re
import unittest
from unittest.mock import patch

from analysis import confirm_enterprise_pairwise_gate_scores as confirmation
from analysis import confirm_enterprise_candidate_gate_scores as v8_confirmation
from analysis import confirm_enterprise_candidate_scores as v5_confirmation
from analysis import confirm_enterprise_conservative_candidate_scores as v7_confirmation
from evaluation import harness
from run_enterprise_pairwise_gate import engine as runner
import run_enterprise_pairwise_gate_abs as full80
import run_enterprise_facts_reader as generator
from tests import test_enterprise_pilot_runner as base
from tests import test_enterprise_score_confirmation as contract
from tests.test_enterprise_blind_runner import response


class PairwiseGateScoreConfirmationTest(unittest.TestCase):
    def setUp(self):
        for name, value in (("confirm", confirmation), ("runner", runner)):
            patcher = patch.object(contract, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        source = base.EnterprisePilotIntegrationTest()
        source.setUp()
        self.addCleanup(source.doCleanups)
        source.prompts, source.records = source.prompts[:3], source.records[:3]
        source.records[0]["response_raw"] = "ORIGINAL_PREAMBLE_A \\boxed{Out of Stock}"
        source.records[1]["response_raw"] = "ORIGINAL_PREAMBLE_B \\boxed{In Stock}"
        source.save_source()
        self.generation = source.root / "generation_v6"
        self.candidate_labels = {}

        async def generate(request):
            body = json.loads(request.content)
            qid = re.search(r"CASE_ID=([a-z]+)", json.dumps(body["messages"])).group(1)
            answer = "Out of Stock" if qid == "same" else "In Stock"
            return response("UNSCORED_CANDIDATE_PREAMBLE \\boxed{" + answer + "}")

        async def select(request):
            body = json.loads(request.content)
            qid = re.search(r"CASE_ID=([a-z]+)", json.dumps(body["messages"])).group(1)
            answers = json.loads(body["messages"][1]["content"][-1]["text"].split("\n", 1)[1])
            candidate = "Out of Stock" if qid == "same" else "In Stock"
            label = next(label for label, value in answers.items() if value == candidate)
            self.candidate_labels[qid] = label
            return response("TIE" if qid == "need" else label)

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(generator.engine, "create_async_client", return_value=base.client_for(generate)):
            generator.run_pilot(run_dir=source.source, output_dir=self.generation,
                                selection={"fixture": tuple(source.records)})
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(runner, "create_async_client", return_value=base.client_for(select)):
            metrics = runner.run_pilot(run_dir=source.source, generation_dir=self.generation,
                output_dir=source.output, selection={"fixture": tuple(source.records)})
        self.assertEqual(metrics["pilot"]["improved_ids"], ["changed"])
        self.assertEqual(metrics["pilot"]["regressed_ids"], ["same"])
        audit = contract.ScoreConfirmationTest()
        audit.fixture, audit.metrics = source, metrics
        audit.source, audit.run = source.source, source.output
        audit.output = source.root / "confirmation_analysis"
        audit.original_source, audit.original_run = base.snapshot(audit.source), base.snapshot(audit.run)
        self.generation_bytes = base.snapshot(self.generation)

        def unchanged():
            contract.ScoreConfirmationTest.assert_originals_unchanged(audit)
            self.assertEqual(base.snapshot(self.generation), self.generation_bytes)

        audit.assert_originals_unchanged = unchanged
        self.fixture = audit

    def test_both_sides_preserve_original_scoring_inputs_and_only_own_cache_is_reused(self):
        self.assertEqual({self.candidate_labels[qid] for qid in ("changed", "same")}, {"A", "B"})
        self.fixture.test_both_sides_of_every_changed_case_use_original_inputs_and_independent_caches()
        report = json.loads((self.fixture.output / "confirmation.json").read_text())
        self.assertEqual(report["method"], confirmation.METHOD)
        self.assertEqual(report["selected_ids"], ["changed", "same"])
        self.assertEqual(report["generation_dir"], str(self.generation))
        generation_manifest = json.loads((self.generation / "pilot_manifest.json").read_text())
        self.assertEqual(report["generation_fingerprint"], generation_manifest["fingerprint"])
        rows = [json.loads(line) for line in (self.fixture.run / "review_outputs.jsonl").read_text().splitlines()]
        self.assertEqual(next(row for row in rows if row["question_id"] == "need")["review"]["status"], "kept")
        self.assertNotIn("need", report["selected_ids"])

    def test_unfinished_gate_refuses_scoring_and_dry_run_is_read_only(self):
        self.fixture.test_running_source_invocation_and_dry_run_never_score_or_create_outputs()

    def test_disagreements_are_recorded_without_replacing_initial_grades(self):
        self.fixture.test_disagreements_are_recorded_without_choosing_the_better_score()

    def test_interrupted_confirmation_resumes_only_missing_scoring_sides(self):
        self.fixture.test_interrupted_confirmation_resumes_only_missing_side_scores()

    def test_original_judge_dispatch_keeps_old_raw_and_new_boxed_envelopes(self):
        self.fixture.test_llm_path_uses_original_score_prediction_raw_and_parsed_arguments()

    def test_bootstrap_runs_new_script_and_old_pythonpath_cannot_shadow_it(self):
        self.fixture.test_original_bootstrap_executes_this_script_without_mutating_frozen_driver()
        self.fixture.test_analysis_entrypoint_prioritizes_current_repo_over_old_pythonpath()

    def test_version_defaults_and_both_stage_snapshots_are_bound(self):
        self.assertEqual(confirmation.RUN_NAME, full80.OUTPUT_NAME)
        self.assertEqual(confirmation.OUTPUT_NAME, "enterprise_pairwise_gate_v9_abs80_score_confirmation_20260918")
        self.assertNotIn(confirmation.OUTPUT_NAME, {
            v5_confirmation.OUTPUT_NAME, v7_confirmation.OUTPUT_NAME, v8_confirmation.OUTPUT_NAME})
        self.assertNotIn(confirmation.METHOD, {
            v5_confirmation.METHOD, v7_confirmation.METHOD, v8_confirmation.METHOD})
        plan = confirmation.prepare_confirmation(self.fixture.run)
        self.assertEqual(plan["generation_dir"], self.generation)
        for filename in ("pilot_manifest.json", "review_outputs.jsonl", "aggregated_metrics.json",
                         "review_checkpoints/changed/result.json"):
            self.assertIn(str(self.generation / filename), plan["snapshot"])
            self.assertIn(str(self.fixture.run / filename), plan["snapshot"])
        self.fixture.assert_originals_unchanged()

    def test_both_stage_locks_remain_held_during_every_confirmation_score(self):
        import fcntl

        def check_locks(row, config):
            for folder in (self.fixture.run, self.generation):
                with (folder.parent / (folder.name + ".lock")).open("r") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return harness.score_prediction(row, config)

        with patch.object(confirmation, "score_prediction", side_effect=check_locks) as judge:
            self.fixture.invoke()
        self.assertEqual(judge.call_count, 4)
        self.fixture.assert_originals_unchanged()

    def test_generation_gate_source_and_score_mismatches_fail_before_judge(self):
        mutations = (
            (self.fixture.source / "run_args.json", lambda raw: raw + b"\n"),
            (self.fixture.run / "pilot_manifest.json", lambda raw: json.dumps({**json.loads(raw), "fingerprint": "wrong"}).encode()),
            (self.fixture.run / "score_checkpoints/changed.json", lambda raw: json.dumps({**json.loads(raw), "output_sha256": "wrong"}).encode()),
            (self.generation / "review_outputs.jsonl", lambda raw: raw + b"\n"),
            (self.generation / "review_checkpoints/changed/result.json", lambda raw: json.dumps({**json.loads(raw), "input_sha256": "wrong"}).encode()),
            (self.generation / "pilot_manifest.json", lambda raw: json.dumps({**json.loads(raw), "invocations": []}).encode()),
        )
        for path, mutate in mutations:
            original = path.read_bytes()
            path.write_bytes(mutate(original))
            try:
                with self.subTest(path=str(path)), patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, ValueError)):
                        self.fixture.invoke()
                judge.assert_not_called()
                self.assertFalse(self.fixture.output.exists())
            finally:
                path.write_bytes(original)
        self.fixture.assert_originals_unchanged()

    def test_self_consistent_third_answer_is_rejected_against_fixed_generation_candidate(self):
        candidate_path = self.fixture.run / "candidate_results.jsonl"
        output_path = self.fixture.run / "review_outputs.jsonl"
        checkpoint_path = self.fixture.run / "review_checkpoints/changed/result.json"
        originals = {path: path.read_bytes() for path in (candidate_path, output_path, checkpoint_path)}
        candidates = [json.loads(line) for line in candidate_path.read_text().splitlines()]
        outputs = [json.loads(line) for line in output_path.read_text().splitlines()]
        row = next(row for row in candidates if row["question_id"] == "changed")
        review = next(row for row in outputs if row["question_id"] == "changed")["review"]
        checkpoint = json.loads(checkpoint_path.read_text())
        for target in (row, review, checkpoint):
            target["candidate_answer"] = "A third answer that v6 never generated"
            if "validation" in target:
                target["validation"]["candidate_answer"] = target["candidate_answer"]
        candidate_path.write_text("".join(json.dumps(row) + "\n" for row in candidates))
        output_path.write_text("".join(json.dumps(row) + "\n" for row in outputs))
        checkpoint_path.write_text(json.dumps(checkpoint))
        try:
            with patch.object(confirmation, "score_prediction") as judge:
                with self.assertRaisesRegex(RuntimeError, "not the fixed v6 answer"):
                    self.fixture.invoke()
            judge.assert_not_called()
            self.assertFalse(self.fixture.output.exists())
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)
        self.fixture.assert_originals_unchanged()

    def test_original_label_tie_and_invalid_selection_cannot_confirm_a_candidate_revision(self):
        path = self.fixture.run / "review_outputs.jsonl"
        original = path.read_bytes()
        old_label = "B" if self.candidate_labels["changed"] == "A" else "A"
        for label in (old_label, "TIE", "CANDIDATE", "Third answer"):
            with self.subTest(label=label):
                rows = [json.loads(line) for line in original.splitlines()]
                row = next(row for row in rows if row["question_id"] == "changed")
                row["attempts"][0]["response_raw"] = label
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                try:
                    with patch.object(confirmation, "score_prediction") as judge:
                        with self.assertRaisesRegex(RuntimeError, "complete fixed-candidate selection"):
                            self.fixture.invoke()
                    judge.assert_not_called()
                    self.assertFalse(self.fixture.output.exists())
                finally:
                    path.write_bytes(original)
        self.fixture.assert_originals_unchanged()


if __name__ == "__main__":
    unittest.main()
