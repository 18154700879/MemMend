"""No-network tests for the independent paired Judge confirmation script."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis import confirm_enterprise_candidate_scores as confirm
import run_enterprise_blind_reader as runner
from evaluation import harness
from tests import test_enterprise_pilot_runner as base
from tests.test_enterprise_blind_runner import response


class ScoreConfirmationTest(unittest.TestCase):
    def setUp(self):
        fixture = base.EnterprisePilotIntegrationTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        fixture.prompts, fixture.records = fixture.prompts[:3], fixture.records[:3]
        fixture.records[0]["response_raw"] = "ORIGINAL_PREAMBLE_A \\boxed{Out of Stock}"
        fixture.records[1]["response_raw"] = "ORIGINAL_PREAMBLE_B \\boxed{In Stock}"
        fixture.save_source()
        self.source, self.run = fixture.source, fixture.output
        self.output = fixture.root / "confirmation_analysis"

        async def reply(request):
            body = json.loads(request.content)
            qid = re.search(r"CASE_ID=([a-z]+)", json.dumps(body["messages"])).group(1)
            answer = {"changed": "In Stock", "same": "Out of Stock", "need": "UNKNOWN"}[qid]
            return response("UNSCORED_CANDIDATE_PREAMBLE \\boxed{" + answer + "}")

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(runner, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(runner, "score_prediction", wraps=harness.score_prediction):
            self.metrics = runner.run_pilot(run_dir=self.source, output_dir=self.run,
                selection={"fixture": tuple(fixture.records)})
        self.assertEqual(self.metrics["pilot"]["improved_ids"], ["changed"])
        self.assertEqual(self.metrics["pilot"]["regressed_ids"], ["same"])
        self.original_source, self.original_run = base.snapshot(self.source), base.snapshot(self.run)

    def invoke(self, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return confirm.run_confirmation(run_dir=self.run, output_dir=self.output, **kwargs)

    def assert_originals_unchanged(self):
        self.assertEqual(base.snapshot(self.source), self.original_source)
        self.assertEqual(base.snapshot(self.run), self.original_run)

    def test_both_sides_of_every_changed_case_use_original_inputs_and_independent_caches(self):
        with patch.object(confirm, "score_prediction", wraps=harness.score_prediction) as judge:
            report = self.invoke()
        self.assertEqual(judge.call_count, 4)
        calls = [call.args[0] for call in judge.call_args_list]
        self.assertEqual([row["question_item"]["id"] for row in calls], ["changed", "changed", "same", "same"])
        self.assertEqual(calls[0]["response_raw"], self.fixture.records[0]["response_raw"])
        self.assertEqual(calls[0]["response_parsed_boxed"], self.fixture.records[0]["response_parsed_boxed"])
        self.assertEqual(calls[0]["is_unknown"], self.fixture.records[0]["is_unknown"])
        self.assertEqual(calls[1]["response_raw"], r"\boxed{In Stock}")
        self.assertEqual(calls[2]["response_raw"], self.fixture.records[1]["response_raw"])
        self.assertEqual(calls[3]["response_raw"], r"\boxed{Out of Stock}")
        self.assertNotIn("UNSCORED_CANDIDATE_PREAMBLE", json.dumps(calls))
        self.assertEqual(calls[0]["question_item"], self.fixture.prompts[0]["question_item"])
        self.assertEqual(calls[0]["eval_function"], self.fixture.prompts[0]["eval_function"])
        self.assertEqual(report["scores_new"], 4)
        self.assertEqual(report["scores_reused"], 0)
        self.assertTrue(all(row["both_scores_agree"] for row in report["cases"]))
        self.assertEqual(report["confirmed_outcomes"], {"improved": 1, "regressed": 1})
        self.assert_originals_unchanged()
        caches = base.snapshot(self.output / "score_checkpoints")
        self.assertEqual(len(caches), 4)
        with patch.object(confirm, "score_prediction") as judge:
            resumed = self.invoke()
        judge.assert_not_called()
        self.assertEqual(resumed["scores_new"], 0)
        self.assertEqual(resumed["scores_reused"], 4)
        self.assertEqual(base.snapshot(self.output / "score_checkpoints"), caches)
        self.assertEqual(resumed["cases"], report["cases"])
        self.assert_originals_unchanged()

    def test_disagreements_are_recorded_without_choosing_the_better_score(self):
        values = iter((True, False, False, True))
        with patch.object(confirm, "score_prediction", side_effect=lambda row, config: (next(values), "fixture", False)):
            report = self.invoke()
        by_id = {row["question_id"]: row for row in report["cases"]}
        self.assertEqual(by_id["changed"]["initial_outcome"], "improved")
        self.assertEqual(by_id["changed"]["confirmed_outcome"], "regressed")
        self.assertFalse(by_id["changed"]["original_baseline_correct"])
        self.assertTrue(by_id["changed"]["initial_candidate_grade"])
        self.assertTrue(by_id["changed"]["baseline"]["confirmed_score"])
        self.assertFalse(by_id["changed"]["candidate"]["confirmed_score"])
        self.assertEqual(by_id["same"]["initial_outcome"], "regressed")
        self.assertEqual(by_id["same"]["confirmed_outcome"], "improved")
        self.assertEqual(report["baseline_score_disagreements"], 2)
        self.assertEqual(report["candidate_score_disagreements"], 2)
        self.assertEqual(report["applied_revisions"], 0)
        self.assert_originals_unchanged()

    def test_llm_path_uses_original_score_prediction_raw_and_parsed_arguments(self):
        prompt = {**self.fixture.prompts[0], "eval_name": "llm_gotchas_checker",
                  "eval_function": "llm_gotchas_checker"}
        inputs = confirm.scoring_inputs(self.fixture.records[0], prompt, "In Stock")
        config = {"evaluator_model": "fixture_judge", "evaluator_base_url": "https://judge.test/v1"}
        # Mock only the evaluator boundary; score_prediction runs its genuine
        # LLM dispatch and receives precisely the two differently built inputs.
        with patch.object(harness, "eval_from_spec", return_value=True) as evaluator:
            baseline = confirm.score_prediction(inputs["baseline"], config)
            candidate = confirm.score_prediction(inputs["candidate"], config)
        self.assertTrue(baseline[0])
        self.assertTrue(candidate[0])
        first, second = evaluator.call_args_list
        self.assertEqual(first.args[1], self.fixture.records[0]["response_raw"])
        self.assertEqual(first.kwargs["model_response"], self.fixture.records[0]["response_raw"])
        self.assertEqual(first.kwargs["parsed_prediction"], self.fixture.records[0]["response_parsed_boxed"])
        self.assertEqual(second.args[1], r"\boxed{In Stock}")
        self.assertEqual(second.kwargs["model_response"], r"\boxed{In Stock}")
        self.assertEqual(second.kwargs["parsed_prediction"], "In Stock")
        self.assertEqual(first.kwargs["question_item"], prompt["question_item"])
        self.assertEqual(second.kwargs["evaluator_model"], "fixture_judge")
        self.assert_originals_unchanged()

    def test_source_manifest_and_candidate_checkpoint_mismatches_fail_before_any_scoring(self):
        mutations = (
            (self.source / "run_args.json", lambda raw: raw + b"\n"),
            (self.run / "pilot_manifest.json", lambda raw: json.dumps({**json.loads(raw), "fingerprint": "wrong"}).encode()),
            (self.run / "score_checkpoints" / "changed.json", lambda raw: json.dumps({**json.loads(raw), "output_sha256": "wrong"}).encode()),
            (self.run / "review_checkpoints" / "changed" / "result.json", lambda raw: json.dumps({**json.loads(raw), "input_sha256": "wrong"}).encode()),
        )
        for path, mutate in mutations:
            original = path.read_bytes()
            path.write_bytes(mutate(original))
            try:
                with self.subTest(path=path.name), patch.object(confirm, "score_prediction") as judge:
                    with self.assertRaisesRegex(RuntimeError, "mismatch"):
                        self.invoke()
                judge.assert_not_called()
                self.assertFalse(self.output.exists())
            finally:
                path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_source_replacement_between_initial_hash_check_and_read_is_rejected(self):
        path = self.source / "run_args.json"
        original = path.read_bytes()
        original_rows = confirm._rows

        def racing_rows(current, snapshot):
            if Path(current).name == "per_question.jsonl":
                path.write_bytes(original + b"\n")
            return original_rows(current, snapshot)

        try:
            with patch.object(confirm, "_rows", side_effect=racing_rows), \
                 patch.object(confirm, "score_prediction") as judge:
                with self.assertRaisesRegex(RuntimeError, "Source hash changed"):
                    self.invoke()
            judge.assert_not_called()
            self.assertFalse(self.output.exists())
        finally:
            path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_running_source_invocation_and_dry_run_never_score_or_create_outputs(self):
        path = self.run / "pilot_manifest.json"
        original = path.read_bytes()
        manifest = json.loads(original)
        manifest["invocations"][-1].pop("completed_at_utc")
        path.write_text(json.dumps(manifest))
        try:
            with patch.object(confirm, "score_prediction") as judge:
                with self.assertRaisesRegex(RuntimeError, "has not completed"):
                    self.invoke()
            judge.assert_not_called()
            self.assertFalse(self.output.exists())
        finally:
            path.write_bytes(original)
        with patch.object(confirm, "score_prediction") as judge, patch.object(confirm, "bootstrap") as bootstrap:
            plan = self.invoke(dry_run=True)
        judge.assert_not_called()
        bootstrap.assert_not_called()
        self.assertEqual(plan["selected_ids"], ["changed", "same"])
        self.assertEqual(plan["max_new_scores"], 4)
        self.assertFalse(self.output.exists())
        self.assert_originals_unchanged()

    def test_active_run_lock_blocks_confirmation_before_scoring_even_with_completed_manifest(self):
        import fcntl
        lock_path = self.run.parent / (self.run.name + ".lock")
        before_lock = lock_path.read_bytes()
        with lock_path.open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(confirm, "score_prediction") as judge:
                with self.assertRaisesRegex(RuntimeError, "run is active"):
                    self.invoke()
            judge.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(lock_path.read_bytes(), before_lock)
        self.assert_originals_unchanged()

    def test_read_only_run_lock_prevents_resume_during_each_fresh_score(self):
        import fcntl
        lock_path = self.run.parent / (self.run.name + ".lock")

        def checked(row, config):
            with lock_path.open("r") as another:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(another, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return harness.score_prediction(row, config)

        with patch.object(confirm, "score_prediction", side_effect=checked) as judge:
            self.invoke()
        self.assertEqual(judge.call_count, 4)
        self.assert_originals_unchanged()

    def test_default_run_name_matches_current_frozen_full80_launcher(self):
        import run_enterprise_blind_abs as full80
        self.assertEqual(confirm.RUN_NAME, full80.OUTPUT_NAME)
        self.assertEqual(confirm.SOURCE_NAME, full80.SOURCE_NAME)

    def test_interrupted_confirmation_resumes_only_missing_side_scores(self):
        calls = []

        def intermittent(row, config):
            calls.append(row["response_raw"])
            if len(calls) == 2:
                raise RuntimeError("fixture Judge unavailable")
            return harness.score_prediction(row, config)

        with patch.object(confirm, "score_prediction", side_effect=intermittent):
            with self.assertRaisesRegex(RuntimeError, "fixture Judge unavailable"):
                self.invoke()
        caches = base.snapshot(self.output / "score_checkpoints")
        self.assertEqual(len(caches), 1)
        self.assertFalse((self.output / "confirmation.json").exists())
        with patch.object(confirm, "score_prediction", wraps=harness.score_prediction) as judge:
            report = self.invoke()
        self.assertEqual(judge.call_count, 3)
        self.assertEqual(report["scores_reused"], 1)
        self.assertEqual(report["scores_new"], 3)
        self.assertEqual(caches, {name: (self.output / "score_checkpoints" / name).read_bytes() for name in caches})
        self.assert_originals_unchanged()

    def test_later_cache_corruption_is_detected_before_uncached_baseline_is_scored(self):
        with patch.object(confirm, "score_prediction", wraps=harness.score_prediction):
            self.invoke()
        baseline = next((self.output / "score_checkpoints" / "changed").glob("baseline_*.json"))
        candidate = next((self.output / "score_checkpoints" / "same").glob("candidate_*.json"))
        baseline.unlink()
        saved = json.loads(candidate.read_text())
        saved["identity"]["output_sha256"] = "wrong"
        candidate.write_text(json.dumps(saved))
        before = base.snapshot(self.output)
        with patch.object(confirm, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "cache mismatch"):
                self.invoke()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        self.assert_originals_unchanged()

    def test_renamed_cache_is_rejected_instead_of_drawing_another_score(self):
        with patch.object(confirm, "score_prediction", wraps=harness.score_prediction):
            self.invoke()
        path = next((self.output / "score_checkpoints" / "changed").glob("baseline_*.json"))
        path.rename(path.with_name("baseline_wrong_key.json"))
        before = base.snapshot(self.output)
        with patch.object(confirm, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "Unexpected confirmation score cache path"):
                self.invoke()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        self.assert_originals_unchanged()

    def test_completed_report_prevents_rescoring_a_deleted_score_cache(self):
        with patch.object(confirm, "score_prediction", wraps=harness.score_prediction):
            self.invoke()
        next((self.output / "score_checkpoints" / "changed").glob("baseline_*.json")).unlink()
        before = base.snapshot(self.output)
        with patch.object(confirm, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "Completed confirmation score cache is missing"):
                self.invoke()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        self.assert_originals_unchanged()

    def test_nested_output_symlink_cannot_write_into_the_original_run(self):
        with patch.object(confirm, "score_prediction", wraps=harness.score_prediction):
            self.invoke()
        cache_root = self.output / "score_checkpoints"
        shutil.rmtree(cache_root)
        cache_root.symlink_to(self.run / "score_checkpoints", target_is_directory=True)
        with patch.object(confirm, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "Symlinked confirmation cache"):
                self.invoke()
        judge.assert_not_called()
        self.assert_originals_unchanged()

    def test_output_inside_either_protected_run_is_rejected_without_writing(self):
        for destination in (self.source, self.source / "confirmation", self.run, self.run / "confirmation"):
            with self.subTest(destination=str(destination)), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                 patch.object(confirm, "score_prediction") as judge:
                with self.assertRaisesRegex(RuntimeError, "must be separate"):
                    confirm.run_confirmation(run_dir=self.run, output_dir=destination)
            judge.assert_not_called()
        self.assert_originals_unchanged()

    def test_original_bootstrap_executes_this_script_without_mutating_frozen_driver(self):
        key_file = self.fixture.root / "fixture_keys.sh"
        key_file.write_text("# Empty offline fixture; never sourced by a real shell.\n")
        original_file, original_run_pilot = runner.__file__, runner.run_pilot
        with patch.dict(os.environ, {"KEYS_FILE": str(key_file)}), \
             patch("subprocess.run", return_value=SimpleNamespace(returncode=0)) as process, \
             patch.object(runner, "run_pilot", side_effect=AssertionError("Reader must not run")) as reader:
            with self.assertRaises(SystemExit) as raised:
                confirm.bootstrap()
        self.assertEqual(raised.exception.code, 0)
        reader.assert_not_called()
        command = process.call_args.args[0]
        self.assertEqual(command[-1], str(Path(confirm.__file__).resolve()))
        self.assertEqual(command[-3], str(key_file))
        self.assertIn("--bootstrapped", command[2])
        self.assertEqual(runner.__file__, original_file)
        self.assertIs(runner.run_pilot, original_run_pilot)
        self.assert_originals_unchanged()

    def test_analysis_entrypoint_prioritizes_current_repo_over_old_pythonpath(self):
        shadow = self.fixture.root / "older_checkout"
        package = shadow / "evaluation"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("raise RuntimeError('wrong checkout imported')\n")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(shadow), str(confirm.ROOT))),
                   PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        # Import only: the script main/bootstrap/scoring paths never run.
        completed = subprocess.run([sys.executable, "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1], run_name='confirmation_import_only')",
            str(Path(confirm.__file__).resolve())], env=env, cwd=self.fixture.root,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("wrong checkout imported", completed.stderr)
        self.assert_originals_unchanged()


if __name__ == "__main__":
    unittest.main()
