"""Offline integration of the paced fresh Enterprise launcher.

The limiter and failure gate have their own transport/concurrency suites. Here
their substitutes verify that the exact launcher installs and restores them at
the correct boundaries, without reading keys or making model requests.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import evaluation
from evaluation import fresh_enterprise_reader, fresh_enterprise_stages, harness, run_eval
import run_enterprise_fresh_v21 as frozen
import run_enterprise_fresh_v21_p32_e4 as parallel
import run_enterprise_fresh_v21_p8_e4_rpm40 as driver


class FreshEnterprisePacedEntryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch.object(harness, "create_async_client", side_effect=AssertionError("Client forbidden")))
        self.enterContext(patch.object(fresh_enterprise_reader, "load_credentials", side_effect=AssertionError("Keys forbidden")))
        self.subprocess = self.enterContext(patch.object(driver.subprocess, "run", side_effect=AssertionError("Subprocess forbidden")))
        self.enterContext(patch.object(driver.engine, "code_hashes", return_value={"fixture": "code"}))
        self.enterContext(patch.object(driver.engine, "runtime_versions", return_value={"python": "fixture"}))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.data, self.output = self.root / "raw fixture", self.root / "new run"
        self.source = self.output / "00_source"
        self.question_ids = [f"q{i:03}" for i in range(211)]
        questions = [{"id": qid, "domain": "enterprise", "question": "Synthetic question",
            "answer": "Synthetic gold", "eval_function": "llm_abstention_checker|fixture" if i < 56 else "llm_qa_checker"}
            for i, qid in enumerate(self.question_ids)]
        self.write(self.data / "questions.jsonl", questions, lines=True)
        self.write(self.data / "trajectories.jsonl", [
            {"id": "trace", "domain": "enterprise", "states": [{"screenshot": None}]}], lines=True)
        self.write(self.data / "haystacks/lme_v2_small.json", {qid: ["trace"] for qid in self.question_ids})
        self.previous_reader = harness.generate_all_reader_outputs
        self.previous_argv = sys.argv
        self.events = []

        self.embedding = self.fake_module("fresh_embedding_parallel")
        self.embedding.runtime_policy = Mock(return_value={
            "model": "userprofile_gotchas", "batch_size": 8, "batch_parallelism": 4})
        self.restore_embedding = Mock(side_effect=lambda: self.events.append("embedding.restore"))
        self.embedding.install = Mock(side_effect=lambda: self.installed("embedding", self.restore_embedding))

        self.limiter = self.fake_module("fresh_retrieval_rate_limit")
        self.guard = SimpleNamespace(
            stop_event=SimpleNamespace(set=Mock()),
            policy=Mock(return_value={"per_key_rpm": 40, "distinct_credentials": 5, "global_rpm": 200}),
            summary=Mock(return_value={"request_starts": 0, "rate_limit_responses": 0}),
            restore=Mock(side_effect=lambda: self.events.append("rate.restore")))
        self.limiter.install = Mock(side_effect=lambda **kwargs: self.installed("rate", self.guard))
        self.gate = self.fake_module("fresh_retrieval_failure_gate")
        self.restore_gate = Mock(side_effect=lambda: self.events.append("gate.restore"))
        self.gate.install = Mock(side_effect=lambda **kwargs: self.installed("gate", self.restore_gate))

    @staticmethod
    def write(path, value, *, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in value) if lines else json.dumps(value))

    def fake_module(self, name):
        module = ModuleType("evaluation." + name)
        self.enterContext(patch.object(evaluation, name, module, create=True))
        self.enterContext(patch.dict(sys.modules, {"evaluation." + name: module}))
        return module

    def installed(self, name, result):
        self.events.append(name + ".install")
        return result

    def assert_restored(self):
        self.assertIs(harness.generate_all_reader_outputs, self.previous_reader)
        self.assertIs(sys.argv, self.previous_argv)
        self.restore_embedding.assert_called_once_with()
        self.restore_gate.assert_called_once_with()
        self.guard.restore.assert_called_once_with()

    def test_private_engines_keep_both_previous_entries_unchanged(self):
        self.assertIsNot(driver._previous, parallel)
        self.assertIsNot(driver.engine, parallel.engine)
        self.assertIsNot(driver.engine, frozen)
        self.assertEqual(parallel.PROMPT_WORKERS, 32)
        self.assertEqual(driver._previous.PROMPT_WORKERS, 8)
        self.assertEqual(frozen.METHOD, "enterprise_fresh_retrieval_stratified_v21")
        self.assertEqual(parallel.engine.METHOD, frozen.METHOD + "_p32_e4")
        self.assertEqual(driver.engine.METHOD, frozen.METHOD + "_p8_e4_rpm40")
        self.assertIs(driver.engine.run_source, driver.run_source)
        self.assertIs(driver.engine.bootstrap, driver.bootstrap)
        self.assertIs(driver.engine.source_argv, driver.source_argv)
        self.assertIsNot(driver.engine.run_source, parallel.run_source)

    def test_real_parser_keeps_all_frozen_source_flags_and_eight_reader_workers(self):
        original = frozen.source_argv(self.data, self.source)
        paced = driver.source_argv(self.data, self.source)
        self.assertEqual(paced, original)
        old_parallel = parallel.source_argv(self.data, self.source)
        position = paced.index("--prompt-build-max-workers") + 1
        self.assertEqual([(i, x, y) for i, (x, y) in enumerate(zip(old_parallel, paced)) if x != y],
                         [(position, "32", "8")])
        self.assertEqual(len(old_parallel), len(paced))
        with patch.object(sys, "argv", ["run_eval", *paced]):
            args = run_eval.parse_args()
        self.assertEqual(args.prompt_build_max_workers, 8)
        self.assertEqual(args.reader_max_concurrent_requests, 8)
        self.assertEqual(args.max_completion_tokens, 20000)
        self.assertEqual(args.reader_timeout_seconds, 450)
        self.assertTrue(args.reader_enable_thinking)
        params = driver.engine.validate_source_options(paced)["memory_params"]
        self.assertEqual(params["navigation_mode"], "semantic_top10")
        self.assertEqual(params["hybrid_prefilter_params"]["top_k"], 10)
        self.assertEqual(params["hybrid_prefilter_params"]["batch_size"], 8)
        self.assertEqual(params["query_openai_sdk_params"]["model"], "gpt-5.4-mini")
        self.assertEqual(params["embedding_params"]["model"], "userprofile_gotchas")
        self.assertIs(sys.argv, self.previous_argv)

    def test_policy_is_five_keys_times_forty_with_separate_embedding_budget(self):
        policy = driver.retrieval_policy()
        self.assertEqual(policy["prompt_build_max_workers"], 8)
        self.assertEqual(policy["reader_max_concurrent_requests"], 8)
        self.assertEqual(policy["embedding"], self.embedding.runtime_policy.return_value)
        rate = policy["rate_limit"]
        self.assertEqual(rate["expected_distinct_keys"], 5)
        self.assertEqual(rate["reported_gateway_rpm_per_key"], 50)
        self.assertEqual(rate["configured_rpm_per_key"], 40)
        self.assertEqual(rate["configured_aggregate_rpm"], 200)
        self.assertEqual(rate["initial_cooldown_seconds"], 60)
        self.assertTrue(rate["sdk_retries_use_same_limiter"])
        self.limiter.install.assert_not_called()
        self.gate.install.assert_not_called()

    def test_real_run_eval_receives_all_adapters_and_source_configuration(self):
        def inspect_harness():
            self.events.append("harness")
            args = harness.parse_args()
            fresh_enterprise_reader.validate_args(args)
            self.assertEqual(args.prompt_build_max_workers, 8)
            self.assertEqual(args.reader_max_concurrent_requests, 8)
            self.assertEqual(Path(args.output_dir), self.source)
            self.assertIs(harness.generate_all_reader_outputs, fresh_enterprise_reader.generate_all_reader_outputs)
            self.restore_gate.assert_not_called()
            self.guard.restore.assert_not_called()
            self.restore_embedding.assert_not_called()
            questions = json.loads(Path(args.questions_path).read_text())
            self.assertEqual({q["id"] for q in questions}, set(self.question_ids))
            receipt = json.loads((self.source / "retrieval_runtime_policy.json").read_text())
            self.assertEqual(receipt, driver.retrieval_policy())

        with patch.object(run_eval, "build_prompt_manifest", return_value={"fixture": True}), \
             patch.object(run_eval, "write_run_provenance"), \
             patch.object(harness, "main", side_effect=inspect_harness) as main, \
             redirect_stdout(io.StringIO()):
            driver.run_source(driver.source_argv(self.data, self.source))
        main.assert_called_once_with()
        self.assertEqual(self.events, ["rate.install", "gate.install", "embedding.install", "harness",
                                       "embedding.restore", "gate.restore", "rate.restore"])
        self.limiter.install.assert_called_once_with(
            log_path=self.source / "retrieval_rate_limit.jsonl", keys_env="RETRIEVAL_AGENT_API_KEYS",
            single_env="RETRIEVAL_AGENT_API_KEY", per_key_rpm=40, expected_key_count=5,
            initial_cooldown_seconds=60)
        self.gate.install.assert_called_once_with(on_failure=self.guard.stop_event.set)
        self.assert_restored()

    def test_retrieval_exception_restores_adapters_and_stops_before_reader_or_corrections(self):
        def fail():
            self.events.append("source.failure")
            self.assertIs(harness.generate_all_reader_outputs, fresh_enterprise_reader.generate_all_reader_outputs)
            raise RuntimeError("Synthetic exhausted retrieval service failure")

        synthetic_roles = {role + "_API_KEY": "fixture-secret-not-to-print"
                           for role in ("READER", "RETRIEVAL_AGENT", "EVALUATOR", "EMBEDDING")}
        output = io.StringIO()
        with patch.dict(os.environ, synthetic_roles, clear=True), \
             patch.object(run_eval, "main", side_effect=fail), \
             patch.object(harness, "main", side_effect=AssertionError("Reader must not be reached")) as main, \
             patch.object(fresh_enterprise_stages, "run_stage", side_effect=AssertionError("Correction forbidden")) as stages, \
             redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, "Synthetic exhausted retrieval"):
                driver.run(self.data, self.output, dry_run=False)
        main.assert_not_called()
        stages.assert_not_called()
        self.assert_restored()
        self.assertEqual(self.events, ["rate.install", "gate.install", "embedding.install", "source.failure",
                                       "embedding.restore", "gate.restore", "rate.restore"])
        manifest = json.loads((self.output / "fresh_manifest.json").read_text())
        self.assertEqual(manifest["outcome"], "interrupted")
        self.assertEqual(manifest["active_stage"], "source")
        self.assertEqual(manifest["stages"], {})
        self.assertFalse((self.output / "aggregated_metrics.json").exists())
        self.assertNotIn("fixture-secret-not-to-print", output.getvalue())
        for path in self.output.rglob("*.json"):
            self.assertNotIn("fixture-secret-not-to-print", path.read_text())
        self.assertEqual(json.loads((self.source / "retrieval_rate_policy.json").read_text()), self.guard.policy.return_value)
        self.assertEqual(json.loads((self.source / "retrieval_rate_summary.json").read_text()), self.guard.summary.return_value)

    def test_gate_install_failure_still_restores_guard_and_writes_summary(self):
        self.gate.install.side_effect = RuntimeError("Synthetic gate install failure")
        with patch.object(driver, "_base_run_source", side_effect=AssertionError("Source forbidden")) as source:
            with self.assertRaisesRegex(RuntimeError, "Synthetic gate install failure"):
                driver.run_source(driver.source_argv(self.data, self.source))
        source.assert_not_called()
        self.embedding.install.assert_not_called()
        self.restore_gate.assert_not_called()
        self.guard.restore.assert_called_once_with()
        self.assertTrue((self.source / "retrieval_rate_summary.json").is_file())

    def test_gate_restore_failure_still_restores_guard(self):
        self.restore_gate.side_effect = RuntimeError("Synthetic gate restore failure")
        with patch.object(driver, "_base_run_source", return_value=None), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Synthetic gate restore failure"):
                driver.run_source(driver.source_argv(self.data, self.source))
        self.guard.restore.assert_called_once_with()
        self.assertTrue((self.source / "retrieval_rate_summary.json").is_file())

    def test_dry_run_validates_all_questions_without_keys_or_installations(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(driver.engine, "bootstrap", side_effect=AssertionError("No bootstrap")), \
             patch.object(driver.engine, "run_source", side_effect=AssertionError("Source forbidden")), \
             redirect_stdout(io.StringIO()):
            plan = driver.run(self.data, self.output, dry_run=True)
        self.assertEqual(plan["method"], "enterprise_fresh_retrieval_stratified_v21_p8_e4_rpm40")
        self.assertEqual((plan["cohort"]["questions"], plan["cohort"]["abstention"]), (211, 56))
        self.assertEqual(plan["historical_run_inputs"], [])
        self.assertFalse(self.output.exists())
        self.limiter.install.assert_not_called()
        self.gate.install.assert_not_called()
        self.embedding.install.assert_not_called()
        self.subprocess.assert_not_called()

    def test_cli_dry_run_exposes_pacing_and_skips_bootstrap(self):
        argv = ["run_enterprise_fresh_v21_p8_40.py", "--data-root", str(self.data),
                "--output-dir", str(self.output), "--dry-run"]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch.dict(os.environ, {}, clear=True), \
             patch.object(driver.engine, "bootstrap", side_effect=AssertionError("No dry-run bootstrap")), \
             redirect_stdout(output):
            driver.main()
        self.assertIn('"configured_aggregate_rpm": 200', output.getvalue())
        self.assertIn('"questions": 211', output.getvalue())
        self.assertFalse(self.output.exists())
        self.limiter.install.assert_not_called()
        self.gate.install.assert_not_called()
        self.embedding.install.assert_not_called()

    def test_bootstrap_uses_exact_new_entry_and_inert_positional_arguments(self):
        keys = self.root / "keys ' $(touch forbidden) `echo unsafe`.sh"
        keys.write_text("# synthetic only; not sourced\n")
        argv = ["--data-root", str(self.data), "--output-dir", str(self.output)]
        self.subprocess.side_effect = None
        self.subprocess.return_value = SimpleNamespace(returncode=17)
        with patch.dict(os.environ, {"KEYS_FILE": str(keys)}, clear=True):
            with self.assertRaises(SystemExit) as exited:
                driver.bootstrap(argv)
        self.assertEqual(exited.exception.code, 17)
        args, kwargs = self.subprocess.call_args
        command = args[0]
        self.assertEqual(command[:2], ["bash", "-c"])
        shell = command[2]
        self.assertIn('source "$1" >/dev/null 2>&1', shell)
        self.assertIn('exec "$2" -u "$3" --bootstrapped "${@:4}"', shell)
        self.assertNotIn(str(keys), shell)
        self.assertNotIn(str(self.data), shell)
        self.assertNotIn(str(self.output), shell)
        self.assertEqual(command[4:], [str(keys), sys.executable, str(Path(driver.__file__).resolve()), *argv])
        self.assertEqual(kwargs, {"cwd": driver.ROOT})
        self.assertNotEqual(command[6], str(Path(parallel.__file__).resolve()))


if __name__ == "__main__":
    unittest.main()
