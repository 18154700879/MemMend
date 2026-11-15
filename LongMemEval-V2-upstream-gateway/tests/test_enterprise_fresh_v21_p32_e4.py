"""Offline integration checks for the increased retrieval parallelism entry."""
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
from evaluation import fresh_enterprise_reader, harness, run_eval
import run_enterprise_fresh_v21 as frozen
import run_enterprise_fresh_v21_p32_e4 as driver


class FreshEnterpriseParallelEntryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch.object(harness, "create_async_client", side_effect=AssertionError("Client forbidden")))
        self.enterContext(patch.object(fresh_enterprise_reader, "load_credentials", side_effect=AssertionError("Keys forbidden")))
        self.subprocess = self.enterContext(patch.object(driver.subprocess, "run", side_effect=AssertionError("Subprocess forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.data = self.root / "synthetic raw"
        self.output = self.root / "new run"
        self.source = self.output / "00_source"
        self.data.mkdir()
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
        # Batch ordering and actual Embedding HTTP behavior are covered in the
        # adapter suite. Here the substitute observes installation boundaries.
        self.embedding = ModuleType("evaluation.fresh_embedding_parallel")
        self.embedding.runtime_policy = Mock(return_value={
            "model": "userprofile_gotchas", "batch_size": 8, "batch_parallelism": 4})
        self.restore_embedding = Mock()
        self.embedding.install = Mock(return_value=self.restore_embedding)
        self.enterContext(patch.object(evaluation, "fresh_embedding_parallel", self.embedding, create=True))
        self.enterContext(patch.dict(sys.modules, {"evaluation.fresh_embedding_parallel": self.embedding}))

    @staticmethod
    def write(path, value, *, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in value) if lines else json.dumps(value))

    def test_private_engine_does_not_modify_the_frozen_entry(self):
        self.assertIsNot(driver.engine, frozen)
        self.assertEqual(frozen.METHOD, "enterprise_fresh_retrieval_stratified_v21")
        self.assertEqual(driver.engine.METHOD, frozen.METHOD + "_p32_e4")
        self.assertIs(driver.engine.source_argv, driver.source_argv)
        self.assertIs(driver.engine.run_source, driver.run_source)
        self.assertIs(driver.engine.bootstrap, driver.bootstrap)
        self.assertIsNot(frozen.source_argv, driver.source_argv)
        self.assertIsNot(frozen.run_source, driver.run_source)
        self.assertIsNot(frozen.bootstrap, driver.bootstrap)
        before = frozen.source_argv(self.data, self.source)
        driver.source_argv(self.data, self.source)
        self.assertEqual(frozen.source_argv(self.data, self.source), before)
        self.assertEqual(before[before.index("--prompt-build-max-workers") + 1], "8")

    def test_real_parser_changes_only_retrieval_workers_and_keeps_reader_eight(self):
        before = frozen.source_argv(self.data, self.source)
        after = driver.source_argv(self.data, self.source)
        position = before.index("--prompt-build-max-workers") + 1
        self.assertEqual([(i, old, new) for i, (old, new) in enumerate(zip(before, after)) if old != new],
                         [(position, "8", "32")])
        self.assertEqual(len(before), len(after))
        with patch.object(sys, "argv", ["run_eval", *after]):
            args = run_eval.parse_args()
        config = driver.engine.validate_source_options(after)
        self.assertEqual(args.prompt_build_max_workers, 32)
        self.assertEqual(args.reader_max_concurrent_requests, 8)
        self.assertEqual(args.reader_timeout_seconds, 450)
        self.assertEqual(args.max_completion_tokens, 20000)
        self.assertTrue(args.reader_enable_thinking)
        params = config["memory_params"]
        self.assertEqual(params["navigation_mode"], "semantic_top10")
        self.assertEqual(params["hybrid_prefilter_params"]["top_k"], 10)
        self.assertEqual(params["hybrid_prefilter_params"]["batch_size"], 8)
        self.assertEqual(params["query_openai_sdk_params"]["model"], "gpt-5.4-mini")
        self.assertEqual(params["embedding_params"]["model"], "userprofile_gotchas")
        self.assertIs(sys.argv, self.previous_argv)

    def test_real_run_eval_forwards_workers_and_keeps_reader_adapter_scoped(self):
        argv = driver.source_argv(self.data, self.source)

        def inspect_harness():
            args = harness.parse_args()
            fresh_enterprise_reader.validate_args(args)
            self.assertEqual(args.prompt_build_max_workers, 32)
            self.assertEqual(args.reader_max_concurrent_requests, 8)
            self.assertIs(harness.generate_all_reader_outputs, fresh_enterprise_reader.generate_all_reader_outputs)
            self.embedding.install.assert_called_once_with()
            self.restore_embedding.assert_not_called()
            self.assertEqual(Path(args.output_dir), self.source)
            questions = json.loads(Path(args.questions_path).read_text())
            self.assertEqual({row["id"] for row in questions}, set(self.question_ids))
            config = json.loads(Path(args.memory_config_path).read_text())
            self.assertEqual(config["memory_params"]["hybrid_prefilter_params"]["batch_size"], 8)
            policy = json.loads((self.source / "retrieval_runtime_policy.json").read_text())
            self.assertEqual(policy["prompt_build_max_workers"], 32)
            self.assertEqual(policy["reader_max_concurrent_requests"], 8)
            self.assertEqual(policy["embedding"], self.embedding.runtime_policy.return_value)

        with patch.object(run_eval, "build_prompt_manifest", return_value={"fixture": True}), \
             patch.object(run_eval, "write_run_provenance"), \
             patch.object(harness, "main", side_effect=inspect_harness) as main, \
             redirect_stdout(io.StringIO()):
            driver.run_source(argv)
        main.assert_called_once_with()
        self.restore_embedding.assert_called_once_with()
        self.assertIs(harness.generate_all_reader_outputs, self.previous_reader)
        self.assertIs(sys.argv, self.previous_argv)

    def test_source_exception_restores_both_adapters_and_preserves_policy_receipt(self):
        argv = driver.source_argv(self.data, self.source)

        def fail():
            self.assertIs(harness.generate_all_reader_outputs, fresh_enterprise_reader.generate_all_reader_outputs)
            self.embedding.install.assert_called_once_with()
            self.restore_embedding.assert_not_called()
            raise RuntimeError("Synthetic retrieval failure")

        with patch.object(run_eval, "main", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "Synthetic retrieval failure"):
                driver.run_source(argv)
        self.restore_embedding.assert_called_once_with()
        self.assertIs(harness.generate_all_reader_outputs, self.previous_reader)
        self.assertIs(sys.argv, self.previous_argv)
        policy = json.loads((self.source / "retrieval_runtime_policy.json").read_text())
        self.assertEqual(policy["prompt_build_max_workers"], 32)
        self.assertIsNone(policy["client_rpm_limiter"])
        self.assertEqual(policy["gateway_rpm_quota"], "not_known_by_client")

    def test_dry_run_uses_new_method_without_keys_outputs_or_adapters(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(driver.engine, "code_hashes", return_value={"synthetic": "code"}), \
             patch.object(driver.engine, "runtime_versions", return_value={"python": "fixture"}), \
             patch.object(driver.engine, "bootstrap", side_effect=AssertionError("Bootstrap forbidden")), \
             patch.object(driver.engine, "run_source", side_effect=AssertionError("Source forbidden")), \
             redirect_stdout(io.StringIO()):
            plan = driver.run(self.data, self.output, dry_run=True)
        self.assertEqual(plan["method"], "enterprise_fresh_retrieval_stratified_v21_p32_e4")
        self.assertEqual((plan["cohort"]["questions"], plan["cohort"]["abstention"]), (211, 56))
        self.assertEqual(plan["historical_run_inputs"], [])
        self.assertEqual(plan["fresh_base_reader"]["concurrency"], 8)
        self.assertFalse(self.output.exists())
        self.embedding.install.assert_not_called()
        self.subprocess.assert_not_called()

    def test_bootstrap_uses_new_entry_and_positional_shell_arguments(self):
        # Potential shell metacharacters remain inert argv values. The mocked
        # subprocess never sources this file or performs any network calls.
        keys = self.root / "keys ' $(touch forbidden) `echo unsafe`.sh"
        keys.write_text("# synthetic credential script; never executed\n")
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
        self.assertNotEqual(command[6], str(Path(frozen.__file__).resolve()))

    def test_cli_dispatches_to_new_bootstrap_and_dry_run_skips_it(self):
        argv = ["run_enterprise_fresh_v21_p32_e4.py", "--data-root", str(self.data), "--output-dir", str(self.output)]
        with patch.object(sys, "argv", [*argv, "--dry-run"]), \
             patch.object(driver.engine, "bootstrap", side_effect=AssertionError("No dry-run bootstrap")), \
             patch.object(driver.engine, "run") as run, redirect_stdout(io.StringIO()):
            driver.main()
        run.assert_called_once_with(self.data, self.output, dry_run=True)

        keys = self.root / "fixture-keys.sh"
        keys.write_text("# not executed\n")
        self.subprocess.side_effect = None
        self.subprocess.return_value = SimpleNamespace(returncode=0)
        with patch.object(sys, "argv", argv), patch.dict(os.environ, {"KEYS_FILE": str(keys)}, clear=True), \
             patch.object(driver.engine, "run", side_effect=AssertionError("Bootstrap must exec separately")), \
             redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            driver.main()
        command = self.subprocess.call_args.args[0]
        self.assertEqual(command[6], str(Path(driver.__file__).resolve()))
        self.assertEqual(command[7:], argv[1:])


if __name__ == "__main__":
    unittest.main()
