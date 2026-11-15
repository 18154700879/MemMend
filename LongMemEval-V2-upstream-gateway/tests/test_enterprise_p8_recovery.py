"""Recovery orchestration runs the real prompt-resume harness entirely offline."""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import resume_enterprise_p8_rpm40 as recovery
from enterprise_p8_recovery_code import deferred_timeouts
from evaluation import fresh_embedding_parallel, fresh_enterprise_reader, fresh_enterprise_stages
from evaluation import fresh_retrieval_rate_limit, harness, run_eval
from memory_modules.memory import AgentRunbookCV2, CodexMemory
from memory_modules.oai_agents_sdk import OpenAISDKRunner
from tests import test_recovery_validation as fixture_helpers


REAL_RUN_EVAL_MAIN = run_eval.main


class ReaderReached(RuntimeError):
    """Stop the offline fixture at the validated strict Reader boundary."""


class FixtureRateGuard:
    def __init__(self):
        self.stop_event = threading.Event()
        self.restored = False

    async def before_request(self, request):
        raise AssertionError("HTTP is forbidden")

    def policy(self):
        return {"per_key_rpm": 40, "fixture": True}

    def summary(self):
        return {"stopped": self.stop_event.is_set(), "fixture": True}

    def restore(self):
        self.restored = True


class EnterpriseP8RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        # Reuse the provenance test's complete 211-question fixture rather than
        # making a reduced cohort that would bypass the Reader coverage gate.
        self.fixture = fixture_helpers.RecoveryValidationTest("test_partial_noncontiguous_checkpoints_validate_without_writing")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.driver = SimpleNamespace(engine=self.fixture.engine,
                                      retrieval_policy=fixture_helpers.driver.retrieval_policy)
        self.source, self.run_dir = self.fixture.source, self.fixture.run_dir
        # Native run_eval requires the earlier invocation's provenance record.
        self.fixture.write(self.fixture.runtime / "run_provenance.json",
                           {"navigation_mode": "semantic_top10", "invocations": []})
        self.enterContext(patch.object(run_eval, "main", REAL_RUN_EVAL_MAIN))
        self.enterContext(patch.object(harness, "truncate_memory_context",
                                      side_effect=lambda value, **kw: (value, 0, 0)))
        self.guards = []

        def make_guard(**kwargs):
            guard = FixtureRateGuard()
            self.guards.append(guard)
            return guard

        self.enterContext(patch.object(fresh_retrieval_rate_limit, "install", side_effect=make_guard))
        self.readers = []

        async def strict_reader(args, rows, **kwargs):
            self.readers.append((args, rows))
            raise ReaderReached("all prompts passed recovery validation")

        self.enterContext(patch.object(fresh_enterprise_reader, "generate_all_reader_outputs", strict_reader))
        self.scorer = self.enterContext(patch.object(harness, "score_prediction",
                                                   side_effect=AssertionError("Scoring forbidden")))
        self.memory = self.make_memory()
        self.enterContext(patch.object(harness, "build_memory", return_value=self.memory))
        self.calls = Counter()
        self.call_lock = threading.Lock()
        self.failed_status = None

        def run_attempt(*unused, **kwargs):
            qid = kwargs["question_id"]
            with self.call_lock:
                self.calls[qid] += 1
            if qid == "q001" and self.failed_status:
                return {"success": False, "status": self.failed_status, "detail": None, "memory_context": []}
            return {"success": True, "status": "finished", "detail": None, "memory_context": []}

        self.enterContext(patch.object(AgentRunbookCV2, "_run_query_attempt", side_effect=run_attempt))

    def make_memory(self):
        value = AgentRunbookCV2.__new__(AgentRunbookCV2)
        value.workspace_dir = self.source / "memory_workspace/shared"
        value.query_trace_dir = self.source / "query_traces"
        value._query_context_local = threading.local()
        value._reader_evidence_packet_local = threading.local()
        value.evidence_first_enabled = False
        value.cancel_event = threading.Event()
        value.codex_max_attempts = 2
        value.question_by_id = {item["id"]: item for item in self.fixture.runtime_questions}
        value.question_id_by_text = {}
        value.insert = Mock()
        return value

    def argv(self):
        argv = self.fixture.engine.source_argv(self.fixture.data, self.source)
        argv[argv.index("--openai-sdk-timeout-seconds") + 1] = "3600"
        return argv + ["--resume-prompt-build"]

    def invocation(self, name):
        path = self.run_dir / "recovery_history" / name
        path.mkdir(parents=True)
        return path

    def hooks(self):
        return (CodexMemory.query, AgentRunbookCV2._run_query_attempt, harness.as_completed,
                harness.clean_incomplete_prompt_artifacts, harness.generate_all_reader_outputs,
                fresh_enterprise_reader.validate_args, OpenAISDKRunner.run,
                AgentRunbookCV2._embed_hybrid_texts, sys.argv)

    def test_timeout_preserves_other_checkpoints_then_next_resume_only_queries_missing(self):
        self.failed_status = "attempt_timeout"
        checked = self.fixture.validate()
        original_hashes = dict(checked["checkpoint_hashes"])
        before_hooks = self.hooks()
        first = self.invocation("first")
        with self.assertRaises(deferred_timeouts.BatchTimeout) as caught:
            recovery.run_source(self.driver, checked, self.argv(), first)
        self.assertEqual(caught.exception.question_ids, ("q001",))
        self.assertEqual(self.calls["q001"], 2)
        self.assertNotIn("q000", self.calls)
        self.assertNotIn("q100", self.calls)
        self.assertEqual(len(self.calls), 209)
        self.assertEqual(len(list(self.fixture.checkpoints.glob("*.json"))), 210)
        self.assertEqual(self.readers, [])
        self.scorer.assert_not_called()
        self.assertFalse((self.source / "prompt_rows.jsonl").exists())
        self.assertEqual(self.hooks(), before_hooks)
        self.assertTrue(self.guards[-1].restored)
        self.assertFalse(self.guards[-1].stop_event.is_set())
        self.assertEqual({name: self.fixture.engine.file_hash(self.run_dir / name) for name in original_hashes}, original_hashes)

        resumed = self.fixture.validate()
        self.assertEqual(len(resumed["rows"]), 210)
        self.failed_status = None
        self.calls.clear()
        with self.assertRaises(ReaderReached):
            recovery.run_source(self.driver, resumed, self.argv(), self.invocation("second"))
        self.assertEqual(self.calls, Counter({"q001": 1}))
        self.assertEqual(len(self.readers), 1)
        args, rows = self.readers[0]
        self.assertEqual(len(rows), 211)
        self.assertEqual({row["question_id"] for row in rows}, set(resumed["cohort"]["question_ids"]))
        self.assertTrue(args.resume_prompt_build)
        self.assertEqual(args.reader_max_concurrent_requests, 8)
        self.assertEqual(self.hooks(), before_hooks)
        self.assertTrue(self.guards[-1].restored)
        self.scorer.assert_not_called()

    def test_reader_boundary_rejects_incomplete_checkpoints_even_if_called_directly(self):
        checked = self.fixture.validate()
        invoked = self.invocation("partial-reader")

        def premature_reader():
            import asyncio
            args = SimpleNamespace(domain="enterprise", model="userprofile_reader_2", reader_enable_thinking=True,
                reader_max_concurrent_requests=8, max_completion_tokens=20000, timeout_seconds=450.0,
                base_url="https://fixture.invalid", output_dir=str(self.source), resume_prompt_build=True)
            asyncio.run(harness.generate_all_reader_outputs(args, list(checked["rows"].values())))

        with patch.object(run_eval, "main", side_effect=premature_reader), \
             self.assertRaisesRegex(RuntimeError, "all 211 complete prompt checkpoints"):
            recovery.run_source(self.driver, checked, self.argv(), invoked)
        self.assertEqual(self.readers, [])
        self.assertTrue(self.guards[-1].restored)

    def test_cleanup_archives_failed_directory_and_preserves_shared_checkpoint_image(self):
        traces = self.source / "query_traces"
        failed = traces / "q001"
        failed.mkdir(parents=True)
        (failed / "error.json").write_text("original failure diagnostic")
        completed = traces / "q000"
        completed.mkdir()
        (completed / "complete.json").write_text("completed trace")
        workspace = self.source / "memory_workspace"
        image = workspace / "shared/trajectories/trace/frame.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"saved image pixels")
        transient = workspace / "shared/incomplete.json"
        transient.write_text("incomplete workspace metadata")
        image_hash = self.fixture.engine.file_hash(image)
        invocation = self.invocation("cleanup")
        original = harness.clean_incomplete_prompt_artifacts
        restore = recovery.preserve_cleanup(harness, self.source, invocation, {image: image_hash})
        try:
            harness.clean_incomplete_prompt_artifacts(root=traces, pending_question_ids={"q001"},
                                                      expected_question_ids={"q000", "q001"})
            harness.clean_incomplete_prompt_artifacts(root=workspace, pending_question_ids={"shared"},
                                                      expected_question_ids={"shared"})
        finally:
            restore()
        self.assertIs(harness.clean_incomplete_prompt_artifacts, original)
        self.assertFalse(failed.exists())
        self.assertEqual((invocation / "retired_artifacts/query_traces/q001/error.json").read_text(),
                         "original failure diagnostic")
        self.assertEqual((completed / "complete.json").read_text(), "completed trace")
        self.assertEqual(image.read_bytes(), b"saved image pixels")
        self.assertEqual(self.fixture.engine.file_hash(image), image_hash)
        self.assertFalse(transient.exists())
        self.assertEqual((invocation / "retired_artifacts/memory_workspace/shared/incomplete.json").read_text(),
                         "incomplete workspace metadata")
        self.assertEqual(len(json.loads((invocation / "retired_artifacts.json").read_text())), 2)

    def test_fatal_rate_limit_restores_hooks_and_prevents_reader(self):
        self.failed_status = "rate_limit_error"
        before = self.hooks()
        with self.assertRaises((RuntimeError, KeyboardInterrupt)):
            recovery.run_source(self.driver, self.fixture.validate(), self.argv(), self.invocation("fatal"))
        self.assertEqual(self.readers, [])
        self.assertEqual(self.hooks(), before)
        self.assertTrue(self.guards[-1].stop_event.is_set())
        self.assertTrue(self.guards[-1].restored)
        self.assertFalse((self.fixture.checkpoints / "000001.json").exists())

    def test_cleanup_pins_relative_symlink_pixels_before_moving_shared_workspace(self):
        workspace = self.source / "memory_workspace"
        image = workspace / "shared/trajectories/trace/frame.png"
        image.parent.mkdir(parents=True)
        image.symlink_to(os.path.relpath(self.fixture.evidence_image, image.parent))
        self.assertTrue(image.is_symlink())
        expected_pixels = self.fixture.evidence_image.read_bytes()
        expected_hash = self.fixture.engine.file_hash(image)
        relative_target = os.readlink(image)
        invocation = self.invocation("symlink-cleanup")
        restore = recovery.preserve_cleanup(harness, self.source, invocation, {image: expected_hash})
        try:
            harness.clean_incomplete_prompt_artifacts(root=workspace, pending_question_ids={"shared"},
                                                      expected_question_ids={"shared"})
        finally:
            restore()
        archived = invocation / "retired_artifacts/memory_workspace/shared/trajectories/trace/frame.png"
        self.assertTrue(archived.is_symlink())
        self.assertEqual(os.readlink(archived), relative_target)
        self.assertFalse(archived.exists(), "Fixture must exercise a link broken by moving its parent")
        self.assertFalse(image.is_symlink())
        self.assertEqual(image.read_bytes(), expected_pixels)
        self.assertEqual((invocation / "pinned_images" / expected_hash).read_bytes(), expected_pixels)
        self.assertEqual(self.fixture.evidence_image.read_bytes(), expected_pixels)

    def test_partial_adapter_install_failure_restores_preceding_adapters(self):
        before = self.hooks()
        with patch.object(fresh_embedding_parallel, "install", side_effect=RuntimeError("fixture installation failed")), \
             self.assertRaisesRegex(RuntimeError, "fixture installation failed"):
            recovery.run_source(self.driver, self.fixture.validate(), self.argv(), self.invocation("install-failed"))
        self.assertEqual(self.hooks(), before)
        self.assertTrue(self.guards[-1].restored)
        self.assertEqual(self.readers, [])

    def test_a_restore_error_does_not_skip_other_restorers(self):
        before = self.hooks()
        real_install = fresh_embedding_parallel.install

        def install_with_failing_restore():
            original_restore = real_install()

            def restore():
                original_restore()
                raise RuntimeError("fixture restore failed")

            return restore

        with patch.object(fresh_embedding_parallel, "install", side_effect=install_with_failing_restore), \
             patch.object(run_eval, "main", side_effect=RuntimeError("fixture source failed")), \
             self.assertRaisesRegex(RuntimeError, "fixture restore failed"):
            recovery.run_source(self.driver, self.fixture.validate(), self.argv(), self.invocation("restore-failed"))
        self.assertEqual(self.hooks(), before)
        self.assertTrue(self.guards[-1].restored)
        self.assertEqual(self.readers, [])

    def test_execute_records_timeout_and_never_starts_correction_stages(self):
        checked = self.fixture.validate()
        old_manifest = (self.run_dir / "fresh_manifest.json").read_bytes()
        timeout = deferred_timeouts.BatchTimeout(["q001"])
        with patch.object(recovery, "run_source", side_effect=timeout) as run_source, \
             patch.object(recovery, "own_hashes", return_value={"recovery": "fixture"}), \
             patch.object(fresh_enterprise_stages, "run_stage") as stages, \
             self.assertRaises(deferred_timeouts.BatchTimeout):
            recovery.execute(self.driver, checked, self.run_dir, 3600)
        stages.assert_not_called()
        run_source.assert_called_once()
        used_argv = run_source.call_args.args[2]
        self.assertIn("--resume-prompt-build", used_argv)
        self.assertEqual(used_argv[used_argv.index("--openai-sdk-timeout-seconds") + 1], "3600")
        manifest = json.loads((self.run_dir / "recovery_manifest.json").read_text())
        self.assertEqual(manifest["outcome"], "interrupted")
        self.assertEqual(manifest["error_type"], "BatchTimeout")
        self.assertEqual(manifest["deferred_timeout_question_ids"], ["q001"])
        self.assertEqual(manifest["stages"], {})
        self.assertEqual((self.run_dir / "fresh_manifest.json").read_bytes(), old_manifest)
        invocation = Path(manifest["invocation_dir"])
        self.assertEqual((invocation / "previous_metadata/fresh_manifest.json").read_bytes(), old_manifest)


if __name__ == "__main__":
    unittest.main()
