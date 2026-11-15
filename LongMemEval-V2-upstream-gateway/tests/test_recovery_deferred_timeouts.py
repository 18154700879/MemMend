"""Offline tests for deferred per-question retrieval timeouts."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from enterprise_p8_recovery_code import deferred_timeouts as gate
from evaluation import harness
from memory_modules.memory import AgentRunbookCV2, CodexMemory


def attempt(status="finished", *, success=True, context=None):
    return {"success": success, "status": status, "detail": None,
            "memory_context": [] if context is None else context}


class DeferredTimeoutsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.stack.enter_context(redirect_stdout(self.stdout))
        self.stack.enter_context(redirect_stderr(self.stderr))
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.stack.close)

    def memory(self, cls=AgentRunbookCV2):
        value = cls.__new__(cls)
        value.workspace_dir = self.root
        value.query_trace_dir = self.root / "traces"
        value._query_context_local = threading.local()
        value._reader_evidence_packet_local = threading.local()
        value.evidence_first_enabled = False
        value.cancel_event = threading.Event()
        value.codex_max_attempts = 2
        value.question_by_id = {qid: {"question": qid} for qid in ("one", "two", "three")}
        value.question_id_by_text = {qid: qid for qid in value.question_by_id}
        return value

    def install(self, side_effect, *, callback=None):
        mocked = self.stack.enter_context(patch.object(AgentRunbookCV2, "_run_query_attempt", side_effect=side_effect))
        restore = gate.install(on_failure=callback, log_path=self.root / "timeouts.jsonl")
        self.stack.callback(restore)
        return mocked

    def item(self, qid="one"):
        return {"question_id": qid, "question_text": qid, "question_image": None,
                "question_type": "static-environment", "question_item": {"question": qid},
                "eval_name": "fixture", "stream_index": ["one", "two", "three"].index(qid)}

    def checkpoint(self, memory, qid="one"):
        return harness.build_and_checkpoint_prompt_row(
            self.item(qid), haystack_ids=[], memory=memory, system_prompt="fixture",
            memory_context_max_tokens=100, checkpoint_dir=self.root / "checkpoints",
            run_fingerprint="fixture",
        )

    def test_exhausted_timeout_never_checkpoints_or_cancels(self):
        memory, callback = self.memory(), Mock()
        mocked = self.install([attempt("attempt_timeout", success=False)] * 2, callback=callback)
        post_query = self.stack.enter_context(patch.object(memory, "post_query_hook"))
        with self.assertRaises(gate.QueryTimeout) as caught:
            self.checkpoint(memory)
        self.assertEqual(vars(caught.exception), {"question_id": "one", "status": "attempt_timeout", "attempts": 2})
        self.assertFalse((self.root / "checkpoints").exists())
        self.assertFalse(memory.cancel_event.is_set())
        self.assertEqual(mocked.call_count, 2)
        post_query.assert_not_called()
        callback.assert_not_called()

    def test_recovered_timeout_successfully_checkpoints_empty_evidence(self):
        memory, callback = self.memory(), Mock()
        mocked = self.install([attempt("attempt_timeout", success=False), attempt()], callback=callback)
        self.stack.enter_context(patch.object(harness, "truncate_memory_context", return_value=([], 0, 0)))
        row = self.checkpoint(memory)
        self.assertEqual(row["memory_context"], [])
        self.assertTrue((self.root / "checkpoints/000000.json").is_file())
        self.assertEqual(mocked.call_count, 2)
        self.assertFalse(memory.cancel_event.is_set())
        callback.assert_not_called()

    def test_real_harness_finishes_other_workers_then_stops_before_reader(self):
        memory, callback = self.memory(), Mock()
        finished_timeout = threading.Event()
        calls = {qid: 0 for qid in memory.question_by_id}
        lock = threading.Lock()

        def run(*unused, **kwargs):
            qid = kwargs["question_id"]
            with lock:
                calls[qid] += 1
                count = calls[qid]
            if qid == "one":
                if count == 2:
                    finished_timeout.set()
                return attempt("attempt_timeout", success=False)
            self.assertTrue(finished_timeout.wait(timeout=3))
            return attempt()

        self.install(run, callback=callback)
        self.stack.enter_context(patch.object(harness, "build_memory", return_value=memory))
        self.stack.enter_context(patch.object(harness, "truncate_memory_context", return_value=([], 0, 0)))
        reader = self.stack.enter_context(patch.object(harness, "generate_all_reader_outputs"))
        scorer = self.stack.enter_context(patch.object(harness, "score_prediction"))
        questions = [{"id": qid, "question_type": "static-environment", "question": qid,
                      "eval_function": "fixture", "answer": "gold never sent"} for qid in calls]
        for name, content in {
            "questions.json": questions,
            "haystack.json": {qid: [] for qid in calls},
            "trajectories.json": [],
            "memory.json": {"memory_type": "agentrunbook_c_v2", "memory_params": {}},
        }.items():
            (self.root / name).write_text(json.dumps(content))
        output = self.root / "run"
        argv = ["harness", "--domain", "enterprise", "--output-dir", str(output),
                "--questions-path", str(self.root / "questions.json"),
                "--haystack-path", str(self.root / "haystack.json"),
                "--trajectories-path", str(self.root / "trajectories.json"),
                "--memory-config-path", str(self.root / "memory.json"),
                "--model", "fixture-reader", "--base-url", "https://fixture.invalid",
                "--prompt-build-max-workers", "2"]
        with patch.object(sys, "argv", argv), self.assertRaises(gate.BatchTimeout) as caught:
            harness.main()
        self.assertEqual(caught.exception.question_ids, ("one",))
        self.assertEqual(calls, {"one": 2, "two": 1, "three": 1})
        checkpoints = sorted((output / "prompt_row_checkpoints").glob("*.json"))
        self.assertEqual([json.loads(p.read_text())["question_id"] for p in checkpoints], ["two", "three"])
        self.assertFalse((output / "prompt_rows.jsonl").exists())
        self.assertFalse((output / "per_question.jsonl").exists())
        reader.assert_not_called()
        scorer.assert_not_called()
        callback.assert_not_called()
        self.assertFalse(memory.cancel_event.is_set())
        logs = [json.loads(line) for line in (self.root / "timeouts.jsonl").read_text().splitlines()]
        self.assertEqual(logs, [{"question_id": "one", "status": "attempt_timeout", "attempts": 2}])
        self.assertIn("[retrieval-deferred]", self.stderr.getvalue())
        self.assertNotIn("gold never sent", (self.root / "timeouts.jsonl").read_text())

    def test_nonshared_checkpoint_also_rejects_timeout(self):
        memory = self.memory()
        self.install([attempt("attempt_timeout", success=False)] * 2)
        self.stack.enter_context(patch.object(harness, "build_memory", return_value=memory))
        with self.assertRaises(gate.QueryTimeout):
            harness.build_prompt_row_with_per_question_memory(
                self.item(), haystack_ids=[], memory_config={"memory_type": "agentrunbook_c_v2", "memory_params": {}},
                trajectories={}, trajectories_path=str(self.root / "trajectories.jsonl"),
                workspace_dir=self.root / "workspace", query_trace_dir=self.root / "traces",
                system_prompt="fixture", memory_context_max_tokens=100,
                reader_temperature=.6, reader_top_p=.95, cancel_event=memory.cancel_event,
                checkpoint_dir=self.root / "checkpoints", run_fingerprint="fixture",
            )
        self.assertFalse((self.root / "checkpoints").exists())
        self.assertFalse(memory.cancel_event.is_set())

    def test_rate_limit_remains_fatal_and_stops_queued_queries(self):
        memory, callback = self.memory(), Mock()
        mocked = self.install([attempt("rate_limit_error", success=False)] * 2, callback=callback)
        with self.assertRaises(gate.RetrievalServiceFailure) as caught:
            memory.query("one")
        self.assertEqual(caught.exception.status, "rate_limit_error")
        with self.assertRaises(gate.RetrievalServiceFailure):
            memory.query("two")
        self.assertEqual(mocked.call_count, 2)
        self.assertTrue(memory.cancel_event.is_set())
        callback.assert_called_once_with()

    def test_recovered_rate_limit_does_not_cancel_or_defer(self):
        memory, callback = self.memory(), Mock()
        self.install([attempt("rate_limit_error", success=False), attempt()], callback=callback)
        self.assertEqual(memory.query("one"), [])
        callback.assert_not_called()
        self.assertFalse(memory.cancel_event.is_set())

    def test_timeout_collector_yields_other_errors_to_original_harness(self):
        self.install([])
        failed, success = Future(), Future()
        failed.set_exception(ValueError("fixture error"))
        success.set_result("ok")
        completed = list(harness.as_completed([failed, success]))
        self.assertEqual(set(completed), {failed, success})
        self.assertEqual((self.root / "timeouts.jsonl").read_text(), "")

    def test_batch_timeout_lists_all_deferred_questions(self):
        self.install([])
        futures = []
        for qid in ("two", "one"):
            future = Future()
            future.set_exception(gate.QueryTimeout(question_id=qid, status="attempt_timeout", attempts=2))
            futures.append(future)
        yielded = []
        with self.assertRaises(gate.BatchTimeout) as caught:
            for future in harness.as_completed(futures):
                yielded.append(future)
        self.assertEqual(yielded, [])
        self.assertEqual(caught.exception.question_ids, ("one", "two"))
        self.assertEqual(len((self.root / "timeouts.jsonl").read_text().splitlines()), 2)

    def test_restore_is_idempotent_and_only_patches_harness_iterator(self):
        import asyncio
        import concurrent.futures
        before = (CodexMemory.query, AgentRunbookCV2._run_query_attempt, harness.as_completed,
                  concurrent.futures.as_completed, asyncio.as_completed)
        restore = gate.install(on_failure=None, log_path=self.root / "restore.jsonl")
        try:
            self.assertIs(concurrent.futures.as_completed, before[3])
            self.assertIs(asyncio.as_completed, before[4])
            with self.assertRaisesRegex(RuntimeError, "already installed"):
                gate.install(on_failure=None, log_path=self.root / "nested.jsonl")
        finally:
            restore()
            restore()
        self.assertEqual((CodexMemory.query, AgentRunbookCV2._run_query_attempt, harness.as_completed,
                          concurrent.futures.as_completed, asyncio.as_completed), before)

    def test_existing_diagnostic_log_is_not_overwritten(self):
        log = self.root / "existing.jsonl"
        log.write_text("previous invocation")
        with self.assertRaises(FileExistsError):
            gate.install(on_failure=None, log_path=log)
        self.assertEqual(log.read_text(), "previous invocation")
        # A failed install must not leave the adapter marked active.
        restore = gate.install(on_failure=None, log_path=self.root / "new.jsonl")
        restore()


if __name__ == "__main__":
    unittest.main()
