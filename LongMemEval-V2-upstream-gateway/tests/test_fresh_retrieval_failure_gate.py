"""The fresh retrieval gate exercises frozen query/checkpoint code offline."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from evaluation import fresh_retrieval_failure_gate as gate
from evaluation import harness
from memory_modules.agentrunbook_c_v2 import AgentRunbookCV2
from memory_modules.codex import CodexMemory


def attempt(status="finished", *, success=True, memory_context=None):
    return {"success": success, "status": status, "detail": None,
            "memory_context": [] if memory_context is None else memory_context}


class FreshRetrievalFailureGateTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(redirect_stderr(io.StringIO()))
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
        value.question_by_id = {qid: {"question": qid} for qid in ("one", "two")}
        value.question_id_by_text = {qid: qid for qid in value.question_by_id}
        return value

    def install(self, side_effect, *, callback=None):
        mocked = self.stack.enter_context(patch.object(AgentRunbookCV2, "_run_query_attempt", side_effect=side_effect))
        restore = gate.install(on_failure=callback)
        self.stack.callback(restore)
        return mocked

    def item(self):
        return {"question_id": "one", "question_text": "one", "question_image": None,
                "question_type": "string", "question_item": {"question": "one"},
                "eval_name": "fixture", "stream_index": 0}

    def shared_checkpoint(self, memory):
        return harness.build_and_checkpoint_prompt_row(
            self.item(), haystack_ids=[], memory=memory, system_prompt="fixture",
            memory_context_max_tokens=100, checkpoint_dir=self.root / "checkpoints",
            run_fingerprint="fixture",
        )

    def test_exhausted_429_aborts_before_shared_checkpoint_and_post_query(self):
        memory = self.memory()
        callback = Mock()
        mocked = self.install([attempt("rate_limit_error", success=False)] * 2, callback=callback)
        checkpoint = self.stack.enter_context(patch.object(harness, "write_prompt_checkpoint"))
        post_query = self.stack.enter_context(patch.object(memory, "post_query_hook"))
        with self.assertRaises(gate.RetrievalServiceFailure) as caught:
            self.shared_checkpoint(memory)
        self.assertEqual((caught.exception.question_id, caught.exception.status, caught.exception.attempts),
                         ("one", "rate_limit_error", 2))
        self.assertEqual(mocked.call_count, 2)
        checkpoint.assert_not_called()
        post_query.assert_not_called()
        callback.assert_called_once_with()
        self.assertTrue(memory.cancel_event.is_set())
        self.assertEqual(memory.get_query_context(), {})

    def test_exhausted_429_aborts_before_nonshared_checkpoint(self):
        memory = self.memory()
        self.install([attempt("rate_limit_error", success=False)] * 2)
        self.stack.enter_context(patch.object(harness, "build_memory", return_value=memory))
        self.stack.enter_context(patch.object(memory, "configure_runtime"))
        checkpoint = self.stack.enter_context(patch.object(harness, "write_prompt_checkpoint"))
        compact = self.stack.enter_context(patch.object(harness, "compact_nonshared_memory_workspace"))
        with self.assertRaises(gate.RetrievalServiceFailure):
            harness.build_prompt_row_with_per_question_memory(
                self.item(), haystack_ids=[], memory_config={"memory_type": "agentrunbook_c_v2", "memory_params": {}},
                trajectories={}, trajectories_path=str(self.root / "trajectories.jsonl"),
                workspace_dir=self.root / "workspace", query_trace_dir=self.root / "traces",
                system_prompt="fixture", memory_context_max_tokens=100,
                reader_temperature=.6, reader_top_p=.95, cancel_event=memory.cancel_event,
                checkpoint_dir=self.root / "checkpoints", run_fingerprint="fixture",
            )
        compact.assert_not_called()
        checkpoint.assert_not_called()

    def test_recovered_429_with_successful_empty_evidence_can_checkpoint(self):
        memory = self.memory()
        callback = Mock()
        mocked = self.install([attempt("rate_limit_error", success=False), attempt()], callback=callback)
        checkpoint = self.stack.enter_context(patch.object(harness, "write_prompt_checkpoint"))
        self.stack.enter_context(patch.object(harness, "truncate_memory_context", return_value=([], 0, 0)))
        row = self.shared_checkpoint(memory)
        self.assertEqual(row["memory_context"], [])
        self.assertEqual(mocked.call_count, 2)
        checkpoint.assert_called_once()
        callback.assert_not_called()
        self.assertFalse(memory.cancel_event.is_set())

    def test_successful_evidence_and_nonservice_failures_retain_frozen_behavior(self):
        contexts = [{"type": "text", "value": "evidence"}]
        memory = self.memory()
        callback = Mock()
        mocked = self.install([attempt(memory_context=contexts),
                               attempt("invalid_json", success=False),
                               attempt("invalid_json", success=False)], callback=callback)
        self.assertEqual(memory.query("one"), contexts)
        self.assertEqual(memory.query("two"), [])
        self.assertEqual(mocked.call_count, 3)
        callback.assert_not_called()
        self.assertFalse(memory.cancel_event.is_set())

    def test_first_failure_stops_new_queries_and_signals_limiter_once(self):
        first, pending = self.memory(), self.memory()
        stop_event = threading.Event()
        callback = Mock(side_effect=stop_event.set)
        mocked = self.install([attempt("rate_limit_error", success=False)] * 2, callback=callback)
        with self.assertRaises(gate.RetrievalServiceFailure):
            first.query("one")
        with self.assertRaises(gate.RetrievalServiceFailure):
            pending.query("two")
        self.assertEqual(mocked.call_count, 2)
        self.assertTrue(stop_event.is_set())
        self.assertTrue(pending.cancel_event.is_set())
        callback.assert_called_once_with()

    def test_other_exhausted_service_errors_also_abort(self):
        for status in sorted(gate.SERVICE_FAILURE_STATUSES - {"rate_limit_error"}):
            with self.subTest(status=status):
                memory = self.memory()
                with patch.object(AgentRunbookCV2, "_run_query_attempt", return_value=attempt(status, success=False)):
                    restore = gate.install()
                    try:
                        with self.assertRaises(gate.RetrievalServiceFailure) as caught:
                            memory.query("one")
                        self.assertEqual(caught.exception.status, status)
                        self.assertTrue(memory.cancel_event.is_set())
                    finally:
                        restore()

    def test_shared_memory_threads_keep_attempt_results_separate(self):
        memory = self.memory()
        barrier = threading.Barrier(2)
        calls = {"one": 0, "two": 0}
        lock = threading.Lock()

        def run(*unused, **kwargs):
            qid = kwargs["question_id"]
            with lock:
                calls[qid] += 1
                count = calls[qid]
            if count == 1:
                barrier.wait(timeout=3)
            if qid == "one" and count == 1:
                return attempt("rate_limit_error", success=False)
            return attempt()

        self.install(run)
        with ThreadPoolExecutor(max_workers=2) as executor:
            outputs = list(executor.map(memory.query, ["one", "two"]))
        self.assertEqual(outputs, [[], []])
        self.assertEqual(calls, {"one": 2, "two": 1})
        self.assertFalse(memory.cancel_event.is_set())

    def test_other_codex_backends_are_not_changed(self):
        memory = self.memory(CodexMemory)
        callback = Mock()
        self.install([], callback=callback)
        with patch.object(CodexMemory, "_run_query_attempt", return_value=attempt("rate_limit_error", success=False)):
            self.assertEqual(memory.query("one"), [])
        callback.assert_not_called()
        self.assertFalse(memory.cancel_event.is_set())

    def test_interruption_remains_interruption(self):
        memory = self.memory()
        callback = Mock()
        self.install([attempt("interrupted", success=False)], callback=callback)
        with self.assertRaises(KeyboardInterrupt):
            memory.query("one")
        callback.assert_not_called()

    def test_restore_is_idempotent_and_nested_install_is_rejected(self):
        query, run_attempt = CodexMemory.query, AgentRunbookCV2._run_query_attempt
        restore = gate.install()
        try:
            with self.assertRaisesRegex(RuntimeError, "already installed"):
                gate.install()
        finally:
            restore()
            restore()
        self.assertIs(CodexMemory.query, query)
        self.assertIs(AgentRunbookCV2._run_query_attempt, run_attempt)


if __name__ == "__main__":
    unittest.main()
