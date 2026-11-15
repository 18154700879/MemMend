"""Exercise Web recovery timeout deferral in the real prompt-build loop.

The Agent attempt and Reader are replaced with local sentinels.  Harness
checkpoint writing, concurrent prompt workers, and the deferred-timeout hook
run unchanged, without credentials or network access.
"""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch


PROJECT = Path(__file__).resolve().parents[1]
FROZEN = PROJECT / "web_fresh_v21_medium_p8_rpm40_code"
sys.path.insert(0, str(FROZEN))
sys.path.insert(1, str(PROJECT))

from evaluation import harness
from evaluation.prompt_checkpoints import build_prompt_manifest
from memory_modules.memory import AgentRunbookCV2
from web_medium_p8_recovery_code import deferred_timeouts


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class DeferredTimeoutIntegrationTests(unittest.TestCase):
    def test_parallel_timeout_retains_success_and_stops_before_reader(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch("memory_modules.credential_pool.load_credentials",
                                side_effect=AssertionError("Credentials forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        source = root / "00_source"
        source.mkdir()

        success_id, timeout_id = "00000001", "00000002"
        questions = [
            {"id": qid, "domain": "web", "question": f"Web question {qid}",
             "question_type": "static-environment", "eval_function": "llm_gotchas_checker",
             "answer": "fixture answer"}
            for qid in (success_id, timeout_id)
        ]
        haystack = {qid: ["trajectory"] for qid in (success_id, timeout_id)}
        config = {"memory_type": "agentrunbook_c_v2", "memory_params": {}}
        questions_path = root / "questions.json"
        haystack_path = root / "haystack.json"
        trajectories_path = root / "trajectories.jsonl"
        config_path = root / "memory_config.json"
        write_json(questions_path, questions)
        write_json(haystack_path, haystack)
        write_json(trajectories_path, {"id": "trajectory", "domain": "web", "states": []})
        write_json(config_path, config)
        prompt_manifest = build_prompt_manifest(
            domain="web", questions=questions, haystack=haystack,
            trajectories_path=trajectories_path, memory_config=config,
            system_prompt=harness.get_system_prompt("web"),
            shuffle_questions_seed=None, memory_context_max_tokens=200000)
        write_json(source / "prompt_build_manifest.json", prompt_manifest)

        memory = AgentRunbookCV2.__new__(AgentRunbookCV2)
        memory.workspace_dir = source / "memory_workspace/shared"
        memory.workspace_dir.mkdir(parents=True)
        memory.query_trace_dir = source / "query_traces"
        memory._query_context_local = threading.local()
        memory._reader_evidence_packet_local = threading.local()
        memory.evidence_first_enabled = False
        memory.cancel_event = threading.Event()
        memory.codex_max_attempts = 2
        memory.question_by_id = {question["id"]: question for question in questions}
        memory.question_id_by_text = {}
        memory.insert = Mock()
        attempts = Counter()
        fatal_notifications: list[str] = []

        def attempt(*unused, **kwargs):
            qid = kwargs["question_id"]
            attempts[qid] += 1
            if qid == timeout_id:
                return {"success": False, "status": "attempt_timeout",
                        "detail": "synthetic whole-agent timeout", "memory_context": []}
            return {"success": True, "status": "finished", "detail": None,
                    "memory_context": [{"type": "text", "value": "fresh Web evidence"}]}

        argv = [
            "evaluation.harness", "--domain", "web", "--questions-path", str(questions_path),
            "--haystack-path", str(haystack_path), "--trajectories-path", str(trajectories_path),
            "--memory-config-path", str(config_path), "--output-dir", str(source),
            "--model", "userprofile_reader_2", "--base-url", "https://example.invalid/v1",
            "--evaluator-base-url", "https://example.invalid/v1",
            "--prompt-build-max-workers", "2", "--resume-prompt-build",
        ]
        reader = AsyncMock(side_effect=AssertionError("Reader started before all checkpoints existed"))
        original_query = AgentRunbookCV2.__mro__[1].query
        original_as_completed = harness.as_completed
        log = root / "deferred_timeouts.jsonl"
        with patch.object(harness, "build_memory", return_value=memory), \
             patch.object(harness, "truncate_memory_context",
                          side_effect=lambda value, **kwargs: (value, len(value), len(value))), \
             patch.object(AgentRunbookCV2, "_run_query_attempt", side_effect=attempt), \
             patch.object(harness, "generate_all_reader_outputs", reader), \
             patch.object(sys, "argv", argv), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            restore = deferred_timeouts.install(
                on_failure=lambda: fatal_notifications.append("fatal"), log_path=log)
            try:
                with self.assertRaises(deferred_timeouts.BatchTimeout) as caught:
                    harness.main()
            finally:
                restore()

        self.assertEqual(caught.exception.question_ids, (timeout_id,))
        self.assertEqual(attempts, Counter({success_id: 1, timeout_id: 2}))
        self.assertEqual(fatal_notifications, [])
        self.assertEqual(reader.await_count, 0)
        self.assertIs(AgentRunbookCV2.__mro__[1].query, original_query)
        self.assertIs(harness.as_completed, original_as_completed)
        checkpoints = source / "prompt_row_checkpoints"
        success = json.loads((checkpoints / "000000.json").read_text(encoding="utf-8"))
        self.assertEqual(success["question_id"], success_id)
        self.assertEqual(success["run_fingerprint"], prompt_manifest["fingerprint"])
        self.assertFalse((checkpoints / "000001.json").exists())
        self.assertFalse((source / "prompt_rows.jsonl").exists())
        self.assertFalse((source / "fresh_reader_outputs.jsonl").exists())
        self.assertFalse((source / "per_question.jsonl").exists())
        self.assertEqual(json.loads(log.read_text(encoding="utf-8"))["question_id"], timeout_id)


if __name__ == "__main__":
    unittest.main()
