"""Offline recovery checks: no resampling, explicit reuse and fixed boundaries."""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import run_abstention_v15 as frozen


def frozen_state():
    return (frozen.engine.METHOD, frozen.engine.LAUNCHER, frozen.engine.FrozenInput,
            frozen.engine.request_job, frozen.engine.run, frozen.engine.payload_sha256)


FROZEN_STATE = frozen_state()

import run_abstention_v15_recovery as runner


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            self.enterContext(patch.object(runner.engine, name, side_effect=AssertionError(name + " forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.old_root, self.new_root = self.root / "old", self.root / "new"
        self.job = {"question_id": "q", "input_sha256": "original-input", "messages": [{"role": "user", "content": "question"}],
                    "skip_status": None, "candidate_final": "current"}
        self.context = SimpleNamespace(domain="enterprise", recovery_root=self.old_root, recovery_fingerprint="old-fingerprint",
            recovery_files={}, recovery_stages={}, recoverable_generation_ids=set())
        self.set_stage("generation", "ok")

    def set_stage(self, phase, status, *, error=None, http=200):
        directory = self.old_root / phase / "enterprise/q"
        result_path = directory / "result.json"
        result = {"domain": "enterprise", "question_id": "q", "phase": phase, "run_fingerprint": "old-fingerprint",
            "input_sha256": self.job["input_sha256"], "status": "proposal" if status == "ok" else "failed",
            "answer": "new answer" if status == "ok" else None, "timestamp_utc": "2026-09-21T01:00:00+00:00"}
        if status != "ok":
            result["transport_status"] = status
        terminal = {"status": status, "error_type": error, "transport": {"http_status": http, "complete": status == "ok"}}
        runner._write_json(result_path, result)
        attempt_path = directory / "attempt_000001.json"
        runner._write_json(attempt_path, terminal)
        self.context.recovery_files = runner.engine.tree_hashes(self.old_root)
        stage = {"job": copy.deepcopy(self.job), "result": result, "result_path": result_path,
            "attempt_paths": [attempt_path], "terminal": terminal, "recoverable": runner.network_failure(terminal)}
        self.context.recovery_stages[phase, "q"] = stage
        if phase == "generation" and stage["recoverable"]:
            self.context.recoverable_generation_ids.add("q")
        return stage

    def call(self, phase="generation", job=None):
        return asyncio.run(runner.request_job(phase, self.context, self.job if job is None else job,
                                             self.new_root, "new-fingerprint", {}))

    def test_private_import_does_not_mutate_frozen_runner_or_prompt_method(self):
        self.assertEqual(frozen_state(), FROZEN_STATE)
        self.assertIsNot(runner.engine, frozen.engine)
        self.assertEqual(runner.protocol.METHOD, frozen.METHOD)
        self.assertNotEqual(runner.METHOD, runner.protocol.METHOD)
        self.assertEqual(runner.engine.LAUNCHER, "run_abstention_v15_recovery.py")

    def test_only_observed_network_failure_types_are_recoverable(self):
        for error, http in (("APIConnectionError", None), ("ReadError", 200)):
            event = {"status": "request_failed", "error_type": error, "transport": {"http_status": http, "complete": False}}
            self.assertTrue(runner.network_failure(event))
            event["status"] = "output_token_limit"
            self.assertFalse(runner.network_failure(event))
        for event in (None, {"status": "ok"}, {"status": "request_failed", "error_type": "AuthenticationError"},
                      {"status": "request_failed", "error_type": "APIConnectionError", "transport": {"http_status": 429}},
                      {"status": "request_failed", "error_type": "ReadError", "transport": {"http_status": 200, "complete": True}}):
            self.assertFalse(runner.network_failure(event))

    def test_completed_generation_has_receipt_but_no_new_http_attempt(self):
        before = runner.engine.tree_hashes(self.old_root)
        with patch.object(runner, "_base_request_job", side_effect=AssertionError("Unexpected request/resample")):
            result = self.call()
        self.assertEqual(result["answer"], "new answer")
        self.assertEqual(result["run_fingerprint"], "new-fingerprint")
        directory = self.new_root / "generation/enterprise/q"
        receipt = runner.engine.read_json(directory / "reuse_receipt.json")
        self.assertIs(receipt["new_model_request"], False)
        self.assertEqual(receipt["source_transport_status"], "ok")
        self.assertEqual(result["reuse_receipt_sha256"], runner.engine.file_sha256(directory / "reuse_receipt.json"))
        self.assertFalse(list(directory.glob("attempt_*.json")))
        self.assertEqual(runner.engine.tree_hashes(self.old_root), before)
        self.assertEqual(self.call(), result)  # Actual inherited resume reads it without a client.
        runner._write_json(directory / "result.json", {**result, "answer": "altered answer"})
        with self.assertRaisesRegex(RuntimeError, "reused result differs"):
            self.call()

    def test_output_limit_is_reused_and_never_resampled(self):
        self.set_stage("generation", "output_token_limit")
        with patch.object(runner, "_base_request_job", side_effect=AssertionError("Length must remain frozen")):
            result = self.call()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["transport_status"], "output_token_limit")
        self.assertIsNone(result["answer"])

    def test_connection_and_stream_read_failures_each_get_one_new_call(self):
        for error, http in (("APIConnectionError", None), ("ReadError", 200)):
            with self.subTest(error=error):
                self.set_stage("generation", "request_failed", error=error, http=http)
                with patch.object(runner, "_base_request_job", new=AsyncMock(return_value={"status": "proposal"})) as request:
                    self.call()
                    request.assert_awaited_once()
                    self.assertEqual(request.await_args.args[2]["messages"], self.job["messages"])
                self.assertFalse((self.new_root / "generation/enterprise/q/reuse_receipt.json").exists())

    def test_generation_prompt_cannot_change_even_on_failure(self):
        self.set_stage("generation", "request_failed", error="ReadError")
        changed = {**self.job, "messages": [{"role": "user", "content": "changed question"}]}
        with patch.object(runner, "_base_request_job", new=AsyncMock()) as request:
            with self.assertRaisesRegex(RuntimeError, "must not alter"):
                self.call(job=changed)
            request.assert_not_awaited()

    def test_selection_can_change_only_after_recoverable_generation(self):
        self.set_stage("selection", "request_failed", error="APIConnectionError", http=None)
        changed = {**self.job, "input_sha256": "new-proposal-input", "messages": [{"role": "user", "content": "current plus new proposal"}]}
        with self.assertRaisesRegex(RuntimeError, "Selection changed without"):
            self.call("selection", changed)
        self.context.recoverable_generation_ids.add("q")
        with patch.object(runner, "_base_request_job", new=AsyncMock(return_value={"status": "selected"})) as request:
            self.call("selection", changed)
            request.assert_awaited_once()

    def test_changed_source_and_changed_resume_receipt_are_rejected(self):
        source_path = self.context.recovery_stages["generation", "q"]["result_path"]
        original = source_path.read_text()
        source_path.write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "Frozen result changed"):
            self.call()
        source_path.write_text(original)
        self.call()
        receipt = self.new_root / "generation/enterprise/q/reuse_receipt.json"
        receipt.write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "reuse receipt differs"):
            self.call()
        context = object.__new__(runner.FrozenInput)
        context.recovery_root, context.recovery_files = self.old_root, dict(self.context.recovery_files)
        with patch.object(runner._BaseFrozenInput, "verify", return_value=None):
            context.verify()
            (self.old_root / "unexpected.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "recovery source changed"):
                context.verify()

    def test_frozen_network_failure_is_not_parsed_into_candidate(self):
        stage = self.set_stage("generation", "request_failed", error="ReadError")
        self.context.args = runner.engine.reader_args({"model": "fixture", "base_url": "https://example.test/v1",
            "domain": "enterprise", "reader_enable_thinking": True}, concurrency=8, max_completion_tokens=16384)
        body = runner.engine.explicit_request(self.context.args, self.job["messages"])
        body.pop("timeout", None)
        body.update(body.pop("extra_body", None) or {})
        body["stream"] = True
        terminal = {**stage["terminal"], "attempt": 1, "domain": "enterprise", "question_id": "q", "phase": "generation",
            "run_fingerprint": "old-fingerprint", "input_sha256": self.job["input_sha256"],
            "messages_sha256": runner.engine.payload_sha256(self.job["messages"]), "response_raw": "",
            "request_parameters": {key: value for key, value in body.items() if key != "messages"},
            "expected_request_json_sha256": runner.engine.payload_sha256(body)}
        runner._write_json(stage["attempt_paths"][0], terminal)
        with patch.object(runner.protocol, "parse_generation", side_effect=AssertionError("Failed content must not be parsed")):
            checked = runner.source_stage(self.context, "generation", "q", self.job)
        self.assertTrue(checked["recoverable"])
        self.assertIsNone(checked["result"]["answer"])

    def test_exact_v15_scores_precede_v13_without_introducing_candidates(self):
        context = object.__new__(runner.FrozenInput)
        context.recovery_binding, context.args = {}, SimpleNamespace()
        context.recovery_root = self.old_root
        context.recovery_predictions = {"q": {"answer": "current", "score_bool": True}}
        context.recovery_files = {"predictions.jsonl": "predictions-digest"}
        signature = {"judge": "same"}
        context.recovery_scores = {("q", "rejected diagnostic"): (False, self.old_root / "score.json", "digest", runner.engine.payload_sha256(signature))}
        with patch.object(runner.previous, "same_judge", return_value=True), \
             patch.object(runner.engine, "judge_signature", return_value=signature), \
             patch.object(runner._BaseFrozenInput, "exact_score", side_effect=AssertionError("No fallback for exact v15")):
            self.assertEqual(context.exact_score("q", "rejected diagnostic")[:2], (False, "v15"))
            self.assertEqual(context.exact_score("q", "current")[:2], (True, "v15"))
        with patch.object(runner.previous, "same_judge", return_value=False), \
             patch.object(runner._BaseFrozenInput, "exact_score", return_value=None) as fallback:
            self.assertIsNone(context.exact_score("q", "rejected diagnostic"))
            fallback.assert_called_once()
        self.assertEqual(context.recovery_predictions["q"]["answer"], "current")

    def test_metadata_separates_reused_results_from_new_request_cost(self):
        self.call()
        metrics = {"method": runner.METHOD, "transport": {"generation": {"requests": 0}}, "notes": []}
        path = self.new_root / "aggregated_metrics.json"
        runner.write_json(path, metrics)
        saved = json.loads(path.read_text())
        self.assertEqual(saved["transport"]["generation"]["requests"], 0)
        self.assertEqual(saved["checkpoint_reuse"]["generation"]["results"], 1)
        self.assertEqual(saved["score_reuse_priority"], list(runner.SCORE_PRIORITY))
        self.assertEqual(saved["current_baseline"], "completed_v13_abs_only")
        identity = {"method": runner.METHOD, "inputs": {}, "runtime": {}}
        first = runner.payload_sha256(identity)
        self.assertEqual(runner.payload_sha256(identity), first)
        self.assertEqual(identity["cache_priority"], list(runner.SCORE_PRIORITY))
        with patch.object(runner, "DEFAULT_RECOVERY_SOURCE", self.old_root):
            with self.assertRaisesRegex(RuntimeError, "overlaps frozen v15"):
                runner.run(output_dir=self.old_root / "nested", dry_run=True)


if __name__ == "__main__":
    unittest.main()
