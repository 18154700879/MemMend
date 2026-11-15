"""Offline 128k launcher contract over the complete saved-evidence pipeline."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import re
import unittest
from unittest.mock import patch

from evaluation import harness
from tests import test_enterprise_full_v11 as base
from tests import test_enterprise_pilot_runner as sdk
from tests.test_enterprise_blind_runner import response
import run_enterprise_full_v11 as original
import run_enterprise_full_v11_128k as variant


class FullEnterprise128kTest(unittest.TestCase):
    def setUp(self):
        # Reuse fixture construction only; exercise the real private 128k core.
        self.enterContext(patch.object(base, "runner", variant.engine))
        self.fixture = base.FullEnterpriseV11Test()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.reply = self.reply
        self.wire = []

    async def reply(self, stage, request, *, v5_tokens=131072):
        fixture = self.fixture
        body = json.loads(request.content)
        messages = body["messages"]
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        fixture.calls[stage, qid] += 1
        fixture.messages[stage, qid] = messages
        self.wire.append((stage, body))
        self.assertEqual(body["model"], "fixture_saved_reader")
        self.assertIs(body["stream"], True)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(body["max_tokens"], v5_tokens if stage == "v5" else 16384)
        for forbidden in ('"answer_gold"', '"score_bool"', '"candidate_score"',
                          '"is_abstention_problem"', "NESTED_GOLD_SENTINEL", "SOURCE_PREAMBLE_"):
            self.assertNotIn(forbidden, serialized)
        if stage in {"v5", "v6", "recovery"}:
            if stage == "v5":
                answer = fixture.explanation if qid == "bare" else fixture.wrong if qid in {"protected", "vnine"} else "In Stock"
            elif stage == "v6":
                answer = "In Stock" if qid in {"vnine", "same"} else "Different fixed value"
            else:
                answer = "In Stock" if qid == "recovergood" else "Out of Stock"
            return response("UNSCORED_READER_PREAMBLE \\boxed{" + answer + "}",
                            done=not (stage == "recovery" and qid == "recoverpartial"))
        choices = json.loads(messages[1]["content"][-1]["text"].split("\n", 1)[1])
        if stage == "v9" and qid != "vnine":
            return response("TIE")
        answer = "In Stock" if stage == "v9" or qid.startswith("recover") else fixture.explanation if qid == "bare" else fixture.wrong
        label = next(label for label, value in choices.items() if value == answer)
        return response(label if stage == "v9" else "Choose the fixed answer. \\boxed{" + label + "}")

    def test_real_wire_budgets_and_every_stage_bind_the_new_launcher_and_body_limit(self):
        fixture = self.fixture
        metrics = fixture.invoke()
        self.assertEqual({stage for stage, _ in self.wire}, set(variant.STAGE_DIRS))
        for name, wrapper in fixture.stages.items():
            self.assertEqual(wrapper.engine.MAX_TOKENS, 131072 if name == "v5" else 16384)
            self.assertEqual(wrapper.engine.MAX_RESPONSE_BYTES, (128 if name == "v5" else 32) * 1024 * 1024)
            self.assertEqual(wrapper.engine.CONCURRENCY, 4)
            self.assertEqual(wrapper.engine.REQUEST_TIMEOUT_SECONDS, 450)
            manifest = json.loads((fixture.path(name) / "pilot_manifest.json").read_text())
            identity = manifest["identity"]
            self.assertEqual(variant.engine.payload_sha256(identity), manifest["fingerprint"])
            self.assertEqual(identity["settings"]["max_completion_tokens"], 131072 if name == "v5" else 16384)
            self.assertEqual(identity["runtime_policy"]["response_body_limit_bytes"],
                             (128 if name == "v5" else 32) * 1024 * 1024)
            self.assertEqual(identity["runtime_policy"]["concurrency"], 4)
            self.assertEqual(identity["runtime_policy"]["request_timeout_seconds"], 450)
            self.assertIs(identity["settings"]["reader_enable_thinking"], True)
            self.assertEqual(identity["launcher_sha256"], variant.engine.file_sha256(variant.ROOT / variant.LAUNCHER))
            for launcher in (variant.LAUNCHER, variant.BASE_LAUNCHER):
                self.assertEqual(identity["method_sha256"][launcher], variant.engine.file_sha256(variant.ROOT / launcher))
        full = json.loads((fixture.output / "full_manifest.json").read_text())
        self.assertEqual(full["identity"]["method"], "enterprise_full_saved_evidence_v11_v5_128k")
        self.assertEqual(full["identity"]["stage_runtime"]["v5"]["max_tokens"], 131072)
        self.assertEqual(metrics["cohorts"]["all_enterprise"]["count"], len(fixture.ids))
        self.assertEqual(metrics["reader_requests_all_stages"], len(self.wire))
        fixture.assert_source_unchanged()

    def test_new_launcher_completed_resume_reuses_all_scores_and_stage_bytes(self):
        fixture = self.fixture
        first = fixture.invoke()
        before, calls = sdk.snapshot(fixture.output), fixture.calls.copy()
        judge_calls = {name: mock.call_count for name, mock in fixture.judges.items()}
        self.assertEqual(fixture.invoke(), first)
        self.assertEqual(sdk.snapshot(fixture.output), before)
        self.assertEqual(fixture.calls, calls)
        self.assertEqual({name: mock.call_count for name, mock in fixture.judges.items()}, judge_calls)
        fixture.assert_source_unchanged()

    def test_new_launcher_refuses_a_real_completed_32k_directory_without_touching_it(self):
        fixture = self.fixture
        old_stages = original.make_stages()
        with ExitStack() as stack:
            stack.enter_context(patch.object(original, "make_stages", return_value=old_stages))
            for name, wrapper in old_stages.items():
                async def handler(request, name=name):
                    return await self.reply(name, request, v5_tokens=32768)
                stack.enter_context(patch.object(wrapper.engine, "create_async_client",
                    side_effect=lambda *args, handler=handler, **kwargs: sdk.client_for(handler)))
                stack.enter_context(patch.object(wrapper.engine, "score_prediction", wraps=harness.score_prediction))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            old_metrics = original.run_full(fixture.source, fixture.output, expected_questions=len(fixture.ids))
        before, calls = sdk.snapshot(fixture.output), fixture.calls.copy()
        self.assertEqual(old_metrics["method"], original.METHOD)
        old = json.loads((fixture.path("v5") / "pilot_manifest.json").read_text())
        self.assertEqual(old["identity"]["settings"]["max_completion_tokens"], 32768)
        with self.assertRaisesRegex(RuntimeError, "Full resume identity changed"):
            fixture.invoke()
        self.assertEqual(sdk.snapshot(fixture.output), before)
        self.assertEqual(fixture.calls, calls)
        fixture.assert_source_unchanged()

    def test_dry_run_is_offline_has_distinct_identity_and_leaves_original_launcher_unchanged(self):
        fixture = self.fixture
        old_file_hash = original.file_sha256(original.ROOT / original.LAUNCHER)
        plan = fixture.invoke(dry_run=True)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            old_plan = original.run_full(fixture.source, fixture.fixture.root / "old_dry",
                                        dry_run=True, expected_questions=len(fixture.ids))
        self.assertNotEqual(plan["fingerprint"], old_plan["fingerprint"])
        self.assertEqual(plan["stage_runtime"]["v5"]["max_tokens"], 131072)
        self.assertEqual(old_plan["stage_runtime"]["v5"]["max_tokens"], 32768)
        self.assertEqual(plan["model_requests"], 0)
        self.assertFalse(fixture.output.exists())
        self.assertFalse(self.wire)
        for judge in fixture.judges.values():
            judge.assert_not_called()
        self.assertEqual(original.file_sha256(original.ROOT / original.LAUNCHER), old_file_hash)
        self.assertEqual(original.LAUNCHER, "run_enterprise_full_v11.py")
        self.assertIs(variant.run_full, variant.engine.run_full)
        fixture.assert_source_unchanged()


if __name__ == "__main__":
    unittest.main()
