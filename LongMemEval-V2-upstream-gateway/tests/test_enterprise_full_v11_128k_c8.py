"""Offline c8 launcher contract, including acquisition around real SDK calls."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from contextvars import ContextVar
import io
import json
import unittest
from unittest.mock import patch

from evaluation import harness
from tests import test_enterprise_full_v11 as base
from tests import test_enterprise_full_v11_128k as budget
from tests import test_enterprise_pilot_runner as sdk
import run_enterprise_full_v11 as original
import run_enterprise_full_v11_128k as previous
import run_enterprise_full_v11_128k_c8 as variant


class ObservedSemaphore:
    """Keep the real semaphore and record which request tasks acquired it."""

    def __init__(self, value):
        self.real = asyncio.Semaphore(value)
        self.limit = value
        self.active = self.peak = self.entered = self.exited = 0
        self.inside = ContextVar("inside_reader_semaphore", default=False)

    async def __aenter__(self):
        await self.real.acquire()
        self.inside.set(True)
        self.entered += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        return self

    async def __aexit__(self, *exception):
        self.inside.set(False)
        self.exited += 1
        self.active -= 1
        self.real.release()


class ObservedAsyncio:
    """Patch a stage's asyncio reference without changing the shared module."""

    def __init__(self):
        self.semaphores = []

    def Semaphore(self, value):
        semaphore = ObservedSemaphore(value)
        self.semaphores.append(semaphore)
        return semaphore

    def __getattr__(self, name):
        return getattr(asyncio, name)


class FullEnterprise128kC8Test(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(base, "runner", variant.engine))
        self.fixture = base.FullEnterpriseV11Test()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.reply = self.reply
        self.wire = []
        self.asyncio_probes = {}
        for name, wrapper in self.fixture.stages.items():
            probe = self.asyncio_probes[name] = ObservedAsyncio()
            self.enterContext(patch.object(wrapper.engine, "asyncio", probe))
        self.old_hashes = {name: variant.engine.file_sha256(variant.ROOT / name)
                           for name in (original.LAUNCHER, previous.LAUNCHER)}

    async def reply(self, stage, request):
        probe = self.asyncio_probes[stage]
        self.assertEqual(len(probe.semaphores), 1)
        semaphore = probe.semaphores[0]
        self.assertEqual(semaphore.limit, 8)
        self.assertTrue(semaphore.inside.get(), "HTTP request bypassed its stage semaphore")
        self.assertGreater(semaphore.active, 0)
        self.assertLessEqual(semaphore.active, 8)
        engine = self.fixture.stages[stage].engine
        self.assertEqual(engine.transport.MAX_BODY_BYTES,
                         (128 if stage == "v5" else 32) * 1024 * 1024)
        return await budget.FullEnterprise128kTest.reply(self, stage, request)

    def assert_older_launchers_unchanged(self):
        self.assertEqual({name: variant.engine.file_sha256(variant.ROOT / name)
                          for name in self.old_hashes}, self.old_hashes)
        self.assertEqual(original.LAUNCHER, "run_enterprise_full_v11.py")
        self.assertEqual(previous.LAUNCHER, "run_enterprise_full_v11_128k.py")
        self.assertEqual(original.METHOD, "enterprise_full_saved_evidence_v11")
        self.assertEqual(previous.engine.METHOD, "enterprise_full_saved_evidence_v11_v5_128k")
        self.assertIsNot(variant.engine, previous.engine)
        self.assertIsNot(variant.engine, original)
        for launcher, v5_tokens in ((original, 32768), (previous, 131072)):
            for name, wrapper in launcher.make_stages().items():
                self.assertEqual(wrapper.engine.CONCURRENCY, 4)
                self.assertEqual(wrapper.engine.MAX_TOKENS, v5_tokens if name == "v5" else 16384)
                self.assertNotIn(variant.LAUNCHER, wrapper.engine.METHOD_FILES)

    def test_real_sdk_requests_acquire_c8_semaphores_and_bind_all_stage_settings(self):
        fixture = self.fixture
        metrics = fixture.invoke()
        self.assertEqual({stage for stage, _ in self.wire}, set(variant.STAGE_DIRS))
        for name, wrapper in fixture.stages.items():
            tokens = 131072 if name == "v5" else 16384
            body_limit = (128 if name == "v5" else 32) * 1024 * 1024
            engine = wrapper.engine
            self.assertEqual(engine.MAX_TOKENS, tokens)
            self.assertEqual(engine.MAX_RESPONSE_BYTES, body_limit)
            self.assertEqual(engine.CONCURRENCY, 8)
            self.assertEqual(engine.REQUEST_TIMEOUT_SECONDS, 450)
            self.assertEqual(engine.create_async_client.call_args.args[-1], 450)
            semaphore, = self.asyncio_probes[name].semaphores
            requests = sum(count for (stage, _), count in fixture.calls.items() if stage == name)
            self.assertEqual(semaphore.entered, requests)
            self.assertEqual(semaphore.exited, requests)
            self.assertEqual(semaphore.active, 0)
            self.assertGreater(semaphore.peak, 0)
            self.assertLessEqual(semaphore.peak, 8)
            manifest = json.loads((fixture.path(name) / "pilot_manifest.json").read_text())
            identity = manifest["identity"]
            self.assertEqual(variant.engine.payload_sha256(identity), manifest["fingerprint"])
            self.assertEqual(identity["settings"]["max_completion_tokens"], tokens)
            self.assertIs(identity["settings"]["reader_enable_thinking"], True)
            policy = identity["runtime_policy"]
            self.assertEqual(policy["response_body_limit_bytes"], body_limit)
            self.assertEqual(policy["concurrency"], 8)
            self.assertEqual(policy["request_timeout_seconds"], 450)
            self.assertEqual(policy["transport_attempts_per_invocation"], 1)
            self.assertEqual(policy["sdk_retries"], 0)
            self.assertEqual(identity["launcher_sha256"],
                             variant.engine.file_sha256(variant.ROOT / variant.LAUNCHER))
            for launcher in (original.LAUNCHER, previous.LAUNCHER, variant.LAUNCHER):
                self.assertEqual(identity["method_sha256"][launcher],
                                 variant.engine.file_sha256(variant.ROOT / launcher))
        full = json.loads((fixture.output / "full_manifest.json").read_text())
        self.assertEqual(full["identity"]["method"], "enterprise_full_saved_evidence_v11_v5_128k_c8")
        self.assertEqual(full["fingerprint"], variant.engine.payload_sha256(full["identity"]))
        for name in variant.STAGE_DIRS:
            self.assertEqual(full["identity"]["stage_runtime"][name], {
                "max_tokens": 131072 if name == "v5" else 16384,
                "concurrency": 8, "deadline_seconds": 450})
        self.assertEqual(metrics["cohorts"]["all_enterprise"]["count"], len(fixture.ids))
        self.assertEqual(metrics["reader_requests_all_stages"], len(self.wire))
        fixture.assert_source_unchanged()
        self.assert_older_launchers_unchanged()

    def test_completed_c8_resume_keeps_all_bytes_and_makes_no_reader_or_judge_requests(self):
        fixture = self.fixture
        first = fixture.invoke()
        before, calls = sdk.snapshot(fixture.output), fixture.calls.copy()
        judges = {name: mock.call_count for name, mock in fixture.judges.items()}
        self.assertEqual(fixture.invoke(), first)
        self.assertEqual(sdk.snapshot(fixture.output), before)
        self.assertEqual(fixture.calls, calls)
        self.assertEqual({name: mock.call_count for name, mock in fixture.judges.items()}, judges)
        self.assertTrue(all(len(probe.semaphores) == 1 for probe in self.asyncio_probes.values()))
        fixture.assert_source_unchanged()

    def test_c8_refuses_a_real_completed_128k_c4_directory_without_changing_it(self):
        fixture = self.fixture
        old_stages = previous.make_stages()
        with ExitStack() as stack:
            stack.enter_context(patch.object(previous.engine, "make_stages", return_value=old_stages))
            for name, wrapper in old_stages.items():
                async def handler(request, name=name):
                    return await budget.FullEnterprise128kTest.reply(self, name, request)
                stack.enter_context(patch.object(wrapper.engine, "create_async_client",
                    side_effect=lambda *args, handler=handler, **kwargs: sdk.client_for(handler)))
                stack.enter_context(patch.object(wrapper.engine, "score_prediction", wraps=harness.score_prediction))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            old_metrics = previous.run_full(fixture.source, fixture.output, expected_questions=len(fixture.ids))
        before, calls = sdk.snapshot(fixture.output), fixture.calls.copy()
        self.assertEqual(old_metrics["method"], previous.engine.METHOD)
        old = json.loads((fixture.path("v5") / "pilot_manifest.json").read_text())
        self.assertEqual(old["identity"]["settings"]["max_completion_tokens"], 131072)
        self.assertEqual(old["identity"]["runtime_policy"]["concurrency"], 4)
        with self.assertRaisesRegex(RuntimeError, "Full resume identity changed"):
            fixture.invoke()
        self.assertEqual(sdk.snapshot(fixture.output), before)
        self.assertEqual(fixture.calls, calls)
        for judge in fixture.judges.values():
            judge.assert_not_called()
        self.assertTrue(all(not probe.semaphores for probe in self.asyncio_probes.values()))
        fixture.assert_source_unchanged()
        self.assert_older_launchers_unchanged()

    def test_offline_dry_run_has_new_identity_and_preserves_both_older_launchers(self):
        fixture = self.fixture
        plan = fixture.invoke(dry_run=True)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            old_plan = previous.run_full(fixture.source, fixture.fixture.root / "old_c4_dry",
                                        dry_run=True, expected_questions=len(fixture.ids))
        self.assertNotEqual(plan["fingerprint"], old_plan["fingerprint"])
        for name in variant.STAGE_DIRS:
            self.assertEqual(plan["stage_runtime"][name]["concurrency"], 8)
            self.assertEqual(old_plan["stage_runtime"][name]["concurrency"], 4)
            self.assertEqual(plan["stage_runtime"][name]["max_tokens"],
                             old_plan["stage_runtime"][name]["max_tokens"])
        self.assertEqual(plan["model_requests"], 0)
        self.assertFalse(fixture.output.exists())
        self.assertFalse(self.wire)
        for judge in fixture.judges.values():
            judge.assert_not_called()
        self.assertIs(variant.run_full, variant.engine.run_full)
        fixture.assert_source_unchanged()
        self.assert_older_launchers_unchanged()


if __name__ == "__main__":
    unittest.main()
