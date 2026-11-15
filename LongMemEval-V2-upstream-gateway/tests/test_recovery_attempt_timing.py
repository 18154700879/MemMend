"""Recovery timing tests use fake Runner work and no API credentials/network."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from enterprise_p8_recovery_code import attempt_timing
from evaluation.fresh_retrieval_rate_limit import RetrievalRateLimiter
from memory_modules.oai_agents_sdk import OpenAISDKRunner


def result(*, status=None, timed_out=False):
    return SimpleNamespace(error_kind=status, timed_out=timed_out,
                           error_detail="DO_NOT_LOG_ERROR" if status else None)


def runner(**attrs):
    value = object.__new__(OpenAISDKRunner)
    value.config = SimpleNamespace(timeout_seconds=3600)
    for key, item in attrs.items():
        setattr(value, key, item)
    return value


class Guard:
    async def before_request(self, request):
        await asyncio.sleep(.001)


class VirtualClock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now


class AttemptTimingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.log = self.root / "timing.jsonl"
        self.guard = Guard()
        self.restores, self.patches = [], []

    def tearDown(self):
        for restore in reversed(self.restores):
            restore()
        for active in reversed(self.patches):
            active.stop()
        self.temp.cleanup()

    def patch(self, target, attr, value):
        active = patch.object(target, attr, value)
        active.start()
        self.patches.append(active)

    def install(self, implementation):
        self.patch(OpenAISDKRunner, "run", implementation)
        restore = attempt_timing.install(self.guard, self.log)
        self.restores.append(restore)
        return restore

    def invoke(self, subject=None, *, qid="12286151", attempt=1):
        return OpenAISDKRunner.run(subject or runner(),
            sandbox_dir=self.root / "DO_NOT_LOG_PATH" / qid / f"attempt_{attempt:03d}" / "sandbox",
            user_prompt="DO_NOT_LOG_PROMPT")

    def rows(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_success_measures_only_this_attempt_and_preserves_result(self):
        clock = VirtualClock()
        self.patch(attempt_timing, "_monotonic", clock)

        async def hook(request):
            clock.now += 3
            await asyncio.sleep(0)

        self.guard.before_request = hook
        expected = result()

        def implementation(subject, **kwargs):
            async def work():
                await self.guard.before_request("DO_NOT_LOG_REQUEST")
                await self.guard.before_request("DO_NOT_LOG_REQUEST")
                clock.now += 5
            asyncio.run(work())
            return expected

        self.install(implementation)
        self.assertIs(self.invoke(attempt=2), expected)
        row = self.rows()[0]
        self.assertEqual(row["question_id"], "12286151")
        self.assertEqual(row["attempt_index"], 2)
        self.assertEqual(row["configured_runner_timeout_seconds"], 3600)
        self.assertEqual(row["elapsed_seconds"], 11)
        self.assertEqual(row["limiter_wait_seconds"], 6)
        self.assertEqual(row["limiter_hook_seconds_sum"], 6)
        self.assertEqual(row["non_limiter_wall_seconds"], 5)
        self.assertEqual(row["request_attempts"], 2)
        self.assertEqual(row["admitted_request_attempts"], 2)
        self.assertEqual(row["status"], "ok")
        self.assertTrue(row["deadline_policy_unchanged"])
        self.assertNotIn("DO_NOT_LOG", self.log.read_text())

    def test_completed_runner_timeout_is_recorded_without_error_message(self):
        expected = result(status="attempt_timeout", timed_out=True)
        self.install(lambda subject, **kwargs: expected)
        self.assertIs(self.invoke(), expected)
        row = self.rows()[0]
        self.assertTrue(row["timed_out"])
        self.assertEqual(row["status"], "attempt_timeout")
        self.assertEqual(row["request_attempts"], 0)
        self.assertNotIn("DO_NOT_LOG", self.log.read_text())

    def test_exception_still_writes_timing_and_preserves_exception(self):
        failure = RuntimeError("DO_NOT_LOG_EXCEPTION")

        def implementation(subject, **kwargs):
            asyncio.run(self.guard.before_request(None))
            raise failure

        self.install(implementation)
        with self.assertRaises(RuntimeError) as caught:
            self.invoke()
        self.assertIs(caught.exception, failure)
        row = self.rows()[0]
        self.assertEqual(row["status"], "exception")
        self.assertEqual(row["admitted_request_attempts"], 1)
        self.assertNotIn("DO_NOT_LOG", self.log.read_text())

    def test_cancelled_wait_is_accounted_and_rethrown(self):
        clock = VirtualClock()
        self.patch(attempt_timing, "_monotonic", clock)

        async def hook(request):
            clock.now += 9
            raise asyncio.CancelledError("DO_NOT_LOG_CANCELLATION")

        self.guard.before_request = hook

        def implementation(subject, **kwargs):
            asyncio.run(self.guard.before_request(None))

        self.install(implementation)
        with self.assertRaises(asyncio.CancelledError):
            self.invoke()
        row = self.rows()[0]
        self.assertEqual(row["status"], "interrupted")
        self.assertEqual(row["limiter_wait_seconds"], 9)
        self.assertEqual(row["request_attempts"], 1)
        self.assertEqual(row["admitted_request_attempts"], 0)
        self.assertEqual(row["cancelled_limiter_hooks"], 1)
        self.assertEqual(row["active_limiter_hooks_at_runner_exit"], 0)

    def test_context_isolated_across_worker_threads_and_child_tasks(self):
        barrier = threading.Barrier(3)

        def implementation(subject, **kwargs):
            barrier.wait()

            async def work():
                for _ in range(subject.requests):
                    await asyncio.create_task(self.guard.before_request(None))
                await asyncio.sleep(.001)

            asyncio.run(work())
            return result()

        self.install(implementation)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(self.invoke, runner(requests=count), qid=f"{count:08x}")
                       for count in (1, 2, 3)]
            for future in futures:
                future.result()
        rows = self.rows()
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["invocation_attempt_index"] for row in rows}, {1, 2, 3})
        self.assertEqual({row["question_id"]: row["request_attempts"] for row in rows},
                         {"00000001": 1, "00000002": 2, "00000003": 3})
        for row in rows:
            self.assertGreater(row["limiter_wait_seconds"], 0)
            self.assertGreaterEqual(row["non_limiter_wall_seconds"], 0)
            self.assertEqual(row["active_limiter_hooks_at_runner_exit"], 0)

    def test_parallel_hooks_use_interval_union_not_double_subtraction(self):
        clock = VirtualClock()
        self.patch(attempt_timing, "_monotonic", clock)

        async def hook(request):
            clock.now += 2
            await asyncio.sleep(0)

        self.guard.before_request = hook

        def implementation(subject, **kwargs):
            async def work():
                await asyncio.gather(self.guard.before_request(None), self.guard.before_request(None))
            asyncio.run(work())
            return result()

        self.install(implementation)
        self.invoke()
        row = self.rows()[0]
        self.assertEqual(row["elapsed_seconds"], 4)
        self.assertEqual(row["limiter_wait_seconds"], 4)
        self.assertEqual(row["limiter_hook_seconds_sum"], 6)
        self.assertEqual(row["non_limiter_wall_seconds"], 0)

    def test_nested_runner_restores_outer_context(self):
        def implementation(subject, **kwargs):
            asyncio.run(self.guard.before_request(None))
            if getattr(subject, "outer", False):
                self.invoke(runner(), qid="22222222")
                asyncio.run(self.guard.before_request(None))
            return result()

        self.install(implementation)
        self.invoke(runner(outer=True), qid="11111111")
        rows = self.rows()
        self.assertEqual({row["question_id"]: row["request_attempts"] for row in rows},
                         {"11111111": 2, "22222222": 1})

    def test_hooks_outside_runner_are_unmodified_and_do_not_create_attempts(self):
        self.install(lambda subject, **kwargs: result())
        asyncio.run(self.guard.before_request(None))
        self.assertEqual(self.rows(), [])
        self.invoke()
        asyncio.run(self.guard.before_request(None))
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["request_attempts"], 0)

    def test_restore_preserves_class_method_descriptor_and_refuses_nested_install(self):
        original_hook_function = self.guard.before_request.__func__
        implementation = lambda subject, **kwargs: result()
        restore = self.install(implementation)
        self.assertIn("before_request", vars(self.guard))
        with self.assertRaises(RuntimeError):
            attempt_timing.install(self.guard, self.root / "nested.jsonl")
        restore()
        restore()
        self.assertNotIn("before_request", vars(self.guard))
        self.assertIs(self.guard.before_request.__func__, original_hook_function)
        self.assertIs(OpenAISDKRunner.run, implementation)
        self.assertEqual(self.rows(), [])

    def test_restore_preserves_explicit_instance_hook(self):
        async def explicit(request):
            return None

        self.guard.before_request = explicit
        restore = self.install(lambda subject, **kwargs: result())
        self.invoke()
        restore()
        self.assertIs(self.guard.before_request, explicit)

    def test_restore_during_existing_attempt_flushes_final_record(self):
        entered, released = threading.Event(), threading.Event()

        async def hook(request):
            entered.set()
            while not released.is_set():
                await asyncio.sleep(.001)

        self.guard.before_request = hook

        def implementation(subject, **kwargs):
            asyncio.run(self.guard.before_request(None))
            return result()

        restore = self.install(implementation)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.invoke)
            self.assertTrue(entered.wait(2))
            restore()
            released.set()
            future.result(timeout=2)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["admitted_request_attempts"], 1)

    def test_unknown_path_and_status_are_not_exported(self):
        self.install(lambda subject, **kwargs: result(status="DO_NOT_LOG_STATUS"))
        self.invoke(qid="DO_NOT_LOG_PRIVATE_PATH")
        row = self.rows()[0]
        self.assertIsNone(row["question_id"])
        self.assertIsNone(row["attempt_index"])
        self.assertEqual(row["status"], "other_error")
        self.assertNotIn("DO_NOT_LOG", self.log.read_text())

    def test_real_runner_wrapper_and_real_limiter_share_attempt_context(self):
        clock = VirtualClock()
        self.patch(attempt_timing, "_monotonic", clock)

        async def sleep(seconds):
            clock.now += seconds
            await asyncio.sleep(0)

        self.guard = RetrievalRateLimiter(credentials=["fixture-only"], per_key_rpm=40,
                                         initial_cooldown_seconds=0, clock=clock, sleep=sleep)

        def fake_agent(subject, **kwargs):
            async def work():
                for _ in range(2):
                    await self.guard.before_request(httpx.Request("POST", "https://fixture.invalid",
                        headers={"Authorization": "Bearer fixture-only"}))
            asyncio.run(work())
            return SimpleNamespace(final_output="DO_NOT_LOG_ANSWER", raw_responses=[])

        self.patch(OpenAISDKRunner, "_run_agent", fake_agent)
        restore = attempt_timing.install(self.guard, self.log)
        self.restores.append(restore)
        subject = runner()
        subject.config.include_question_image = False
        try:
            actual = self.invoke(subject)
            self.assertEqual(actual.final_output, "DO_NOT_LOG_ANSWER")
            row = self.rows()[0]
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["request_attempts"], 2)
            self.assertEqual(row["limiter_wait_seconds"], 1.5)
            self.assertEqual(self.guard.summary()["request_starts"], 2)
            self.assertNotIn("fixture-only", self.log.read_text())
            self.assertNotIn("DO_NOT_LOG", self.log.read_text())
        finally:
            restore()
            self.guard.restore()


if __name__ == "__main__":
    unittest.main()
