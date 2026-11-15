"""Offline pacing tests; synthetic credentials and mocked HTTP only."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from evaluation import fresh_retrieval_rate_limit as pacing
from memory_modules import credential_pool, oai_agents_sdk


class VirtualClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


def request(key):
    return httpx.Request("POST", "https://fixture.invalid/v1/chat/completions?never_log_this=secret",
                         headers={"Authorization": "Bearer " + key})


class RateLimiterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.clock = VirtualClock()
        self.guards = []

    def tearDown(self):
        for guard in reversed(self.guards):
            guard.restore()
        self.temp.cleanup()

    def guard(self, **kwargs):
        options = dict(credentials=["fixture-A", "fixture-B"], per_key_rpm=40,
                       initial_cooldown_seconds=0, clock=self.clock,
                       wall_time=lambda: 1700000000.0, sleep=self.clock.sleep)
        options.update(kwargs)
        guard = pacing.RetrievalRateLimiter(**options)
        self.guards.append(guard)
        return guard

    async def test_global_and_per_key_spacing_and_duplicate_quota(self):
        guard = self.guard(credentials=["fixture-A", "fixture-A", "fixture-B"],
                           log_path=self.root / "events.jsonl")
        for key in ["fixture-A", "fixture-B", "fixture-A", "fixture-A", "fixture-B"]:
            await guard.before_request(request(key))
        events = [json.loads(line) for line in (self.root / "events.jsonl").read_text().splitlines()]
        starts = [event for event in events if event["event"] == "request_start"]
        self.assertEqual(guard.policy()["global_rpm"], 80)
        self.assertEqual(guard.distinct_keys, 2)
        self.assertEqual([item["elapsed_seconds"] for item in starts], [0, .75, 1.5, 3, 3.75])
        self.assertEqual(guard.summary()["request_starts"], 5)
        self.assertEqual(guard.summary()["requests_waited"], 4)
        self.assertLessEqual(max(self.clock.sleeps), 1.0)

    async def test_initial_cooldown_applies_before_first_request(self):
        guard = self.guard(initial_cooldown_seconds=60)
        await guard.before_request(request("fixture-A"))
        self.assertEqual(self.clock.now, 160)
        self.assertEqual(guard.summary()["request_starts"], 1)

    async def test_429_on_one_key_delays_other_key_and_records_no_secrets(self):
        path = self.root / "events.jsonl"
        guard = self.guard(log_path=path)
        first = request("fixture-A")
        await guard.before_request(first)
        await guard.after_response(httpx.Response(429, request=first,
            headers={"Retry-After": "90"}, text="secret-error-body"))
        await guard.before_request(request("fixture-B"))
        self.assertEqual(self.clock.now, 190)
        self.assertTrue(guard.rate_limit_event.is_set())
        self.assertEqual(guard.rate_limit_count, 1)
        self.assertFalse(guard.stop_event.is_set())
        guard.restore()
        saved = path.read_text()
        for private in ("fixture-A", "fixture-B", "Authorization", "never_log_this", "secret-error-body"):
            self.assertNotIn(private, saved)
        events = [json.loads(line) for line in saved.splitlines()]
        self.assertEqual(events[-1]["event"], "summary")

    async def test_short_or_invalid_retry_after_still_waits_minute(self):
        for value in ("3", "nan", "-1", "not-a-date", "inf"):
            guard = self.guard()
            first = request("fixture-A")
            await guard.before_request(first)
            started = self.clock.now
            await guard.after_response(httpx.Response(429, request=first, headers={"Retry-After": value}))
            await guard.before_request(request("fixture-B"))
            self.assertEqual(self.clock.now - started, 60)

    async def test_waiter_rechecks_cooldown_extended_by_another_response(self):
        extended = False

        async def sleep_and_extend(seconds):
            nonlocal extended
            await self.clock.sleep(seconds)
            if not extended:
                extended = True
                await guard.after_response(httpx.Response(429, request=request("fixture-A"),
                                                         headers={"Retry-After": "120"}))

        guard = self.guard(sleep=sleep_and_extend)
        await guard.before_request(request("fixture-A"))
        await guard.after_response(httpx.Response(429, request=request("fixture-A")))
        await guard.before_request(request("fixture-B"))
        self.assertEqual(self.clock.now, 221)
        self.assertEqual(guard.summary()["request_starts"], 2)
        self.assertEqual(guard.rate_limit_count, 2)

    async def test_rolling_window_never_exceeds_per_key_or_total_rpm(self):
        guard = self.guard()
        for _ in range(85):
            await guard.before_request(request("fixture-A"))
            await guard.before_request(request("fixture-B"))
        stats = guard.summary()
        self.assertLessEqual(stats["max_observed_requests_last_60_seconds"], 80)
        for key in stats["keys"].values():
            self.assertLessEqual(key["max_observed_requests_last_60_seconds"], 40)

    async def test_cancelled_waiter_does_not_reserve_later_capacity(self):
        sleeping = asyncio.Event()

        async def block(seconds):
            sleeping.set()
            await asyncio.Future()

        guard = self.guard(sleep=block)
        await guard.before_request(request("fixture-A"))
        task = asyncio.create_task(guard.before_request(request("fixture-A")))
        await sleeping.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.clock.now += 1.5
        await guard.before_request(request("fixture-A"))
        self.assertEqual(guard.summary()["request_starts"], 2)
        self.assertEqual(guard.summary()["cancelled_waiters"], 1)

    async def test_shared_stop_event_cancels_before_permit(self):
        stop = threading.Event()

        async def stop_while_waiting(seconds):
            stop.set()
            await asyncio.sleep(0)

        guard = self.guard(stop_event=stop, initial_cooldown_seconds=60, sleep=stop_while_waiting)
        with self.assertRaises(asyncio.CancelledError):
            await guard.before_request(request("fixture-A"))
        self.assertEqual(guard.summary()["request_starts"], 0)
        self.assertTrue(guard.summary()["stopped"])

    async def test_missing_or_changed_authorization_fails_without_exposure(self):
        guard = self.guard()
        for key in ("unexpected-secret", ""):
            with self.assertRaises(RuntimeError) as caught:
                await guard.before_request(request(key))
            self.assertNotIn("unexpected-secret", str(caught.exception))
        self.assertEqual(guard.summary()["request_starts"], 0)

    async def test_retry_after_http_date(self):
        date = formatdate(1700000123.0, usegmt=True)
        self.assertEqual(pacing.retry_after_seconds(date, wall_time=1700000000.0), 123)
        self.assertIsNone(pacing.retry_after_seconds("Wed, 21 Oct 2015 07:28:00", wall_time=0))

    async def test_scoped_factory_paces_sdk_retries_after_key_rotation(self):
        old_alias = oai_agents_sdk.make_async_http_client
        old_common_factory = credential_pool.make_async_http_client
        guard = self.guard(log_path=self.root / "sdk.jsonl")
        seen = []

        async def handle(req):
            seen.append((req.headers["Authorization"], self.clock.now))
            if len(seen) == 1:
                return httpx.Response(429, json={"error": {"message": "fixture limited", "type": "rate_limit"}})
            return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 0,
                "model": "gpt-5.4-mini", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                                         "finish_reason": "stop"}]})

        with patch.dict("os.environ", {"FIXTURE_PACING_KEYS": "fixture-A,fixture-B", "FIXTURE_PACING_KEY": ""}), \
             patch.object(pacing, "RetrievalRateLimiter", return_value=guard):
            installed = pacing.install(log_path=self.root / "unused.jsonl", keys_env="FIXTURE_PACING_KEYS",
                                       single_env="FIXTURE_PACING_KEY", initial_cooldown_seconds=0,
                                       expected_key_count=2)
            self.assertIs(installed, guard)
            self.assertIs(credential_pool.make_async_http_client, old_common_factory)
            http = oai_agents_sdk.make_async_http_client(keys_env="FIXTURE_PACING_KEYS", single_env="FIXTURE_PACING_KEY",
                timeout=httpx.Timeout(2), transport=httpx.MockTransport(handle))
            client = AsyncOpenAI(api_key="managed", base_url="https://fixture.invalid/v1", max_retries=1, http_client=http)
            try:
                with patch.object(client, "_calculate_retry_timeout", return_value=0):
                    result = await client.chat.completions.create(model="gpt-5.4-mini", messages=[{"role": "user", "content": "fixture"}])
                self.assertEqual(result.choices[0].message.content, "ok")
                self.assertEqual(seen, [("Bearer fixture-A", 100), ("Bearer fixture-B", 160)])
                self.assertEqual(guard.summary()["request_starts"], 2)
                self.assertEqual(guard.rate_limit_count, 1)
            finally:
                await client.close()
                guard.restore()
        self.assertIs(oai_agents_sdk.make_async_http_client, old_alias)
        self.assertTrue(http.is_closed)

    async def test_install_rejects_nested_or_mismatched_configuration(self):
        original = oai_agents_sdk.make_async_http_client
        with patch.dict("os.environ", {"FIXTURE_PACING_KEYS": "fixture-only", "FIXTURE_PACING_KEY": ""}):
            with self.assertRaises(ValueError):
                pacing.install(log_path=self.root / "mismatch.jsonl", keys_env="FIXTURE_PACING_KEYS",
                               single_env="FIXTURE_PACING_KEY", expected_key_count=2)
            guard = pacing.install(log_path=self.root / "installed.jsonl", keys_env="FIXTURE_PACING_KEYS",
                                   single_env="FIXTURE_PACING_KEY", initial_cooldown_seconds=0)
            self.guards.append(guard)
            with self.assertRaises(RuntimeError):
                pacing.install(log_path=self.root / "nested.jsonl", keys_env="FIXTURE_PACING_KEYS", single_env="FIXTURE_PACING_KEY")
            with self.assertRaises(RuntimeError):
                oai_agents_sdk.make_async_http_client(keys_env="WRONG_KEYS", single_env="WRONG_KEY", timeout=httpx.Timeout(1))
            guard.restore()
        self.assertIs(oai_agents_sdk.make_async_http_client, original)


class MultipleLoopTest(unittest.TestCase):
    def test_multiple_threads_and_event_loops_share_atomic_pacing(self):
        temp = tempfile.TemporaryDirectory()
        path = Path(temp.name) / "threads.jsonl"
        guard = pacing.RetrievalRateLimiter(credentials=["thread-A", "thread-B"],
                                           per_key_rpm=6000, initial_cooldown_seconds=0,
                                           log_path=path)
        barrier = threading.Barrier(4)

        def worker(index):
            barrier.wait()

            async def run():
                key = "thread-A" if index % 2 == 0 else "thread-B"
                for _ in range(5):
                    await guard.before_request(request(key))

            asyncio.run(run())

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(worker, range(4)))
            events = [json.loads(line) for line in path.read_text().splitlines()]
            starts = [(event["key_slot"], event["elapsed_seconds"])
                      for event in events if event["event"] == "request_start"]
            ordered = sorted(starts, key=lambda item: item[1])
            self.assertEqual(len(ordered), 20)
            # Use times recorded at admission, not later thread scheduling times.
            for (_, first), (_, second) in zip(ordered, ordered[1:]):
                self.assertGreaterEqual(second - first, .005 - 1e-8)
            for key in ("key_001", "key_002"):
                times = [at for credential, at in ordered if credential == key]
                for first, second in zip(times, times[1:]):
                    self.assertGreaterEqual(second - first, .01 - 1e-8)
            self.assertEqual(guard.summary()["request_starts"], 20)
        finally:
            guard.restore()
            temp.cleanup()


if __name__ == "__main__":
    unittest.main()
