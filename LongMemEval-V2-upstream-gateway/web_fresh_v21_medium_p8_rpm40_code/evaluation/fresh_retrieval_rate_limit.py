"""Request pacing for the fresh Enterprise retrieval stage only.

Question concurrency is not RPM: one retrieval agent makes many HTTP requests.
This adapter runs after the credential-pool request hook, and therefore charges
every HTTP attempt (including SDK retries) to the key actually sent.  State is
shared across the retrieval workers' threads and independent asyncio loops.
The frozen SDK runner, credential pool, Reader and embedding clients are intact.
"""
from __future__ import annotations

import asyncio
from collections import deque
from email.utils import parsedate_to_datetime
import hashlib
import hmac
import json
import math
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Awaitable, Callable, Sequence

import httpx

from memory_modules.credential_pool import load_credentials


_INSTALL_LOCK = threading.Lock()
_ACTIVE_GUARD: RetrievalRateLimiter | None = None


def _finite_positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return value


def retry_after_seconds(value: str | None, *, wall_time: float) -> float | None:
    """Interpret Retry-After without inspecting/logging the response body."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                return None
            seconds = when.timestamp() - wall_time
        except (TypeError, ValueError, OverflowError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


class RetrievalRateLimiter:
    """A smooth per-key and global limiter, with shared 429 cooldown.

    ``clock`` and ``sleep`` injection makes the policy testable without model
    calls or minute-long sleeps.  Credentials are retained only as salted HMACs;
    artifacts use run-local slot numbers, never tokens, headers or request URLs.
    """

    def __init__(
        self, *, credentials: Sequence[str], per_key_rpm: float = 40,
        initial_cooldown_seconds: float = 60, log_path: Path | str | None = None,
        stop_event: threading.Event | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_time: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        self.per_key_rpm = _finite_positive(per_key_rpm, "per_key_rpm")
        self.initial_cooldown_seconds = _finite_positive(
            initial_cooldown_seconds, "initial_cooldown_seconds", allow_zero=True)
        unique = list(dict.fromkeys(credentials))
        if not unique or any(not isinstance(key, str) or not key for key in unique):
            raise ValueError("Retrieval pacing requires nonempty credentials")
        self._salt = secrets.token_bytes(32)
        self._slots = {self._digest(key): f"key_{index:03d}"
                       for index, key in enumerate(unique, start=1)}
        self.distinct_keys = len(self._slots)
        self.global_rpm = self.per_key_rpm * self.distinct_keys
        self._key_interval = 60.0 / self.per_key_rpm
        self._global_interval = 60.0 / self.global_rpm
        self._clock, self._wall_time, self._sleep = clock, wall_time, sleep
        self._origin = clock()
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.rate_limit_event = threading.Event()
        self._rate_limit_count = 0
        self._global_next = self._origin + self.initial_cooldown_seconds
        self._global_cooldown_until = self._global_next
        self._key_next = {slot: self._origin for slot in self._slots.values()}
        self._key_cooldown_until = dict(self._key_next)
        self._recent_global: deque[float] = deque()
        self._recent_keys = {slot: deque() for slot in self._slots.values()}
        self._stats = {slot: {"request_starts": 0, "rate_limit_responses": 0,
                             "max_observed_requests_last_60_seconds": 0}
                       for slot in self._slots.values()}
        self._request_starts = 0
        self._max_global_rpm = 0
        self._wait_seconds = 0.0
        self._requests_waited = 0
        self._cancelled_waiters = 0
        self._closed = False
        self._restore_factory: Callable[[], None] | None = None
        self._log = None
        if log_path is not None:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log = path.open("x", encoding="utf-8")
        self._emit({"event": "policy", **self.policy()})

    def _digest(self, key: str) -> bytes:
        return hmac.new(self._salt, key.encode("utf-8"), hashlib.sha256).digest()

    def _slot(self, request: httpx.Request) -> str:
        value = request.headers.get("Authorization", "")
        scheme, _, key = value.partition(" ")
        if scheme.lower() != "bearer" or not key:
            raise RuntimeError("Retrieval pacing requires credential rotation before its request hook")
        slot = self._slots.get(self._digest(key))
        if slot is None:
            raise RuntimeError("Retrieval credential set changed after pacing was installed")
        return slot

    def policy(self) -> dict[str, Any]:
        return {
            "scope": "retrieval_http_requests_only",
            "per_key_rpm": self.per_key_rpm,
            "distinct_credentials": self.distinct_keys,
            "global_rpm": self.global_rpm,
            "per_key_minimum_interval_seconds": self._key_interval,
            "global_minimum_interval_seconds": self._global_interval,
            "initial_cooldown_seconds": self.initial_cooldown_seconds,
            "rate_limit_cooldown_floor_seconds": 60.0,
            "honors_retry_after": True,
            "all_keys_pause_on_429": True,
            "sdk_retries_pass_through_limiter": True,
            "added_retries": 0,
            "cross_process_coordination": False,
            "credential_identifiers": "run_local_slot_numbers_only",
        }

    @property
    def rate_limit_count(self) -> int:
        with self._lock:
            return self._rate_limit_count

    def _emit(self, event: dict[str, Any]) -> None:
        with self._log_lock:
            if self._log is not None:
                self._log.write(json.dumps(event, ensure_ascii=True, allow_nan=False) + "\n")
                self._log.flush()

    @staticmethod
    def _record_window(window: deque[float], now: float) -> int:
        while window and window[0] <= now - 60.0:
            window.popleft()
        window.append(now)
        return len(window)

    async def before_request(self, request: httpx.Request) -> None:
        slot = self._slot(request)
        began, waited = self._clock(), False
        acquired = False
        try:
            while True:
                if self.stop_event.is_set():
                    raise asyncio.CancelledError("Retrieval requests stopped")
                with self._lock:
                    if self.stop_event.is_set():
                        raise asyncio.CancelledError("Retrieval requests stopped")
                    if self._closed:
                        raise RuntimeError("Retrieval pacing has been restored")
                    now = self._clock()
                    ready = max(self._global_next, self._key_next[slot],
                                self._global_cooldown_until, self._key_cooldown_until[slot])
                    delay = ready - now
                    if delay <= 0:
                        # Charge only when actually admitted, never reserve future
                        # slots for sleeping tasks. The lock works across loops.
                        self._global_next = now + self._global_interval
                        self._key_next[slot] = now + self._key_interval
                        self._request_starts += 1
                        self._stats[slot]["request_starts"] += 1
                        recent_key = self._record_window(self._recent_keys[slot], now)
                        recent_global = self._record_window(self._recent_global, now)
                        self._stats[slot]["max_observed_requests_last_60_seconds"] = max(
                            recent_key, self._stats[slot]["max_observed_requests_last_60_seconds"])
                        self._max_global_rpm = max(self._max_global_rpm, recent_global)
                        acquired = True
                if acquired:
                    self._emit({"event": "request_start", "key_slot": slot,
                                "elapsed_seconds": max(0.0, now - self._origin),
                                "wait_seconds": max(0.0, now - began) if waited else 0.0,
                                "key_requests_last_60_seconds": recent_key,
                                "global_requests_last_60_seconds": recent_global})
                    return
                waited = True
                # No threading sleep or lock held while waiting. Recheck the
                # shared cooldown after every wake; another loop may extend it.
                await self._sleep(min(delay, 1.0))
        finally:
            with self._lock:
                if waited:
                    self._requests_waited += 1
                    self._wait_seconds += max(0.0, self._clock() - began)
                if not acquired:
                    self._cancelled_waiters += 1

    async def after_response(self, response: httpx.Response) -> None:
        if response.status_code != 429:
            return
        slot = self._slot(response.request)
        hinted = retry_after_seconds(response.headers.get("Retry-After"), wall_time=self._wall_time())
        cooldown = max(60.0, hinted or 0.0)
        with self._lock:
            now = self._clock()
            until = now + cooldown
            self._global_cooldown_until = max(self._global_cooldown_until, until)
            self._key_cooldown_until[slot] = max(self._key_cooldown_until[slot], until)
            self._rate_limit_count += 1
            self._stats[slot]["rate_limit_responses"] += 1
            self.rate_limit_event.set()
        self._emit({"event": "rate_limit_cooldown", "key_slot": slot,
                    "elapsed_seconds": max(0.0, now - self._origin),
                    "cooldown_seconds": cooldown,
                    "retry_after_seconds": hinted,
                    "scope": "all_retrieval_keys"})

    def summary(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            return {
                "policy": self.policy(),
                "request_starts": self._request_starts,
                "rate_limit_responses": self._rate_limit_count,
                "rate_limit_encountered": self.rate_limit_event.is_set(),
                "requests_waited": self._requests_waited,
                "wait_seconds_sum_across_requests": self._wait_seconds,
                "cancelled_waiters": self._cancelled_waiters,
                "max_observed_requests_last_60_seconds": self._max_global_rpm,
                "global_cooldown_remaining_seconds": max(0.0, self._global_cooldown_until - now),
                "stopped": self.stop_event.is_set(),
                "keys": {slot: dict(stats) for slot, stats in self._stats.items()},
            }

    def restore(self) -> None:
        """Restore the factory; existing clients keep their owner's lifecycle."""
        if self._restore_factory is not None:
            self._restore_factory()
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._emit({"event": "summary", **self.summary()})
        with self._log_lock:
            if self._log is not None:
                self._log.close()
                self._log = None


def install(
    *, log_path: Path | str,
    keys_env: str = "RETRIEVAL_AGENT_API_KEYS", single_env: str = "RETRIEVAL_AGENT_API_KEY",
    per_key_rpm: float = 40, initial_cooldown_seconds: float = 60,
    stop_event: threading.Event | None = None, expected_key_count: int | None = None,
) -> RetrievalRateLimiter:
    """Install on the retrieval module's alias, leaving all other clients alone."""
    from memory_modules import oai_agents_sdk

    global _ACTIVE_GUARD
    credentials = load_credentials(keys_env=keys_env, single_env=single_env)
    if expected_key_count is not None and len(set(credentials)) != expected_key_count:
        raise ValueError("Distinct retrieval credential count does not match the configured count")
    with _INSTALL_LOCK:
        if _ACTIVE_GUARD is not None:
            raise RuntimeError("Retrieval request pacing is already installed")
        original = oai_agents_sdk.make_async_http_client
        guard = RetrievalRateLimiter(
            credentials=credentials, per_key_rpm=per_key_rpm,
            initial_cooldown_seconds=initial_cooldown_seconds,
            log_path=log_path, stop_event=stop_event)

        def make_paced_client(**kwargs: Any) -> httpx.AsyncClient:
            if kwargs.get("keys_env") != keys_env or kwargs.get("single_env") != single_env:
                raise RuntimeError("Unexpected credential environment for paced retrieval client")
            client = original(**kwargs)
            # Original factory rotates Authorization first. Appending rather
            # than replacing its hook preserves the exact credential pool.
            client.event_hooks.setdefault("request", []).append(guard.before_request)
            client.event_hooks.setdefault("response", []).append(guard.after_response)
            return client

        def restore_factory() -> None:
            global _ACTIVE_GUARD
            with _INSTALL_LOCK:
                if _ACTIVE_GUARD is not guard:
                    return
                if oai_agents_sdk.make_async_http_client is not make_paced_client:
                    raise RuntimeError("Retrieval HTTP factory changed while pacing was active")
                oai_agents_sdk.make_async_http_client = original
                _ACTIVE_GUARD = None

        guard._restore_factory = restore_factory
        _ACTIVE_GUARD = guard
        oai_agents_sdk.make_async_http_client = make_paced_client
    return guard
