"""Per-attempt diagnostics for the paced retrieval recovery entry.

This adapter observes wall time; it does not change the Runner watchdog or any
clock. Request-hook intervals belong to the current attempt through ContextVar,
including when the Runner creates an asyncio loop in a retrieval worker thread.
No credential, request body, prompt, response, or exception message is logged.
"""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
import json
import math
from pathlib import Path
import re
import threading
from time import monotonic as _monotonic
from typing import Any, Callable


_INSTALL_LOCK = threading.Lock()
_INSTALLED = False
_KNOWN_STATUSES = frozenset({
    "ok", "attempt_timeout", "context_budget_exceeded", "context_compaction_unavailable",
    "context_length_exceeded", "max_turns_exceeded", "authentication_error", "rate_limit_error",
    "gateway_transport_error", "tool_error", "openai_sdk_error",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identity(sandbox_dir: Any) -> tuple[str | None, int | None]:
    """Extract only the public question ID/attempt number, never an arbitrary path."""
    if not isinstance(sandbox_dir, (str, Path)):
        return None, None
    path = Path(sandbox_dir)
    if path.name != "sandbox":
        return None, None
    attempt = re.fullmatch(r"attempt_([0-9]{1,9})", path.parent.name)
    question = path.parent.parent.name
    if attempt is None or re.fullmatch(r"[0-9a-fA-F]{8}(?:-abs)?", question) is None:
        return None, None
    return question, int(attempt.group(1))


def _configured_timeout(runner: Any) -> float | None:
    value = getattr(getattr(runner, "config", None), "timeout_seconds", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = float(value)
        if math.isfinite(value) and value > 0:
            return value
    return None


@dataclass
class _Attempt:
    ordinal: int
    question_id: str | None
    attempt_index: int | None
    started: float
    started_at_utc: str
    lock: Any = field(default_factory=threading.Lock)
    request_attempts: int = 0
    admitted: int = 0
    cancelled_hooks: int = 0
    failed_hooks: int = 0
    active_hooks: int = 0
    union_started: float | None = None
    union_seconds: float = 0.0
    sum_seconds: float = 0.0

    def begin_hook(self, now: float) -> None:
        with self.lock:
            self.request_attempts += 1
            if self.active_hooks == 0:
                self.union_started = now
            self.active_hooks += 1

    def end_hook(self, began: float, now: float, outcome: str) -> None:
        with self.lock:
            self.sum_seconds += max(0.0, now - began)
            self.active_hooks -= 1
            if self.active_hooks == 0:
                assert self.union_started is not None
                self.union_seconds += max(0.0, now - self.union_started)
                self.union_started = None
            if outcome == "admitted":
                self.admitted += 1
            elif outcome == "cancelled":
                self.cancelled_hooks += 1
            else:
                self.failed_hooks += 1

    def snapshot(self, now: float) -> dict[str, Any]:
        with self.lock:
            elapsed = max(0.0, now - self.started)
            ongoing = max(0.0, now - self.union_started) if self.union_started is not None else 0.0
            union = min(elapsed, self.union_seconds + ongoing)
            return {
                "elapsed_seconds": elapsed,
                # Interval union avoids double subtraction if a future SDK
                # version allows overlapping requests within one attempt.
                "limiter_wait_seconds": union,
                "limiter_hook_seconds_sum": self.sum_seconds,
                "non_limiter_wall_seconds": max(0.0, elapsed - union),
                "request_attempts": self.request_attempts,
                "admitted_request_attempts": self.admitted,
                "cancelled_limiter_hooks": self.cancelled_hooks,
                "failed_limiter_hooks": self.failed_hooks,
                "active_limiter_hooks_at_runner_exit": self.active_hooks,
            }


def install(guard: Any, log_path: Path | str) -> Callable[[], None]:
    """Scope timing to future retrieval clients; return idempotent restoration.

    Install after the rate guard and before creating any retrieval HTTP clients.
    ``limiter_wait_seconds`` measures the complete request-hook interval (thus
    includes its small bookkeeping cost), not pure asyncio sleep time.
    ``non_limiter_wall_seconds`` includes model/network/tool work, SDK backoff,
    Runner setup and cleanup; it must not be reported as pure model latency.
    """
    from memory_modules.oai_agents_sdk import OpenAISDKRunner

    global _INSTALLED
    with _INSTALL_LOCK:
        if _INSTALLED:
            raise RuntimeError("Recovery attempt timing is already installed")
        original_run = OpenAISDKRunner.run
        original_hook = guard.before_request
        had_hook_attribute = "before_request" in vars(guard)
        previous_hook_attribute = vars(guard).get("before_request")
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("x", encoding="utf-8")
        _INSTALLED = True

    context: ContextVar[_Attempt | None] = ContextVar("recovery_retrieval_attempt", default=None)
    ledger_lock = threading.Lock()
    serial, active_runs, restored = 0, 0, False

    def begin_attempt(sandbox_dir: Any) -> _Attempt:
        nonlocal serial, active_runs
        with ledger_lock:
            if restored:
                raise RuntimeError("Recovery attempt timing has been restored")
            serial += 1
            active_runs += 1
            ordinal = serial
        qid, index = _identity(sandbox_dir)
        return _Attempt(ordinal=ordinal, question_id=qid, attempt_index=index,
                        started=_monotonic(), started_at_utc=_utc_now())

    def append_and_finish(payload: dict[str, Any]) -> None:
        nonlocal active_runs
        with ledger_lock:
            try:
                handle.write(json.dumps(payload, ensure_ascii=True, allow_nan=False) + "\n")
                handle.flush()
            finally:
                active_runs -= 1
                if restored and active_runs == 0:
                    handle.close()

    @wraps(original_hook)
    async def timed_hook(request: Any) -> None:
        state = context.get()
        if state is None:
            return await original_hook(request)
        started = _monotonic()
        state.begin_hook(started)
        outcome = "failed"
        try:
            result = await original_hook(request)
            outcome = "admitted"
            return result
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            state.end_hook(started, _monotonic(), outcome)

    @wraps(original_run)
    def timed_run(runner: Any, *args: Any, **kwargs: Any) -> Any:
        state = begin_attempt(kwargs.get("sandbox_dir"))
        token = context.set(state)
        status, timed_out = "exception", False
        try:
            result = original_run(runner, *args, **kwargs)
            kind = getattr(result, "error_kind", None)
            if kind is None:
                status = "ok" if getattr(result, "error_detail", None) is None else "openai_sdk_error"
            else:
                status = kind if kind in _KNOWN_STATUSES else "other_error"
            timed_out = bool(getattr(result, "timed_out", False))
            return result
        except (asyncio.CancelledError, KeyboardInterrupt):
            status = "interrupted"
            raise
        except SystemExit:
            status = "aborted"
            raise
        except TimeoutError:
            status, timed_out = "uncaught_timeout", True
            raise
        finally:
            try:
                payload = {
                    "event": "retrieval_attempt_timing",
                    "invocation_attempt_index": state.ordinal,
                    "question_id": state.question_id,
                    "attempt_index": state.attempt_index,
                    "started_at_utc": state.started_at_utc,
                    "ended_at_utc": _utc_now(),
                    "status": status,
                    "timed_out": timed_out,
                    "configured_runner_timeout_seconds": _configured_timeout(runner),
                    "measurement_scope": "sdk_runner_run_wall_time",
                    "limiter_measurement": "union_of_this_attempt_request_hook_intervals_including_hook_overhead",
                    "non_limiter_includes": "model_network_tools_sdk_backoff_runner_setup_and_cleanup",
                    "deadline_policy_unchanged": True,
                    **state.snapshot(_monotonic()),
                }
                append_and_finish(payload)
            finally:
                context.reset(token)

    guard.before_request = timed_hook
    OpenAISDKRunner.run = timed_run

    def restore() -> None:
        nonlocal restored
        global _INSTALLED
        with _INSTALL_LOCK:
            if restored:
                return
            if OpenAISDKRunner.run is not timed_run or guard.before_request is not timed_hook:
                raise RuntimeError("Recovery timing hooks changed while the adapter was active")
            OpenAISDKRunner.run = original_run
            if had_hook_attribute:
                guard.before_request = previous_hook_attribute
            else:
                del guard.before_request
            with ledger_lock:
                restored = True
                if active_runs == 0:
                    handle.close()
            _INSTALLED = False

    return restore
