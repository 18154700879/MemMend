"""Keep completed retrieval checkpoints when individual query attempts time out.

Only the fresh recovery coordinator installs this adapter. Exhausted query
timeouts are deferred while the other prompt workers finish; the prompt batch
then raises before Reader/scoring. Other service failures still cancel the run.
No retrieval attempt is added and no failed query is converted into an empty row.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass
from functools import wraps
import json
from pathlib import Path
import sys
import threading
from typing import Any, Callable


FATAL_SERVICE_STATUSES = frozenset({
    "rate_limit_error", "gateway_transport_error", "authentication_error", "openai_sdk_error",
})


class QueryTimeout(RuntimeError):
    """A single query exhausted its existing attempt budget without evidence."""

    def __init__(self, *, question_id: str, status: str, attempts: int):
        self.question_id = question_id
        self.status = status
        self.attempts = attempts
        super().__init__(f"Retrieval deferred: question_id={question_id} status={status} attempts={attempts}")


class BatchTimeout(RuntimeError):
    """Other prompt workers finished, but the batch is incomplete."""

    def __init__(self, question_ids: list[str]):
        self.question_ids = tuple(sorted(set(question_ids)))
        super().__init__(
            f"Retrieval batch incomplete: {len(self.question_ids)} timed-out questions "
            f"({', '.join(self.question_ids)}); successful prompt checkpoints are retained. "
            "Reader/scoring did not start."
        )


class RetrievalServiceFailure(RuntimeError):
    def __init__(self, *, question_id: str, status: str, attempts: int):
        self.question_id = question_id
        self.status = status
        self.attempts = attempts
        super().__init__(
            f"Retrieval stopped: question_id={question_id} status={status} attempts={attempts}; "
            "no failed prompt was checkpointed."
        )


@dataclass
class _QueryResult:
    memory: Any
    question_id: str = "unknown"
    attempts: int = 0
    final: dict[str, Any] | None = None


_installation_lock = threading.Lock()
_installed = False


def runtime_policy() -> dict[str, Any]:
    return {
        "attempt_timeout": "defer_question_then_stop_before_reader_after_other_prompt_workers_finish",
        "fatal_service_statuses": sorted(FATAL_SERVICE_STATUSES),
        "extra_attempts": 0,
        "failed_prompt_checkpoints": False,
        "earlier_recovered_timeouts_deferred": False,
        "successful_empty_evidence_allowed": True,
        "as_completed_scope": "evaluation.harness synchronous prompt workers only",
    }


def install(*, on_failure: Callable[[], Any] | None, log_path: str | Path) -> Callable[[], None]:
    """Return an idempotent restore callback; ``log_path`` must be new per invocation."""
    # Backends must be loaded through their registry to avoid a clean-import cycle.
    from memory_modules.memory import AgentRunbookCV2, CodexMemory
    from evaluation import harness

    global _installed
    with _installation_lock:
        if _installed:
            raise RuntimeError("Deferred retrieval timeout adapter is already installed")
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        log = path.open("x", encoding="utf-8")
        _installed = True

    original_query = CodexMemory.query
    original_attempt = AgentRunbookCV2._run_query_attempt
    original_as_completed = harness.as_completed
    local = threading.local()
    failure_lock = threading.Lock()
    log_lock = threading.Lock()
    failure: tuple[str, str, int] | None = None

    def fail_if_stopped(memory: Any) -> None:
        with failure_lock:
            recorded = failure
        if recorded is not None:
            event = getattr(memory, "cancel_event", None)
            if event is not None:
                event.set()
            qid, status, count = recorded
            raise RetrievalServiceFailure(question_id=qid, status=status, attempts=count)

    @wraps(original_attempt)
    def observed_attempt(memory: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        fail_if_stopped(memory)
        result = original_attempt(memory, *args, **kwargs)
        frames = getattr(local, "frames", ())
        if frames and frames[-1].memory is memory:
            frame = frames[-1]
            frame.attempts += 1
            frame.question_id = str(kwargs.get("question_id", frame.question_id))
            frame.final = {"success": result.get("success"), "status": result.get("status")}
        return result

    @wraps(original_query)
    def guarded_query(memory: Any, query: str, query_image: str | None = None) -> Any:
        nonlocal failure
        if not isinstance(memory, AgentRunbookCV2):
            return original_query(memory, query, query_image=query_image)
        fail_if_stopped(memory)
        frames = getattr(local, "frames", None)
        if frames is None:
            frames = local.frames = []
        frame = _QueryResult(memory=memory)
        frames.append(frame)
        try:
            context = original_query(memory, query, query_image=query_image)
            final = frame.final
            fail_if_stopped(memory)
            if final is not None and final["success"] is False:
                status = final["status"]
                if status == "attempt_timeout":
                    raise QueryTimeout(question_id=frame.question_id, status=status, attempts=frame.attempts)
                if status in FATAL_SERVICE_STATUSES:
                    first_failure = False
                    with failure_lock:
                        if failure is None:
                            failure = (frame.question_id, status, frame.attempts)
                            first_failure = True
                    event = getattr(memory, "cancel_event", None)
                    if event is not None:
                        event.set()
                    if first_failure and on_failure is not None:
                        on_failure()
            fail_if_stopped(memory)
            return context
        finally:
            frames.pop()

    @wraps(original_as_completed)
    def completed_prompts(fs: Any, timeout: float | None = None):
        deferred: dict[str, QueryTimeout] = {}
        for future in original_as_completed(fs, timeout=timeout):
            # Never block on a future merely to inspect an exception. The
            # original iterator guarantees completion, but verify at this edge.
            exception = None
            if future.done() and not future.cancelled():
                try:
                    exception = future.exception(timeout=0)
                except CancelledError:
                    pass
            if isinstance(exception, QueryTimeout):
                if exception.question_id not in deferred:
                    deferred[exception.question_id] = exception
                    record = {"question_id": exception.question_id, "status": exception.status,
                              "attempts": exception.attempts}
                    with log_lock:
                        log.write(json.dumps(record, ensure_ascii=True) + "\n")
                        log.flush()
                    print("[retrieval-deferred] " + json.dumps(record, ensure_ascii=True),
                          file=sys.stderr, flush=True)
                continue
            yield future
        if deferred:
            raise BatchTimeout(list(deferred))

    CodexMemory.query = guarded_query
    AgentRunbookCV2._run_query_attempt = observed_attempt
    harness.as_completed = completed_prompts
    restored = False

    def restore() -> None:
        nonlocal restored
        global _installed
        with _installation_lock:
            if restored:
                return
            CodexMemory.query = original_query
            AgentRunbookCV2._run_query_attempt = original_attempt
            harness.as_completed = original_as_completed
            log.close()
            restored = True
            _installed = False

    return restore
