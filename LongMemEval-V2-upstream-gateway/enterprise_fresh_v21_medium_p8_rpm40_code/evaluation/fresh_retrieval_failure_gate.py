"""Stop a fresh run before checkpointing an exhausted retrieval service failure.

The frozen Codex query loop returns an empty context after exhausting attempts.
For the fresh run, an unavailable service must not become a normal empty-evidence
prompt. This scoped adapter observes actual attempt results in the current
thread; it neither reads historical traces nor infers failure from empty text.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import threading
from typing import Any, Callable


SERVICE_FAILURE_STATUSES = frozenset({
    "rate_limit_error",
    "gateway_transport_error",
    "authentication_error",
    "attempt_timeout",
    "openai_sdk_error",
})


class RetrievalServiceFailure(RuntimeError):
    """Fresh retrieval could not finish; Reader and scoring must not begin."""

    def __init__(self, *, question_id: str, status: str, attempts: int):
        self.question_id = question_id
        self.status = status
        self.attempts = attempts
        super().__init__(
            f"Fresh retrieval stopped: question_id={question_id} "
            f"status={status} attempts={attempts}; no failed-evidence prompt "
            "was checkpointed. Reader/scoring must not continue."
        )


@dataclass
class _QueryResult:
    memory: Any
    question_id: str
    attempts: int = 0
    final: dict[str, Any] | None = None


_installation_lock = threading.Lock()
_installed = False


def runtime_policy() -> dict[str, Any]:
    return {
        "exhausted_service_failure_policy": "abort_before_prompt_checkpoint",
        "service_failure_statuses": sorted(SERVICE_FAILURE_STATUSES),
        "earlier_recovered_failures_abort": False,
        "successful_empty_evidence_allowed": True,
        "failure_observation": "current_query_attempt_result",
        "historical_query_trace_reads": False,
    }


def install(*, on_failure: Callable[[], Any] | None = None) -> Callable[[], None]:
    """Install for the fresh source stage; return an idempotent restore callback.

    ``on_failure`` can be a rate limiter's shared ``stop_event.set``. A terminal
    service failure sets it and the memory's harness cancellation event before
    raising. Individual recoverable 429 responses do not trigger this callback.
    Only AgentRunbookCV2 is affected, and its existing attempt budget is retained.
    """
    # Import through the registry: backend-first imports create a cycle while
    # memory.py registers its backends in a clean standalone process.
    from memory_modules.memory import AgentRunbookCV2, CodexMemory

    global _installed
    with _installation_lock:
        if _installed:
            raise RuntimeError("Fresh retrieval failure gate is already installed")
        _installed = True

    original_query = CodexMemory.query
    original_attempt = AgentRunbookCV2._run_query_attempt
    local = threading.local()
    failure_lock = threading.Lock()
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
            # Keep only the status data. Never retain prompts, errors, or answers.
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
        frame = _QueryResult(memory=memory, question_id="unknown")
        frames.append(frame)
        try:
            context = original_query(memory, query, query_image=query_image)
            final = frame.final
            if final is not None and final["success"] is False and final["status"] in SERVICE_FAILURE_STATUSES:
                first_failure = False
                with failure_lock:
                    if failure is None:
                        failure = (frame.question_id, final["status"], frame.attempts)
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

    CodexMemory.query = guarded_query
    AgentRunbookCV2._run_query_attempt = observed_attempt
    restored = False

    def restore() -> None:
        nonlocal restored
        global _installed
        with _installation_lock:
            if restored:
                return
            CodexMemory.query = original_query
            AgentRunbookCV2._run_query_attempt = original_attempt
            restored = True
            _installed = False

    return restore
