"""One HTTP-attempt budget for a new campaign alongside an immutable run."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

from agents_memory.checkpoint import content_hash


class SharedRunPacer:
    """Raise the new run's shared budget only after the identified run finishes.

    A missing, malformed, or mismatched progress file never releases the reserved
    budget. Reader, Judge, and SDK retries must all use the same instance.
    """

    def __init__(
        self,
        *,
        requests_per_minute: float,
        overlap_requests_per_minute: float,
        competing_progress_path: Path | None = None,
        expected_competing_run_id: str | None = None,
        expected_competing_identity_sha256: str | None = None,
        expected_competing_questions: int = 1986,
    ):
        if not (
            math.isfinite(requests_per_minute)
            and math.isfinite(overlap_requests_per_minute)
            and 0 < overlap_requests_per_minute <= requests_per_minute
        ):
            raise ValueError("Invalid shared request budgets")
        if competing_progress_path is not None and not (
            expected_competing_run_id and expected_competing_identity_sha256
        ):
            raise ValueError("Competing campaign identity is required")
        if expected_competing_questions < 1:
            raise ValueError("Expected competing question count must be positive")
        self.requests_per_minute = requests_per_minute
        self.overlap_requests_per_minute = overlap_requests_per_minute
        self.competing_progress_path = (
            Path(competing_progress_path).resolve()
            if competing_progress_path is not None
            else None
        )
        self.expected_competing_run_id = expected_competing_run_id
        self.expected_competing_identity_sha256 = expected_competing_identity_sha256
        self.expected_competing_questions = expected_competing_questions
        self._last_started: float | None = None
        self._lock = threading.Lock()

    def public_dict(self):
        return {
            "scope": "Reader, Judge and all physical HTTP retries share one gate",
            "requests_per_minute": self.requests_per_minute,
            "overlap_requests_per_minute": self.overlap_requests_per_minute,
            "competing_progress_path": (
                str(self.competing_progress_path) if self.competing_progress_path else None
            ),
            "expected_competing_run_id": self.expected_competing_run_id,
            "expected_competing_identity_sha256": self.expected_competing_identity_sha256,
            "expected_competing_questions": self.expected_competing_questions,
            "release_condition": (
                "matching identity and full three-arm answers_complete/complete progress; "
                "absent, unreadable or mismatched evidence retains overlap budget"
            ),
        }

    def current_requests_per_minute(self):
        path = self.competing_progress_path
        if path is None:
            return self.requests_per_minute
        try:
            progress = json.loads(path.read_text())
            manifest = json.loads(path.with_name("manifest.json").read_text())
            completed = (
                manifest.get("identity_sha256") == self.expected_competing_identity_sha256
                and content_hash(manifest.get("identity"))
                == self.expected_competing_identity_sha256
                and manifest.get("identity", {}).get("run_id") == self.expected_competing_run_id
                and progress.get("run_id") == self.expected_competing_run_id
                and progress.get("status") in {"answers_complete", "complete"}
                and progress.get("n_expected") == self.expected_competing_questions
                and progress.get("n_complete_all_arms") == self.expected_competing_questions
                and all(
                    progress.get("n_by_arm", {}).get(arm) == self.expected_competing_questions
                    for arm in ("PG", "Full_VAR", "VAR_NoVerifier")
                )
                and not progress.get("errors")
            )
        except (OSError, ValueError, TypeError, AttributeError):
            completed = False
        return (
            self.requests_per_minute if completed else self.overlap_requests_per_minute
        )

    def wait(self):
        with self._lock:
            while self._last_started is not None:
                interval = 60.0 / self.current_requests_per_minute()
                delay = self._last_started + interval - time.monotonic()
                if delay <= 0:
                    break
                # Recheck completion while waiting; wall time alone never releases quota.
                time.sleep(min(delay, 1.0))
            self._last_started = time.monotonic()
