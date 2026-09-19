"""Immutable, grade-independent snapshots of completed frozen generators."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from evaluation.prompt_checkpoints import file_sha256, payload_sha256, require


ROOT = Path(__file__).resolve().parents[1]


class GenerationSnapshot:
    """Validate one explicit generator protocol while holding its shared lock.

    The caller supplies the frozen protocol, required dependency inventory and
    allowed launchers. Candidate grade files are never read. UNKNOWN, malformed
    or incomplete generations remain unavailable candidates rather than being
    relabelled as a successful answer.
    """

    def __init__(self, directory, source, *, protocol, required_method_files,
                 allowed_launchers):
        self.directory, self.source = Path(directory).resolve(), Path(source).resolve()
        self.protocol = protocol
        self.required_method_files = frozenset(required_method_files)
        self.allowed_launchers = frozenset(allowed_launchers)
        require(isinstance(protocol.METHOD, str) and self.required_method_files and self.allowed_launchers,
                "Explicit generator protocol, dependencies and launchers are required")
        self.file_hashes, self.reviews, self.attempts = {}, {}, {}
        self.lock = None

    def __enter__(self):
        import fcntl
        require(self.directory.is_dir(), "Completed generation directory is required")
        require(not self.directory.is_relative_to(self.source)
                and not self.source.is_relative_to(self.directory),
                "Generation and source directories must be separate")
        self.lock = (self.directory.parent / (self.directory.name + ".lock")).open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            self._load()
        except BaseException:
            self.lock.close()
            self.lock = None
            raise
        return self

    def __exit__(self, *_):
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def _bytes(self, relative):
        path = self.directory / relative
        require(path.is_file() and not path.is_symlink(), "Generation input file is missing or symlinked")
        raw = path.read_bytes()
        self.file_hashes[relative] = hashlib.sha256(raw).hexdigest()
        return raw

    def _load(self):
        manifest = json.loads(self._bytes("pilot_manifest.json"))
        identity, fingerprint = manifest.get("identity"), manifest.get("fingerprint")
        require(isinstance(identity, dict) and payload_sha256(identity) == fingerprint,
                "Generation manifest identity mismatch")
        require(identity.get("method") == self.protocol.METHOD, "Generation protocol identity mismatch")
        invocations = manifest.get("invocations")
        require(isinstance(invocations, list) and bool(invocations), "Generation has no completed invocation")
        latest = invocations[-1]
        require(isinstance(latest, dict) and latest.get("outcome") == "complete"
                and isinstance(latest.get("completed_at_utc"), str) and latest["completed_at_utc"]
                and not latest.get("interrupted_at_utc"), "Latest generation invocation is incomplete")
        try:
            require(datetime.fromisoformat(latest["completed_at_utc"])
                    >= datetime.fromisoformat(latest["timestamp"]), "Generation completion precedes start")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid generation completion timestamps") from exc
        self.fingerprint, self.identity = fingerprint, identity
        self.source_hashes = identity.get("source_files", {})
        require(isinstance(self.source_hashes, dict) and set(self.source_hashes)
                == {"per_question.jsonl", "prompt_rows.jsonl", "run_args.json"},
                "Generation must bind all three original source files")
        self.method_hashes = identity.get("method_sha256", {})
        require(isinstance(self.method_hashes, dict)
                and self.required_method_files.issubset(self.method_hashes),
                "Generation method dependency list is incomplete")
        require(all(isinstance(name, str) and not Path(name).is_absolute()
                    and ".." not in Path(name).parts for name in self.method_hashes),
                "Invalid generation method path")
        launchers = {self.method_hashes[name] for name in self.allowed_launchers if name in self.method_hashes}
        require(identity.get("launcher_sha256") in launchers, "Generation launcher identity mismatch")
        self.selected_inputs = identity.get("selected_inputs", {})
        require(isinstance(self.selected_inputs, dict) and bool(self.selected_inputs)
                and all(isinstance(qid, str) and re.fullmatch(r"[A-Za-z0-9_-]+", qid)
                        and isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                        for qid, value in self.selected_inputs.items()), "Invalid generation input inventory")
        groups = identity.get("groups")
        require(isinstance(groups, dict) and all(isinstance(ids, list) for ids in groups.values()),
                "Invalid generation group inventory")
        group_ids = [qid for ids in groups.values() for qid in ids]
        require(len(group_ids) == len(set(group_ids)) and set(group_ids) == set(self.selected_inputs),
                "Generation groups and input inventory differ")
        rows = [json.loads(line) for line in self._bytes("review_outputs.jsonl").splitlines() if line.strip()]
        identity_keys = {"run_fingerprint", "question_id", "input_sha256"}
        for row in rows:
            require(isinstance(row, dict), "Invalid generation review row")
            qid, review, attempts = row.get("question_id"), row.get("review"), row.get("attempts")
            require(isinstance(qid, str) and qid in self.selected_inputs and qid not in self.reviews
                    and isinstance(review, dict) and isinstance(attempts, list),
                    "Generation review inventory mismatch")
            expected = {"run_fingerprint": fingerprint, "question_id": qid,
                        "input_sha256": self.selected_inputs[qid]}
            checkpoint = json.loads(self._bytes(f"review_checkpoints/{qid}/result.json"))
            require(isinstance(checkpoint, dict) and all(checkpoint.get(k) == v for k, v in expected.items()),
                    "Generation result checkpoint identity mismatch")
            require(all(k not in review or review[k] == v for k, v in expected.items())
                    and {k: v for k, v in checkpoint.items() if k not in identity_keys}
                    == {k: v for k, v in review.items() if k not in identity_keys},
                    "Generation checkpoint and review output differ")
            require(type(checkpoint.get("terminal")) is bool and isinstance(checkpoint.get("status"), str),
                    "Invalid generation result status")
            for event in attempts:
                require(isinstance(event, dict) and all(event.get(k) == v for k, v in expected.items()),
                        "Generation attempt identity mismatch")
            self.reviews[qid], self.attempts[qid] = checkpoint, attempts
        require(set(self.reviews) == set(self.selected_inputs), "Generation reviews do not cover every input")
        metrics = json.loads(self._bytes("aggregated_metrics.json"))
        require(metrics.get("method") == self.protocol.METHOD
                and metrics.get("run_fingerprint") == fingerprint and isinstance(metrics.get("transport"), dict),
                "Generation cost report identity mismatch")
        self.transport_cost = metrics["transport"]
        self.report = {"stage": "generation", "method": self.protocol.METHOD,
            "run_dir": str(self.directory), "run_fingerprint": fingerprint,
            "files_sha256": dict(self.file_hashes), "reused_completed_run": True,
            "generation_selected_questions": len(self.reviews),
            "generation_statuses": dict(Counter(r["status"] for r in self.reviews.values())),
            "transport": self.transport_cost,
            "cost_scope": "Entire completed generation run; latest-invocation wall times are not total pipeline elapsed time.",
            "selection_uses_generation_grades": False}
        self.assert_unchanged()

    def assert_unchanged(self):
        require(all((self.directory / name).is_file() and not (self.directory / name).is_symlink()
                    and file_sha256(self.directory / name) == digest
                    for name, digest in self.file_hashes.items()), "Generation inputs changed")
        require(all((self.source / name).is_file() and file_sha256(self.source / name) == digest
                    for name, digest in self.source_hashes.items()), "Original generation source files changed")
        require(all((ROOT / name).is_file() and file_sha256(ROOT / name) == digest
                    for name, digest in self.method_hashes.items()), "Frozen generation method files changed")

    def validate_inputs(self, records, prompts, question_ids):
        require(set(question_ids) == set(self.reviews), "Gate cohort must match the full generation cohort")
        for qid in question_ids:
            job = self.protocol.prepare_job(records[qid], prompts[qid])
            require(job["input_sha256"] == self.selected_inputs[qid], "Generation input reconstruction mismatch")
            expected_messages = payload_sha256(job["messages"])
            attempts = self.attempts[qid]
            require(all(e.get("messages_sha256") == expected_messages for e in attempts),
                    "Generation request messages mismatch")
            review = self.reviews[qid]
            if isinstance(review.get("validation"), dict) and "input_sha256" in review["validation"]:
                require(review["validation"]["input_sha256"] == job["input_sha256"],
                        "Generation assessment input mismatch")
            if review["status"] not in {"correction_proposed", "unchanged_proposal"}:
                continue
            validation, candidate = review.get("validation", {}), review.get("candidate_answer")
            changed = candidate != job["candidate_final"]
            require(review["terminal"] is True and review.get("decision") == "CORRECT"
                    and validation.get("valid") is True and validation.get("candidate_answer") == candidate
                    and validation.get("input_sha256") == job["input_sha256"]
                    and isinstance(candidate, str) and candidate.strip()
                    and changed == (review["status"] == "correction_proposed"),
                    "Invalid fixed generation candidate")
            matched = False
            for event in attempts:
                transport = event.get("transport", {})
                if (event.get("status") != "ok" or event.get("finish_reason") != "stop"
                        or transport.get("complete") is not True or transport.get("done_marker") is not True
                        or transport.get("finish_reason") != "stop"):
                    continue
                try:
                    checked = self.protocol.validate_assessment(
                        self.protocol.parse_assessment(event.get("response_raw")), job)
                except (ValueError, TypeError, RecursionError):
                    continue
                matched |= checked.get("valid") is True and checked.get("candidate_answer") == candidate
            require(matched, "Generation candidate has no matching complete final response")
        self.assert_unchanged()


class MultiGenerationSnapshot:
    """Join complete snapshots without disguising them as one generator.

    ``members`` maps METHOD to (directory, protocol, required files, launchers).
    All run directories must be siblings. ``directory`` is their shared parent,
    so output-overlap checks must use ``member_directories``, not ``directory``.
    Each member retains its own input identity, protocol and transport costs.
    """

    def __init__(self, members, source):
        require(isinstance(members, dict) and len(members) >= 2, "Multiple explicit generator members are required")
        self.source = Path(source).resolve()
        self.member_snapshots = {}
        for method, spec in sorted(members.items()):
            require(isinstance(spec, (tuple, list)) and len(spec) == 4, "Invalid generator member specification")
            directory, protocol, required_files, launchers = spec
            require(method == protocol.METHOD, "Generator member method mismatch")
            self.member_snapshots[method] = GenerationSnapshot(directory, self.source,
                protocol=protocol, required_method_files=required_files, allowed_launchers=launchers)
        self.member_directories = tuple(member.directory for member in self.member_snapshots.values())
        require(len(set(self.member_directories)) == len(self.member_directories), "Duplicate generation directory")
        parents = {directory.parent for directory in self.member_directories}
        require(len(parents) == 1, "Generation members must share a parent directory")
        self.directory = next(iter(parents))
        self._stack = None

    def __enter__(self):
        self._stack = ExitStack()
        try:
            for member in self.member_snapshots.values():
                self._stack.enter_context(member)
            first = next(iter(self.member_snapshots.values()))
            self.source_hashes = dict(first.source_hashes)
            cohort = set(first.reviews)
            require(all(member.source_hashes == self.source_hashes for member in self.member_snapshots.values()),
                    "Generation members have different original sources")
            require(all(set(member.reviews) == cohort for member in self.member_snapshots.values()),
                    "Generation members have different cohorts")
            self.file_hashes = {str(member.directory.relative_to(self.directory) / name): digest
                for member in self.member_snapshots.values() for name, digest in member.file_hashes.items()}
            self.reviews = {qid: {"members": {method: member.reviews[qid]
                for method, member in self.member_snapshots.items()}} for qid in sorted(cohort)}
            self.selected_inputs = {qid: payload_sha256({method: member.selected_inputs[qid]
                for method, member in self.member_snapshots.items()}) for qid in sorted(cohort)}
            self.identity = {"kind": "multi_generation_snapshot_v1", "source_files": self.source_hashes,
                "members": {method: {"run_fingerprint": member.fingerprint,
                    "relative_directory": str(member.directory.relative_to(self.directory)),
                    "files_sha256": member.file_hashes}
                    for method, member in self.member_snapshots.items()}}
            self.fingerprint = payload_sha256(self.identity)
            costs = {method: member.transport_cost for method, member in self.member_snapshots.items()}
            status_counts, seconds_by_status = Counter(), Counter()
            for cost in costs.values():
                status_counts.update(cost.get("attempt_statuses", {}))
                seconds_by_status.update(cost.get("request_seconds_by_status", {}))
            self.transport_cost = {"stage": "generation", "members": costs,
                "requests_started": sum(cost.get("requests_started", 0) for cost in costs.values()),
                "attempt_statuses": dict(status_counts), "request_seconds_by_status": dict(seconds_by_status),
                "attempts_without_usage": sum(cost.get("attempts_without_usage", 0) for cost in costs.values()),
                "sum_member_last_invocation_review_wall_seconds": sum(
                    cost.get("review_wall_seconds_this_invocation", 0) for cost in costs.values()),
                "sum_member_last_invocation_scoring_wall_seconds": sum(
                    cost.get("scoring_wall_seconds_this_invocation", 0) for cost in costs.values()),
                "cost_scope": "All member generator costs remain included; summed last-invocation wall times are not pipeline elapsed time."}
            self.report = {"stage": "generation", "kind": "multi_generation_snapshot_v1",
                "run_dir": str(self.directory), "run_fingerprint": self.fingerprint,
                "files_sha256": dict(self.file_hashes), "generation_selected_questions": len(cohort),
                "members": {method: member.report for method, member in self.member_snapshots.items()},
                "reused_completed_runs": True, "selection_uses_generation_grades": False,
                "transport": self.transport_cost}
            self.assert_unchanged()
            return self
        except BaseException:
            self._stack.close()
            self._stack = None
            raise

    def __exit__(self, *_):
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    def validate_inputs(self, records, prompts, question_ids):
        question_ids = tuple(question_ids)
        require(set(question_ids) == set(self.reviews), "Gate cohort must match all generation members")
        for member in self.member_snapshots.values():
            member.validate_inputs(records, prompts, question_ids)
        self.assert_unchanged()

    def assert_unchanged(self):
        for member in self.member_snapshots.values():
            member.assert_unchanged()
