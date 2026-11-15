#!/usr/bin/env python3
"""Detached operational supervisor for the existing frozen external-baseline run.

No scientific setting is changed. PropMem, Mem0 and SimpleMem run in separate
processes/interpreters and share the runner's one global 100-RPM transport.
Existing verified generation processes are awaited before resuming their system.
Future generation/scoring children use a configurable 90-second HTTP timeout;
attached workers keep their original timeout. Request payloads/caps are unchanged.
Three invocations are allowed per stage across supervisor restarts. An explicit,
sealed operational recovery grant can add two attempts to the two initial
external-baseline stages without resetting their original attempt history.
After all generation workers finish, one scorer exports ALL systems and a final
analysis runs, even when some generation stages exhausted their attempt bounds.

Examples (plan does not launch or write):
  python scripts/external_baselines_campaign_20261114.py plan --attach-pid 79357
  python scripts/external_baselines_campaign_20261114.py start --attach-pid 79357
  python scripts/external_baselines_campaign_20261114.py status

start detaches a supervisor with no terminal/pipe dependency. Child stdout and
stderr go to /dev/null; only structural progress, exit codes and exception types
are logged here. Native durable checkpoints/failure records remain the detailed
source of diagnostics. No credentials, environment values, raw exception text,
model responses or native console output enter supervisor logs.

One campaign lock guards the run directory. Do not manually start another
scorer/exporter while it is owned by this supervisor. Existing runner processes
are discovered and awaited; the unchanged runner's per-conversation locks guard
generation. During scoring, all generation locks and an export lock are held.
SIGTERM/SIGINT stops the supervisor without killing detached model workers;
a later run discovers and awaits them. SIGHUP is ignored.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
RUNNER = ROOT / "scripts/run_external_baselines_20261114.py"
ANALYZER = ROOT / "scripts/analyze_external_baselines_20261114.py"
DEFAULT_RUN = ROOT / "data/external_baselines_runs/sol_20261114_locomo1986"
PYTHONS = {
    "propmem": ROOT / ".venv/bin/python",
    "mem0": Path("/opt/anaconda3/envs/MABench/bin/python"),
    "simplemem": ROOT / ".venv-external/bin/python",
}
SYSTEMS = tuple(PYTHONS)
ARMS = ("native", "source_reader", "source_evimem", "source_ungated")
STAGES = {"propmem": (0,), "mem0": (100, 0), "simplemem": (10, 100, 0)}
MAX_ATTEMPTS = 3
RECOVERY_STAGES = ("generate/mem0/100", "generate/simplemem/10")
RECOVERY_EXTRA_ATTEMPTS = 2
POLL_SECONDS = 15
DEFAULT_HTTP_TIMEOUT_SECONDS = 90
HTTP_TIMEOUT_SCOPE = "future runner run/score children only; attached workers unchanged"


class CampaignError(RuntimeError):
    pass


class ProcessIdentityError(CampaignError):
    pass


class CampaignAlreadyRunning(CampaignError):
    pass


def positive_http_timeout(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("HTTP timeout must be finite and positive") from None
    if isinstance(value, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("HTTP timeout must be finite and positive")
    return seconds


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_sealed(path):
    row = json.loads(Path(path).read_text())
    expected = row.pop("record_sha256", None)
    if expected != digest(row):
        raise CampaignError("Checkpoint integrity mismatch")
    return row


def write_sealed(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = copy.deepcopy(value)
    value["record_sha256"] = digest(value)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@contextmanager
def locked(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CampaignAlreadyRunning("Another process owns the output lock") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def lexical_absolute(path, cwd=ROOT):
    # Do not resolve executable symlinks: that would bypass the selected venv.
    return Path(os.path.abspath(Path(cwd) / Path(path)))


def process_rows():
    result = subprocess.run(
        ["/bin/ps", "-axo", "pid=,lstart=,command="], capture_output=True,
        text=True, check=True, env={**os.environ, "LC_ALL": "C"},
    )
    rows = []
    pattern = re.compile(r"^\s*(\d+)\s+(\w{3}\s+\w{3}\s+\d+\s+\d\d:\d\d:\d\d\s+\d{4})\s+(.*)$")
    for line in result.stdout.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        try:
            argv = shlex.split(match[3])
        except ValueError:
            continue
        rows.append({"pid": int(match[1]), "started": " ".join(match[2].split()), "argv": argv})
    return rows


def process_cwd(pid):
    link = Path(f"/proc/{pid}/cwd")
    if link.exists():
        return Path(os.readlink(link))
    result = subprocess.run(
        ["/usr/sbin/lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
        capture_output=True, text=True, check=False,
    )
    paths = [line[1:] for line in result.stdout.splitlines() if line.startswith("n")]
    if len(paths) != 1:
        raise ProcessIdentityError("Could not verify process working directory")
    return Path(paths[0])


def parse_runner(row, cwd, run):
    """Accept only the exact known runner, run directory and interpreter policy."""
    argv = row["argv"]
    if len(argv) < 3 or lexical_absolute(argv[1], cwd) != RUNNER or Path(cwd) != ROOT:
        raise ProcessIdentityError("Process is not the expected experiment runner")
    action = argv[2]
    if action not in {"run", "score"}:
        raise ProcessIdentityError("Process is not a generation/scoring worker")
    options = {"systems": list(SYSTEMS), "limit": 0, "workers": 10,
               "stages": "all", "run_dir": DEFAULT_RUN}
    index, seen = 3, set()
    while index < len(argv):
        flag = argv[index]
        if flag not in {"--systems", "--limit", "--workers", "--stages", "--run-dir"} or flag in seen:
            raise ProcessIdentityError("Unexpected or repeated runner option")
        seen.add(flag)
        index += 1
        if flag == "--systems":
            values = []
            while index < len(argv) and not argv[index].startswith("--"):
                values.append(argv[index])
                index += 1
            options["systems"] = values
            continue
        if index == len(argv):
            raise ProcessIdentityError("Runner option has no value")
        value = argv[index]
        index += 1
        key = flag[2:].replace("-", "_")
        try:
            options[key] = int(value) if key in {"limit", "workers"} else value
        except ValueError as exc:
            raise ProcessIdentityError("Invalid numeric runner option") from exc
    if (lexical_absolute(options["run_dir"], cwd) != Path(run)
            or not options["systems"] or len(set(options["systems"])) != len(options["systems"])
            or set(options["systems"]) - set(SYSTEMS)
            or options["limit"] not in {0, 10, 100}
            or options["workers"] != 10 or options["stages"] not in {"native", "all"}):
        raise ProcessIdentityError("Runner process differs from the campaign plan")
    executable = lexical_absolute(argv[0], cwd)
    if action == "run":
        if len(options["systems"]) != 1 or executable != PYTHONS[options["systems"][0]]:
            raise ProcessIdentityError("Generation process uses an unexpected interpreter")
    elif executable != PYTHONS["propmem"]:
        raise ProcessIdentityError("Scoring process uses an unexpected interpreter")
    return {"pid": row["pid"], "started": row["started"], "argv": argv,
            "argv_sha256": digest(argv), "cwd": str(cwd), "action": action,
            "systems": options["systems"], "limit": options["limit"], "stages": options["stages"]}


def discover_workers(run):
    found = []
    for row in process_rows():
        argv = row["argv"]
        if len(argv) < 3 or Path(argv[1]).name != RUNNER.name or argv[2] not in {"run", "score"}:
            continue
        try:
            cwd = process_cwd(row["pid"])
        except ProcessIdentityError:
            if not any(r["pid"] == row["pid"] for r in process_rows()):
                continue  # Exited between the two read-only probes.
            raise
        if lexical_absolute(argv[1], cwd) != RUNNER:
            continue
        # A known runner using another explicitly named output is independent.
        if "--run-dir" in argv:
            position = argv.index("--run-dir") + 1
            if position < len(argv) and lexical_absolute(argv[position], cwd) != Path(run):
                continue
        found.append(parse_runner(row, cwd, run))
    return found


def validate_attached(pids, workers):
    all_rows = {r["pid"]: r for r in process_rows()}
    by_pid = {r["pid"]: r for r in workers}
    result = []
    for pid in pids:
        if pid in by_pid:
            result.append(by_pid[pid])
        elif pid not in all_rows:
            result.append({"pid": pid, "status": "already_exited"})
        else:
            raise ProcessIdentityError("An attached PID is alive but has another identity")
    return result


def runner_argv(run, system=None, limit=0, action="run"):
    interpreter = PYTHONS[system] if action == "run" else PYTHONS["propmem"]
    systems = [system] if action == "run" else list(SYSTEMS)
    return [str(interpreter), str(RUNNER), action, "--run-dir", str(run),
            "--systems", *systems, "--limit", str(limit), "--workers", "10", "--stages", "all"]


def validate_protocol(run):
    protocol = read_sealed(Path(run) / "protocol.json")
    if (tuple(protocol["systems"]) != SYSTEMS or tuple(protocol["arms"]) != ARMS
            or len(protocol["case_manifest"]) != 1986
            or protocol["transport"]["requests_per_minute"] != 100
            or protocol["pilot_prefix"] != 100 or protocol["smoke_prefix"] != 10):
        raise CampaignError("Unexpected frozen experiment protocol")
    for name, expected in protocol["code_sha256"].items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or file_hash(path) != expected:
            raise CampaignError("Frozen runner/shared source changed")
    for executable in PYTHONS.values():
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise CampaignError("A required interpreter is unavailable")
    return protocol


def action_plan(run, attach=(), http_timeout_seconds=DEFAULT_HTTP_TIMEOUT_SECONDS):
    http_timeout_seconds = positive_http_timeout(http_timeout_seconds)
    run = lexical_absolute(run)
    protocol = validate_protocol(run)
    workers = discover_workers(run)
    attached = validate_attached(attach, workers)
    return {
        "version": 1, "run_dir": str(run), "protocol_sha256": digest(protocol),
        "supervisor_sha256": file_hash(SELF), "analyzer_sha256": file_hash(ANALYZER),
        "interpreters": {k: str(v) for k, v in PYTHONS.items()},
        "max_new_invocations_per_stage": MAX_ATTEMPTS,
        "generation": {s: [runner_argv(run, s, n) for n in STAGES[s]] for s in SYSTEMS},
        "generation_execution": "one sequential stage chain per system, three system workers",
        "existing_verified_workers": workers, "explicit_attachments": attached,
        "scoring": runner_argv(run, action="score"),
        "analysis": [str(PYTHONS["propmem"]), str(ANALYZER), str(run)],
        "completion": "all three systems: 1986 cases x 4 arms generated and scored; complete analysis",
        "maximum_rpm": 100,
        "http_timeout_seconds": http_timeout_seconds,
        "http_timeout_scope": HTTP_TIMEOUT_SCOPE,
    }


def plan_identity(plan):
    return {k: v for k, v in plan.items()
            if k not in {"existing_verified_workers", "explicit_attachments"}}


def read_recovery(run, state, plan, *, migration_pending=False):
    """Validate the one-time grant and immutable evidence before using its limits."""
    directory = Path(run) / "campaign_supervisor"
    recovery = directory / "recovery"
    path = recovery / "allowance.json"
    if not path.exists():
        if state.get("recovery_allowance_sha256"):
            raise CampaignError("Referenced recovery allowance is missing")
        return None
    grant = read_sealed(path)
    fields = {"version", "created_at", "reason", "run_dir", "protocol_sha256",
              "supervisor_sha256", "base_attempt_limit", "extra_attempts", "parent_files",
              "evidence_files", "parent_plan_identity_sha256", "new_plan_identity_sha256"}
    if (set(grant) != fields or type(grant["version"]) is not int or grant["version"] != 1
            or not isinstance(grant["created_at"], str)
            or not isinstance(grant["reason"], str) or not grant["reason"].strip()
            or grant["run_dir"] != str(lexical_absolute(run))
            or type(grant["base_attempt_limit"]) is not int
            or grant["base_attempt_limit"] != MAX_ATTEMPTS
            or not isinstance(grant["extra_attempts"], dict)
            or set(grant["extra_attempts"]) != set(RECOVERY_STAGES)
            or any(type(v) is not int or v != RECOVERY_EXTRA_ATTEMPTS
                   for v in grant["extra_attempts"].values())):
        raise CampaignError("Invalid operational recovery allowance schema or limits")
    if (grant["protocol_sha256"] != digest(read_sealed(Path(run) / "protocol.json"))
            or grant["protocol_sha256"] != plan["protocol_sha256"]
            or grant["supervisor_sha256"] != file_hash(SELF)
            or grant["new_plan_identity_sha256"] != digest(plan_identity(plan))):
        raise CampaignError("Recovery protocol or current supervisor plan changed")
    if (not isinstance(grant["parent_files"], dict)
            or set(grant["parent_files"]) != {"state.json", "plan.json", "events.jsonl"}
            or not isinstance(grant["evidence_files"], dict) or not grant["evidence_files"]):
        raise CampaignError("Recovery evidence inventory is invalid")
    for name, expected in grant["parent_files"].items():
        if file_hash(recovery / ("prior_" + name)) != expected:
            raise CampaignError("Recovery parent snapshot changed")
    for name, expected in grant["evidence_files"].items():
        if file_hash(name) != expected:
            raise CampaignError("Recovery external evidence changed")
    parent_state = read_sealed(recovery / "prior_state.json")
    parent_plan = read_sealed(recovery / "prior_plan.json")
    old_identity = plan_identity(parent_plan)
    if (digest(old_identity) != parent_state["plan_identity_sha256"]
            or grant["parent_plan_identity_sha256"] != parent_state["plan_identity_sha256"]):
        raise CampaignError("Recovery parent plan/state binding changed")
    old_identity["supervisor_sha256"] = grant["supervisor_sha256"]
    if digest(old_identity) != grant["new_plan_identity_sha256"]:
        raise CampaignError("Recovery migration changes more than supervisor source identity")
    prior_events = (recovery / "prior_events.jsonl").read_bytes()
    if not (directory / "events.jsonl").read_bytes().startswith(prior_events):
        raise CampaignError("Original campaign event history was changed")
    for key in RECOVERY_STAGES:
        original = parent_state["stages"].get(key, {}).get("attempts", [])
        if (len(original) != MAX_ATTEMPTS
                or [a.get("number") for a in original] != list(range(1, MAX_ATTEMPTS + 1))):
            raise CampaignError("Recovery requires exhausted original stage attempts")
    for key, previous in parent_state["stages"].items():
        original = previous["attempts"]
        current = state["stages"].get(key, {}).get("attempts", [])
        if current[:len(original)] != original:
            raise CampaignError("Original campaign attempts were changed or removed")
    if not migration_pending and (
        state.get("recovery_allowance_sha256") != digest(grant)
        or state.get("plan_identity_sha256") != grant["new_plan_identity_sha256"]
    ):
        raise CampaignError("Recovery migration is incomplete; rerun prepare-recovery")
    return grant


def prepare_recovery(
    run, reason, evidence_files, http_timeout_seconds=DEFAULT_HTTP_TIMEOUT_SECONDS,
):
    """Record bounded recovery and migrate source identity; never launch a worker."""
    if not isinstance(reason, str) or not reason.strip() or not evidence_files:
        raise CampaignError("Recovery needs an explicit reason and evidence files")
    run = lexical_absolute(run)
    directory = run / "campaign_supervisor"
    recovery = directory / "recovery"
    with locked(directory / ".launch.lock"), locked(directory / ".campaign.lock"):
        plan = action_plan(run, (), http_timeout_seconds)
        if any(w["action"] == "run" and set(w["systems"]) & {"mem0", "simplemem"}
               for w in plan["existing_verified_workers"]):
            raise CampaignError("Recovery stages still have active generation workers")
        state = read_sealed(directory / "state.json")
        grant_path = recovery / "allowance.json"
        if grant_path.exists():
            grant = read_recovery(run, state, plan, migration_pending=True)
            if state.get("recovery_allowance_sha256"):
                read_recovery(run, state, plan)
                return {"status": "recovery_already_prepared", "allowance": str(grant_path),
                        "extra_attempts": grant["extra_attempts"]}
            if file_hash(directory / "state.json") != grant["parent_files"]["state.json"]:
                raise CampaignError("Cannot finish recovery migration over changed state")
        else:
            old_plan = read_sealed(directory / "plan.json")
            if digest(plan_identity(old_plan)) != state["plan_identity_sha256"]:
                raise CampaignError("Original campaign plan/state identity mismatch")
            updated = plan_identity(old_plan)
            updated["supervisor_sha256"] = file_hash(SELF)
            if updated != plan_identity(plan):
                raise CampaignError("Recovery can migrate only the supervisor source identity")
            for key in RECOVERY_STAGES:
                if len(state["stages"].get(key, {}).get("attempts", [])) != MAX_ATTEMPTS:
                    raise CampaignError("Recovery requires exhausted original stage attempts")
            evidence = {str(Path(p).resolve()): file_hash(p) for p in evidence_files}
            parent_files = {name: file_hash(directory / name)
                            for name in ("state.json", "plan.json", "events.jsonl")}
            recovery.mkdir(parents=True, exist_ok=True)
            for name in parent_files:
                target = recovery / ("prior_" + name)
                original = (directory / name).read_bytes()
                if target.exists() and target.read_bytes() != original:
                    raise CampaignError("A different recovery parent snapshot already exists")
                if not target.exists():
                    with target.open("xb") as handle:
                        handle.write(original)
                        handle.flush()
                        os.fsync(handle.fileno())
            grant = {"version": 1, "created_at": now(), "reason": reason.strip(),
                     "run_dir": str(run), "protocol_sha256": plan["protocol_sha256"],
                     "supervisor_sha256": file_hash(SELF), "base_attempt_limit": MAX_ATTEMPTS,
                     "extra_attempts": dict.fromkeys(RECOVERY_STAGES, RECOVERY_EXTRA_ATTEMPTS),
                     "parent_files": parent_files, "evidence_files": evidence,
                     "parent_plan_identity_sha256": state["plan_identity_sha256"],
                     "new_plan_identity_sha256": digest(plan_identity(plan))}
            write_sealed(grant_path, grant)
            read_recovery(run, state, plan, migration_pending=True)
        state.update(plan_identity_sha256=grant["new_plan_identity_sha256"],
                     recovery_allowance_sha256=digest(grant), status="recovery_prepared",
                     updated_at=now())
        write_sealed(directory / "plan.json", plan)
        write_sealed(directory / "state.json", state)
        with (directory / "events.jsonl").open("a") as handle:
            handle.write(json.dumps({"at": now(), "status": "operational_recovery_prepared",
                                     "allowance_sha256": digest(grant),
                                     "extra_attempts": grant["extra_attempts"]}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return {"status": "recovery_prepared", "allowance": str(grant_path),
                "extra_attempts": grant["extra_attempts"], "original_attempts_preserved": True}


class Inventory:
    def __init__(self, run, protocol):
        self.run, self.cases = Path(run), protocol["case_manifest"]
        self.cache = {}
        self.lock = threading.Lock()

    def answers(self, system, limit=0):
        result = {}
        for item in self.cases[:limit] if limit else self.cases:
            path = self.run / "cases" / system / f"{item['case_id']}.json"
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            signature = (stat.st_mtime_ns, stat.st_size)
            with self.lock:
                previous = self.cache.get(path)
            if previous is None or previous[0] != signature:
                value = read_sealed(path)
                if value.get("system") != system or any(value.get(k) != item[k] for k in item):
                    raise CampaignError("Case checkpoint identity mismatch")
                answers = value.get("answers")
                if not isinstance(answers, dict) or set(answers) - set(ARMS):
                    raise CampaignError("Malformed case arm mapping")
                compact = {}
                for arm, answer in answers.items():
                    text = answer.get("answer") if isinstance(answer, dict) else None
                    if not isinstance(text, str) or not text.strip():
                        raise CampaignError("A completed arm has no usable answer")
                    compact[arm] = text
                previous = (signature, compact)
                with self.lock:
                    self.cache[path] = previous
            result[item["case_id"]] = previous[1]
        return result

    def counts(self, system, limit=0):
        cases = self.answers(system, limit)
        expected = min(limit or len(self.cases), len(self.cases))
        return {"complete": sum(all(a in row for a in ARMS) for row in cases.values()),
                "expected": expected,
                "arms": {a: sum(a in row for row in cases.values()) for a in ARMS}}

    def score_coverage(self):
        expected = {(s, cid, arm): digest(answer) for s in SYSTEMS
                    for cid, answers in self.answers(s).items() for arm, answer in answers.items()}
        seen = set()
        path = self.run / "scores.jsonl"
        if path.exists():
            with path.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    key = (row["system"], row["case_id"], row["arm"])
                    if key in seen or key not in expected or row.get("answer_sha256") != expected[key]:
                        raise CampaignError("Score export does not bind unique completed answers")
                    metrics = row.get("score", {}).get("metrics", {})
                    if (any(type(metrics.get(k)) is not int or metrics[k] not in (0, 1)
                            for k in ("judge_accuracy", "judge_relevance", "judge_completeness"))
                            or type(metrics.get("f1")) not in (int, float)
                            or not math.isfinite(metrics["f1"]) or not 0 <= metrics["f1"] <= 1):
                        raise CampaignError("Malformed exported metrics")
                    seen.add(key)
        return {"generated_arm_rows": len(expected), "scored_arm_rows": len(seen),
                "all_generated_scored": len(seen) == len(expected),
                "planned_arm_rows": len(self.cases) * len(SYSTEMS) * len(ARMS)}


class Campaign:
    def __init__(self, run, attach=(), poll_seconds=POLL_SECONDS,
                 http_timeout_seconds=DEFAULT_HTTP_TIMEOUT_SECONDS):
        self.run = lexical_absolute(run)
        self.directory = self.run / "campaign_supervisor"
        self.attach = tuple(attach)
        self.poll_seconds = poll_seconds
        self.http_timeout_seconds = positive_http_timeout(http_timeout_seconds)
        self.stop = threading.Event()
        self.mutex = threading.RLock()
        self.state = None
        self.plan = None
        self.inventory = None

    def save(self):
        with self.mutex:
            self.state["updated_at"] = now()
            write_sealed(self.directory / "state.json", self.state)

    def event(self, status, **fields):
        with self.mutex:
            record = {"at": now(), "status": status, **fields}
            with (self.directory / "events.jsonl").open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def initialize(self):
        self.plan = action_plan(self.run, self.attach, self.http_timeout_seconds)
        identity = plan_identity(self.plan)
        path = self.directory / "state.json"
        if path.exists():
            self.state = read_sealed(path)
            if self.state["plan_identity_sha256"] != digest(identity):
                raise CampaignError("Campaign plan changed after checkpointing")
        else:
            self.state = {"version": 1, "plan_identity_sha256": digest(identity),
                          "created_at": now(), "stages": {}, "generation": {}, "errors": []}
        read_recovery(self.run, self.state, self.plan)
        self.state.update(status="running", supervisor_pid=os.getpid(), supervisor_started_at=now(),
                          attached_workers=self.plan["existing_verified_workers"],
                          http_timeout_seconds=self.http_timeout_seconds,
                          http_timeout_scope=HTTP_TIMEOUT_SCOPE)
        write_sealed(self.directory / "plan.json", self.plan)
        self.inventory = Inventory(self.run, validate_protocol(self.run))
        self.save()

    def stage(self, key):
        with self.mutex:
            return self.state["stages"].setdefault(key, {"attempts": [], "status": "pending"})

    def attempt_limit(self, key):
        grant = read_recovery(self.run, self.state, self.plan)
        return MAX_ATTEMPTS + (grant["extra_attempts"].get(key, 0) if grant else 0)

    def wait_workers(self, system=None, actions=("run",)):
        reported = set()
        while not self.stop.is_set():
            workers = [w for w in discover_workers(self.run)
                       if w["action"] in actions and (system is None or system in w["systems"])]
            if not workers:
                return True
            for worker in workers:
                identity = (worker["pid"], worker["started"], worker["argv_sha256"])
                if identity not in reported:
                    self.event("await_existing_worker", worker=worker)
                    reported.add(identity)
            if system is not None:
                with self.mutex:
                    self.state["generation"][system] = self.inventory.counts(system)
                self.save()
            self.stop.wait(self.poll_seconds)
        return False

    def execute(self, key, argv):
        """Reserve an attempt before launch; never reset bounds on restart."""
        validate_protocol(self.run)
        if file_hash(ANALYZER) != self.plan["analyzer_sha256"]:
            raise CampaignError("Analysis source changed after campaign preparation")
        with self.mutex:
            stage = self.stage(key)
            if len(stage["attempts"]) >= self.attempt_limit(key):
                return None
            attempt = {"number": len(stage["attempts"]) + 1, "status": "launch_reserved",
                       "started_at": now(), "argv": argv, "argv_sha256": digest(argv)}
            stage["attempts"].append(attempt)
            stage["status"] = "running"
            self.save()
        self.event("launch", stage=key, attempt=attempt["number"], argv=argv)
        try:
            child_env = {**os.environ, "PYTHONUNBUFFERED": "1", "MEM0_TELEMETRY": "false"}
            if (len(argv) >= 3 and lexical_absolute(argv[1]) == RUNNER
                    and argv[2] in {"run", "score"}):
                child_env["OPENAI_TIMEOUT_SECONDS"] = format(self.http_timeout_seconds, ".17g")
            process = subprocess.Popen(
                argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True,
                env=child_env,
            )
            with self.mutex:
                attempt.update(pid=process.pid, status="running")
                self.save()
            while process.poll() is None:
                if self.stop.wait(self.poll_seconds):
                    with self.mutex:
                        attempt["status"] = "supervisor_stopped_worker_retained"
                        self.save()
                    return None
                with self.mutex:
                    self.state["generation"] = {s: self.inventory.counts(s) for s in SYSTEMS}
                    self.save()
            code = process.returncode
            with self.mutex:
                attempt.update(status="exited", exit_code=code, completed_at=now())
                self.save()
            self.event("child_exited", stage=key, attempt=attempt["number"], exit_code=code)
            return code
        except Exception as exc:
            with self.mutex:
                attempt.update(status="launch_or_monitor_error", error_type=type(exc).__name__)
                self.save()
            self.event("child_error", stage=key, error_type=type(exc).__name__)
            raise

    def generate_system(self, system):
        for limit in STAGES[system]:
            key = f"generate/{system}/{limit or 'full'}"
            while not self.stop.is_set():
                if not self.wait_workers(system):
                    return False
                counts = self.inventory.counts(system, limit)
                with self.mutex:
                    stage = self.stage(key)
                    stage["counts"] = counts
                    if counts["complete"] == counts["expected"]:
                        stage["status"] = "complete"
                        self.save()
                        break
                    if len(stage["attempts"]) >= self.attempt_limit(key):
                        stage["status"] = "incomplete_attempt_limit"
                        self.save()
                        return False
                self.execute(key, runner_argv(self.run, system, limit))
                # Re-read durable answers even after nonzero exit; successful work is kept.
                if self.stop.is_set():
                    return False
                self.stop.wait(1)
            if self.stop.is_set():
                return False
        return True

    @contextmanager
    def export_locks(self):
        """Wait out external writers and exclude generation during scoring/export."""
        with locked(self.directory / ".export.lock"):
            handles = []
            try:
                while not self.stop.is_set():
                    if not self.wait_workers(actions=("run", "score")):
                        raise CampaignError("Stopped while awaiting output workers")
                    try:
                        conversations = sorted({r["conversation_id"] for r in self.inventory.cases})
                        for system in SYSTEMS:
                            for cid in conversations:
                                path = self.run / "locks" / f"{system}_{cid}.lock"
                                path.parent.mkdir(parents=True, exist_ok=True)
                                handle = path.open("a+")
                                handles.append(handle)
                                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        for handle in handles:
                            handle.close()
                        handles = []
                        self.stop.wait(self.poll_seconds)
                if self.stop.is_set():
                    raise CampaignError("Stopped before export")
                yield
            finally:
                for handle in handles:
                    handle.close()

    def finalize(self):
        with self.export_locks():
            # Always export all systems/all currently generated cases, preserving caches.
            key = "score/all/full"
            coverage = self.inventory.score_coverage()
            already_scored = self.stage(key)["status"] == "complete" and coverage["all_generated_scored"]
            while (not already_scored and not self.stop.is_set()
                   and len(self.stage(key)["attempts"]) < MAX_ATTEMPTS):
                code = self.execute(key, runner_argv(self.run, action="score"))
                coverage = self.inventory.score_coverage()
                with self.mutex:
                    self.state["scores"] = coverage
                    self.save()
                if code == 0 and coverage["all_generated_scored"]:
                    self.stage(key)["status"] = "complete"
                    self.save()
                    break
            if self.stop.is_set():
                return False
            self.state["scores"] = self.inventory.score_coverage()
            analysis_ok = False
            key = "analysis/all/full"
            summary_path = self.run / "analysis/summary.json"
            if self.stage(key)["status"] == "complete" and summary_path.exists():
                analysis_ok = json.loads(summary_path.read_text()).get("status") == "complete"
            while (not analysis_ok and len(self.stage(key)["attempts"]) < MAX_ATTEMPTS
                   and not self.stop.is_set()):
                code = self.execute(key, self.plan["analysis"])
                if code == 0 and summary_path.exists():
                    summary = json.loads(summary_path.read_text())
                    self.state["analysis_status"] = summary.get("status")
                    self.stage(key)["status"] = "complete"
                    self.save()
                    analysis_ok = summary.get("status") == "complete"
                    break
            counts = {s: self.inventory.counts(s) for s in SYSTEMS}
            self.state["generation"] = counts
            self.save()
            return (all(v["complete"] == v["expected"] for v in counts.values())
                    and self.state["scores"]["all_generated_scored"] and analysis_ok)

    def run_campaign(self):
        with locked(self.directory / ".campaign.lock"):
            self.initialize()
            self.event("supervisor_started", pid=os.getpid())
            try:
                with ThreadPoolExecutor(max_workers=len(SYSTEMS)) as pool:
                    futures = {pool.submit(self.generate_system, s): s for s in SYSTEMS}
                    for future in as_completed(futures):
                        system = futures[future]
                        try:
                            complete = future.result()
                            self.event("system_generation_finished", system=system, complete=complete)
                        except Exception as exc:
                            with self.mutex:
                                self.state["errors"].append({"stage": system, "error_type": type(exc).__name__})
                                self.save()
                            self.event("system_generation_error", system=system, error_type=type(exc).__name__)
            finally:
                complete = False
                if not self.stop.is_set():
                    try:
                        complete = self.finalize()
                    except Exception as exc:
                        self.state["errors"].append({"stage": "finalize", "error_type": type(exc).__name__})
                        self.event("finalization_error", error_type=type(exc).__name__)
                self.state["status"] = "stopped_workers_retained" if self.stop.is_set() else (
                    "complete" if complete else "incomplete_attempt_limit_or_error")
                self.state["completed_at"] = now()
                self.save()
                self.event("supervisor_finished", status_detail=self.state["status"])
            return 0 if self.state["status"] == "complete" else 1


def detached_start(run, attach, http_timeout_seconds=DEFAULT_HTTP_TIMEOUT_SECONDS):
    http_timeout_seconds = positive_http_timeout(http_timeout_seconds)
    run = lexical_absolute(run)
    plan = action_plan(run, attach, http_timeout_seconds)
    directory = run / "campaign_supervisor"
    with locked(directory / ".launch.lock"):
        # Only check availability here; the detached child holds the lock for its lifetime.
        with locked(directory / ".campaign.lock"):
            pass
        argv = [str(PYTHONS["propmem"]), str(SELF), "run", "--run-dir", str(run),
                "--http-timeout-seconds", format(http_timeout_seconds, ".17g")]
        for pid in attach:
            argv += ["--attach-pid", str(pid)]
        child = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True, close_fds=True)
        for _ in range(100):
            path = directory / "state.json"
            if path.exists():
                state = read_sealed(path)
                if state.get("supervisor_pid") == child.pid and state.get("status") == "running":
                    return {"status": "started", "pid": child.pid, "run_dir": str(run),
                            "state": str(path), "attached": plan["existing_verified_workers"]}
            if child.poll() is not None:
                raise CampaignError("Detached supervisor exited before readiness")
            time.sleep(0.1)
        raise CampaignError("Detached supervisor readiness was not confirmed; inspect status before restarting")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "start", "status", "prepare-recovery"))
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--attach-pid", type=int, action="append", default=[])
    parser.add_argument("--http-timeout-seconds", type=positive_http_timeout,
                        default=DEFAULT_HTTP_TIMEOUT_SECONDS,
                        help="HTTP timeout for future generation/scoring children (default: 90 seconds)")
    parser.add_argument("--reason", help="Explicit operational recovery reason")
    parser.add_argument("--evidence-file", type=Path, action="append", default=[],
                        help="Preserved recovery evidence file; repeat for each receipt")
    args = parser.parse_args(argv)
    run = lexical_absolute(args.run_dir)
    if any(pid < 1 for pid in args.attach_pid):
        parser.error("Process IDs must be positive")
    if args.command == "prepare-recovery":
        if args.attach_pid:
            parser.error("prepare-recovery does not attach or launch workers")
        value = prepare_recovery(run, args.reason, args.evidence_file, args.http_timeout_seconds)
    elif args.reason is not None or args.evidence_file:
        parser.error("Recovery reason/evidence options require prepare-recovery")
    elif args.command == "plan":
        value = action_plan(run, args.attach_pid, args.http_timeout_seconds)
    elif args.command == "start":
        value = detached_start(run, args.attach_pid, args.http_timeout_seconds)
    elif args.command == "status":
        path = run / "campaign_supervisor/state.json"
        value = read_sealed(path) if path.exists() else {"status": "not_started"}
        # A recorded PID alone does not establish that the supervisor is alive.
        rows = process_rows()
        pid = value.get("supervisor_pid")
        value["supervisor_process_present"] = any(
            r["pid"] == pid and len(r["argv"]) > 2 and lexical_absolute(r["argv"][1]) == SELF
            and r["argv"][2] == "run" for r in rows)
    else:
        campaign = Campaign(run, args.attach_pid, http_timeout_seconds=args.http_timeout_seconds)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda signum, frame: campaign.stop.set())
        return campaign.run_campaign()
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}))
        raise SystemExit(1) from None
