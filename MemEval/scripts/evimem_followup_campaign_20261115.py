#!/usr/bin/env python3
"""Run the two authorized follow-up studies only after the external campaign.

The dependency's completed_at or notification receipt is never sufficient.
The existing completion verifier checks all current answers, scores and analysis.
This supervisor writes only its own directory and the new studies' outputs.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_baselines_campaign_20261114 as base  # noqa: E402
import notify_external_baselines_completion_20261114 as completion  # noqa: E402

ROOT = base.ROOT
SELF = Path(__file__).resolve()
PYTHON = ROOT / ".venv/bin/python"
GATE_PYTHON = ROOT / ".venv-external/bin/python"
NATIVE = ROOT / "scripts/run_native_editor_20261115.py"
GATE = ROOT / "scripts/evaluate_evimem_gate_sensitivity_20261115.py"
DEFAULT_DIRECTORY = ROOT / "data/evimem_followup_runs/sol_20261115"
DEFAULT_NATIVE = ROOT / "data/native_editor_runs/sol_20261115_locomo1986"
DEFAULT_GATE = ROOT / "artifacts/evimem_gate_sensitivity_20261115"
MAX_ATTEMPTS = 3
POLL_SECONDS = 30


class FollowupError(base.CampaignError):
    pass


def require(condition, message):
    if not condition:
        raise FollowupError(message)


def stage_specs(native_run, gate_output):
    native = [str(PYTHON), str(NATIVE)]
    gate = [str(GATE_PYTHON), str(GATE)]
    narg = ["--run-dir", str(native_run)]
    garg = ["--output", str(gate_output)]
    return [
        {"key": "gate_analysis", "argv": gate + ["run"] + garg,
         "check": gate + ["status"] + garg, "field": "analysis_complete"},
        *[{"key": "native_" + action, "argv": native + [action] + narg,
           "check": native + ["status"] + narg, "field": field}
          for action, field in (("prepare", "prepared"), ("run", "generation_complete"),
                                ("score", "scoring_complete"),
                                ("analyze", "analysis_complete"))],
    ]


def source_paths():
    import run_native_editor_20261115 as native

    return sorted({SELF, NATIVE, GATE, base.SELF, Path(completion.__file__).resolve(),
                   ROOT / "experiments/evimem_gate_sensitivity_20261115.json",
                   *(ROOT / path for path in native.source_files())})


def validate_output_paths(directory, dependency, native_run, gate_output):
    paths = [Path(p).resolve() for p in (directory, dependency, native_run, gate_output)]
    for i, left in enumerate(paths):
        for right in paths[i + 1:]:
            require(left != right and left not in right.parents and right not in left.parents,
                    "Prerequisite, queue and study outputs must not overlap")


def make_plan(directory, dependency, native_run, gate_output):
    validate_output_paths(directory, dependency, native_run, gate_output)
    protocol = base.validate_protocol(dependency)
    require(dependency == base.DEFAULT_RUN.resolve(), "Unexpected prerequisite campaign")
    require(native_run != dependency and directory != dependency,
            "Follow-up paths must not overwrite the prerequisite")
    require(NATIVE.is_file() and GATE.is_file(), "Follow-up implementation is not ready")
    return {"version": 1, "directory": str(directory), "dependency_run": str(dependency),
            "dependency_protocol_sha256": base.digest(protocol),
            "native_run": str(native_run), "gate_output": str(gate_output),
            "sources": {str(p): base.file_hash(p) for p in source_paths()},
            "stages": stage_specs(native_run, gate_output), "max_attempts": MAX_ATTEMPTS,
            "poll_seconds": POLL_SECONDS, "http_timeout_seconds": 90,
            "verification_timeout_seconds": 600,
            "rpm": 100, "dependency_policy": "full generation, scoring and analysis",
            "scope": "native-answer editor controls and retrospective gate sensitivity",
            "selection_policy": "all frozen cases and configurations; no winner selection"}


def validate_plan(plan, directory):
    require(plan.get("version") == 1 and plan.get("directory") == str(directory),
            "Queue plan identity differs")
    validate_output_paths(directory, Path(plan["dependency_run"]),
                          Path(plan["native_run"]), Path(plan["gate_output"]))
    require(plan["stages"] == stage_specs(Path(plan["native_run"]), Path(plan["gate_output"])),
            "Queue commands/order changed")
    require(plan["max_attempts"] == MAX_ATTEMPTS and plan["rpm"] == 100
            and plan["http_timeout_seconds"] == 90
            and plan["verification_timeout_seconds"] == 600, "Queue operational limits differ")
    require(set(plan["sources"]) == {str(p) for p in source_paths()},
            "Prepared source inventory is incomplete or changed")
    require(all(Path(p).is_file() and base.file_hash(p) == digest
                for p, digest in plan["sources"].items()), "Prepared source changed")
    protocol = base.validate_protocol(Path(plan["dependency_run"]))
    require(base.digest(protocol) == plan["dependency_protocol_sha256"],
            "Prerequisite protocol changed")


def prepare(directory, dependency, native_run, gate_output):
    with base.locked(directory / ".prepare.lock"):
        plan = make_plan(directory, dependency, native_run, gate_output)
        path = directory / "plan.json"
        if path.exists():
            require(base.read_sealed(path) == plan, "An existing plan cannot be replaced")
        else:
            base.write_sealed(path, plan)
        return {"status": "prepared", "plan_sha256": base.digest(plan), "plan": str(path)}


def check_stage(spec):
    result = subprocess.run(spec["check"], cwd=ROOT, capture_output=True, text=True,
                            timeout=600, check=False)
    require(result.returncode == 0, "Stage status verification command failed")
    try:
        status = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise FollowupError("Stage status is not structured JSON") from exc
    require(isinstance(status, dict) and not status.get("errors"),
            "Stage status reports an integrity or verification error")
    require(type(status.get(spec["field"])) is bool, "Stage completion flag is missing")
    return status[spec["field"]], status


def matching_processes(argv):
    matches = [row for row in base.process_rows() if row["argv"] == argv]
    for row in matches:
        require(base.process_cwd(row["pid"]).resolve() == ROOT,
                "Child process working directory differs")
    require(len(matches) <= 1, "Duplicate children exist; no new work will be launched")
    return matches


def process_matches(record, row):
    return (record.get("pid") == row["pid"] and record.get("process_started") == row["started"]
            and record["argv"] == row["argv"])


class Followup:
    def __init__(self, directory, poll_seconds=POLL_SECONDS):
        self.directory = directory
        self.plan = base.read_sealed(directory / "plan.json")
        validate_plan(self.plan, directory)
        self.stop = threading.Event()
        self.poll_seconds = poll_seconds
        self.state = None

    def load_state(self):
        # Production callers hold .queue.lock before reading the mutable ledger.
        path = self.directory / "state.json"
        self.state = base.read_sealed(path) if path.exists() else {
            "version": 1, "plan_sha256": base.digest(self.plan), "created_at": base.now(),
            "stages": {}, "errors": []}
        require(self.state["plan_sha256"] == base.digest(self.plan), "Queue state plan differs")

    def save(self):
        self.state["updated_at"] = base.now()
        base.write_sealed(self.directory / "state.json", self.state)

    def event(self, name, **values):
        with (self.directory / "events.jsonl").open("a") as handle:
            handle.write(json.dumps({"at": base.now(), "event": name, **values},
                                    ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def stage(self, spec):
        return self.state["stages"].setdefault(spec["key"],
                                             {"status": "pending", "attempts": []})

    def mark_complete(self, spec, status):
        stage = self.stage(spec)
        stage.update(status="complete", completed_at=base.now(), verification=status)
        self.save()

    def monitor(self, spec, attempt, child=None):
        while not self.stop.is_set():
            if child is not None:
                code = child.poll()
                if code is not None:
                    attempt.update(status="exited", exit_code=code, completed_at=base.now())
                    self.save()
                    return
            else:
                rows = matching_processes(spec["argv"])
                if not rows:
                    attempt.update(status="exited_unobserved", completed_at=base.now())
                    self.save()
                    return
                require(process_matches(attempt, rows[0]), "Retained child identity differs")
            self.save()
            self.stop.wait(self.poll_seconds)
        attempt["status"] = "supervisor_stopped_child_retained"
        self.save()

    def execute_stage(self, spec):
        stage = self.stage(spec)
        while not self.stop.is_set():
            validate_plan(self.plan, self.directory)
            rows = matching_processes(spec["argv"])
            if rows:
                require(stage["attempts"], "Unregistered child exists")
                attempt = stage["attempts"][-1]
                # Crash between launch and PID checkpoint: adopt only the one exact command
                # reserved by this stage. The task's own output lock also excludes duplicates.
                if attempt["status"] == "launch_reserved":
                    attempt.update(pid=rows[0]["pid"], process_started=rows[0]["started"],
                                   status="adopted_after_launch_reservation")
                    self.save()
                require(process_matches(attempt, rows[0]), "Unverified retained child")
                self.event("child_adopted", stage=spec["key"], pid=rows[0]["pid"])
                self.monitor(spec, attempt)
                continue
            done, status = check_stage(spec)
            if self.stop.is_set():
                return False
            if done:
                self.mark_complete(spec, status)
                return True
            require(stage["status"] != "complete", "Previously complete artifacts changed")
            require(len(stage["attempts"]) < self.plan["max_attempts"],
                    "Stage attempt limit reached; prior attempts are preserved")
            attempt = {"number": len(stage["attempts"]) + 1, "status": "launch_reserved",
                       "reserved_at": base.now(), "argv": spec["argv"],
                       "argv_sha256": base.digest(spec["argv"])}
            stage["attempts"].append(attempt)
            stage["status"] = "running"
            self.state.update(status="running", current_stage=spec["key"])
            self.save()
            log_path = self.directory / "logs" / f"{spec['key']}.{attempt['number']}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.event("launch_reserved", stage=spec["key"], number=attempt["number"])
            if self.stop.is_set():
                attempt["status"] = "cancelled_before_launch"
                self.save()
                return False
            with log_path.open("ab") as log:
                child = subprocess.Popen(
                    spec["argv"], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
                    env={**os.environ, "PYTHONUNBUFFERED": "1", "OPENAI_TIMEOUT_SECONDS": "90",
                         "MEM0_TELEMETRY": "false"})
            attempt.update(pid=child.pid, status="running", log=str(log_path))
            rows = matching_processes(spec["argv"])
            if rows:
                require(rows[0]["pid"] == child.pid, "New child identity differs")
                attempt["process_started"] = rows[0]["started"]
            self.save()
            self.monitor(spec, attempt, child)
            if self.stop.is_set():
                return False
            done, status = check_stage(spec)
            if done:
                self.mark_complete(spec, status)
                return True
            attempt["artifact_verification"] = "incomplete"
            self.save()
            self.stop.wait(min(30, self.poll_seconds))
        return False

    def run_stages(self):
        for spec in self.plan["stages"]:
            if not self.execute_stage(spec):
                return False
        for spec in self.plan["stages"]:
            done, status = check_stage(spec)
            require(done, "Final stage verification failed")
            self.mark_complete(spec, status)
        return True

    def run(self):
        with base.locked(self.directory / ".queue.lock"):
            self.load_state()
            self.state.update(status="waiting_dependency", pid=os.getpid(), started_at=base.now())
            self.save()
            awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, close_fds=True)
            self.state["awake_pid"] = awake.pid
            self.save()
            try:
                dependency = Path(self.plan["dependency_run"])
                while not self.stop.is_set():
                    validate_plan(self.plan, self.directory)
                    try:
                        # Retain this shared lock through the follow-up chain, so the old
                        # supervisor cannot restart and alter the bound prerequisite.
                        with completion.campaign_snapshot(dependency):
                            evidence = completion.completion_evidence(dependency)
                            if evidence is not None:
                                require(not base.discover_workers(dependency),
                                        "Prerequisite workers still present")
                                self.state["dependency_evidence"] = evidence
                                self.state["dependency_verified_at"] = base.now()
                                self.save()
                                if self.run_stages():
                                    self.state.update(status="complete", completed_at=base.now(),
                                                      current_stage=None)
                                    self.save()
                                    self.write_completion()
                                    self.notify("EviMem 两项补充实验已完成",
                                                "原生答案编辑对照与门控敏感性分析均已核验完成。")
                                    return 0
                                break
                    except BlockingIOError:
                        pass
                    self.state.update(status="waiting_dependency", checked_at=base.now())
                    self.save()
                    self.stop.wait(self.poll_seconds)
                self.state["status"] = "stopped_child_retained"
                self.save()
                return 1
            except Exception as exc:
                self.state.update(status="needs_attention", error_type=type(exc).__name__,
                                  error=str(exc))
                self.state["errors"].append({"at": base.now(), "type": type(exc).__name__,
                                             "message": str(exc)})
                self.save()
                self.notify("EviMem 补充实验需要检查", "任务已保留断点，详见后续实验队列状态。")
                raise
            finally:
                if awake.poll() is None:
                    awake.terminate()
                    awake.wait(timeout=10)

    def write_completion(self):
        text = ("# 两项补充实验已完成\n\n"
                "现有三种开源方法的生成、Judge 和汇总完整核验后，已执行并验证：\n\n"
                "1. 三种方法原生答案上的选择性局部编辑、全量局部编辑和同门控整体改写。\n"
                "2. 历史固定候选上的门控分支删除及 10/20/30/40 词敏感性分析。\n\n"
                f"原生编辑结果：{self.plan['native_run']}\n\n"
                f"门控分析结果：{self.plan['gate_output']}\n\n"
                "完整阶段核验和依赖来源见 state.json，原始结果未覆盖。\n")
        (self.directory / "COMPLETION.md").write_text(text)

    def notify(self, title, message):
        # One local submission per terminal state; reserve durably before invoking.
        key = "notification_" + self.state["status"]
        if self.state.get(key):
            return
        self.state[key] = {"status": "submission_reserved", "at": base.now()}
        self.save()
        script = ('on run argv\ndisplay notification (item 2 of argv) with title '
                  '(item 1 of argv) sound name "Glass"\nend run')
        try:
            result = subprocess.run(["osascript", "-e", script, title, message],
                                    capture_output=True, timeout=20, check=False)
            self.state[key].update(status="submitted" if result.returncode == 0 else "failed",
                                   returncode=result.returncode)
        except Exception as exc:
            self.state[key].update(status="unknown", error_type=type(exc).__name__)
        self.save()


def status(directory):
    path = directory / "state.json"
    if not path.exists():
        return {"status": "not_started", "directory": str(directory)}
    value = base.read_sealed(path)
    argv = [str(PYTHON), str(SELF), "run", "--queue-dir", str(directory)]
    rows = matching_processes(argv)
    value["process_present"] = any(row["pid"] == value.get("pid") for row in rows)
    return value


def start(directory):
    plan = base.read_sealed(directory / "plan.json")
    validate_plan(plan, directory)
    with base.locked(directory / ".launch.lock"):
        try:
            with base.locked(directory / ".queue.lock"):
                pass
        except base.CampaignAlreadyRunning:
            return {"status": "already_running", "state": str(directory / "state.json")}
        rows = matching_processes([str(PYTHON), str(SELF), "run", "--queue-dir", str(directory)])
        require(not rows, "Queue launch in progress; inspect existing process")
        with (directory / "supervisor.log").open("ab") as log:
            child = subprocess.Popen([str(PYTHON), str(SELF), "run", "--queue-dir", str(directory)],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     close_fds=True)
        for _ in range(100):
            path = directory / "state.json"
            if path.exists() and base.read_sealed(path).get("pid") == child.pid:
                return {"status": "started", "pid": child.pid, "state": str(path)}
            require(child.poll() is None, "Queue exited before readiness")
            time.sleep(0.1)
        raise FollowupError("Queue readiness unconfirmed; inspect before restarting")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "start", "run", "status"))
    parser.add_argument("--queue-dir", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--dependency-run", type=Path, default=base.DEFAULT_RUN)
    parser.add_argument("--native-run", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--gate-output", type=Path, default=DEFAULT_GATE)
    args = parser.parse_args(argv)
    directory = args.queue_dir.resolve()
    if args.command == "run":
        runner = Followup(directory)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: runner.stop.set())
        return runner.run()
    if args.command == "prepare":
        value = prepare(directory, args.dependency_run.resolve(), args.native_run.resolve(),
                        args.gate_output.resolve())
    elif args.command == "start":
        value = start(directory)
    else:
        value = status(directory)
    print(json.dumps(value, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
