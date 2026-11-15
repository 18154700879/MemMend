#!/usr/bin/env python3
"""Submit one local macOS notification after the frozen 3 x 1986 x 4 run completes.

check is read-only. start detaches a 30-second watcher; run watches in foreground.
Only this new notifier's files and COMPLETION.md are written. A durable receipt
is committed before invoking osascript, so an interrupted/uncertain submission
is never retried automatically. A successful command does not prove the user
saw the notification. No model calls or external messages are made.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_baselines_campaign_20261114 as campaign  # noqa: E402

SELF = Path(__file__).resolve()
EXPECTED_CASES = 1986
EXPECTED_ROWS = 23832
POLL_SECONDS = 30
DIRECTORY = "completion_notifier"
RECEIPT = "notification_receipt.json"
SUBMISSION_STATES = {
    "submission_started", "notification_submitted", "submission_failed",
    "submission_outcome_unknown",
}


class CompletionVerificationError(campaign.CampaignError):
    pass


def require(condition, message):
    if not condition:
        raise CompletionVerificationError(message)


@contextmanager
def campaign_snapshot(run):
    """Read-lock the existing campaign lock; never create campaign-owned files."""
    with (run / "campaign_supervisor/.campaign.lock").open("r") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def completion_evidence(run):
    """Verify current durable artifacts; callers hold the campaign snapshot lock."""
    state_path = run / "campaign_supervisor/state.json"
    state = campaign.read_sealed(state_path)
    if state.get("status") != "complete":
        return None
    protocol = campaign.validate_protocol(run)
    manifest = protocol["case_manifest"]
    identities = {row["case_id"]: row for row in manifest}
    case_ids = sorted(identities)
    require(len(identities) == EXPECTED_CASES, "Declared case IDs are not unique/full")
    require(len({row["conversation_id"] for row in manifest}) == 10,
            "Declared conversation cohort differs")
    plan_path = run / "campaign_supervisor/plan.json"
    plan = campaign.read_sealed(plan_path)
    require(plan["run_dir"] == str(run)
            and plan["protocol_sha256"] == campaign.digest(protocol)
            and plan["supervisor_sha256"] == campaign.file_hash(campaign.SELF)
            and plan["analyzer_sha256"] == campaign.file_hash(campaign.ANALYZER)
            and state["plan_identity_sha256"] == campaign.digest(campaign.plan_identity(plan)),
            "Supervisor plan/source/protocol binding differs")
    campaign.read_recovery(run, state, plan)
    required_stages = [f"generate/{system}/{limit or 'full'}"
                       for system in campaign.SYSTEMS for limit in campaign.STAGES[system]]
    required_stages += ["score/all/full", "analysis/all/full"]
    require(state.get("completed_at") and state.get("analysis_status") == "complete"
            and all(state["stages"].get(key, {}).get("status") == "complete"
                    for key in required_stages), "Supervisor stages are incomplete")

    paths = [state_path, plan_path, run / "protocol.json", run / "scores.jsonl",
             run / "analysis/summary.json", run / "analysis/SUMMARY.md",
             campaign.SELF, campaign.ANALYZER]
    for system in campaign.SYSTEMS:
        expected = {run / "cases" / system / f"{cid}.json" for cid in case_ids}
        require(set((run / "cases" / system).glob("*.json")) == expected,
                "Case files do not match the full declared cohort")
        paths.extend(sorted(expected))
    hashes = {path: campaign.file_hash(path) for path in paths}
    inventory = campaign.Inventory(run, protocol)
    counts = {system: inventory.counts(system) for system in campaign.SYSTEMS}
    require(all(value == {"complete": EXPECTED_CASES, "expected": EXPECTED_CASES,
                          "arms": dict.fromkeys(campaign.ARMS, EXPECTED_CASES)}
                for value in counts.values()), "Generation is incomplete")
    require(state.get("generation") == counts, "Supervisor generation counts are stale")
    coverage = inventory.score_coverage()
    require(coverage == {"generated_arm_rows": EXPECTED_ROWS, "scored_arm_rows": EXPECTED_ROWS,
                         "planned_arm_rows": EXPECTED_ROWS, "all_generated_scored": True},
            "Unique current-answer score coverage is incomplete")
    require(state.get("scores") == coverage, "Supervisor score counts are stale")

    # Inventory validates seals, identities, usable answers, uniqueness and metrics.
    # Also bind exported answer text/conversation and require explicit Judge metadata.
    answers = {system: inventory.answers(system) for system in campaign.SYSTEMS}
    frozen = protocol["transport"]
    judge = {"benchmark": "locomo", "judge_model": frozen["judge_model"],
             "reasoning_effort": frozen["judge_reasoning_effort"],
             "max_output_tokens": frozen["judge_max_output_tokens"]}
    with (run / "scores.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            require(row["answer"] == answers[row["system"]][row["case_id"]][row["arm"]]
                    and row["answer_sha256"] == campaign.digest(row["answer"])
                    and row["conversation_id"] == identities[row["case_id"]]["conversation_id"],
                    "Exported score does not bind the current case/answer")
            declared = row.get("score", {}).get("protocol", {})
            require(all(declared.get(key) == value for key, value in judge.items()),
                    "Exported score lacks the frozen Judge protocol")

    summary = json.loads((run / "analysis/summary.json").read_text())
    if "record_sha256" in summary:
        summary = campaign.read_sealed(run / "analysis/summary.json")
    require(summary.get("status") == "complete" and summary.get("run_dir") == str(run)
            and summary.get("protocol") == protocol, "Analysis status/protocol/run differs")
    require(summary.get("source_sha256") == {
        "protocol.json": hashes[run / "protocol.json"],
        "scores.jsonl": hashes[run / "scores.jsonl"], "analyzer": hashes[campaign.ANALYZER],
    }, "Analysis source hashes are stale")
    cohort = summary.get("cohort", {})
    require(cohort.get("expected_cases_per_system") == EXPECTED_CASES
            and cohort.get("expected_conversations") == 10
            and cohort.get("denominator_declared") is True, "Analysis cohort is incomplete")
    require(set(summary["systems"]) == set(campaign.SYSTEMS), "Analysis systems differ")
    ids_hash = campaign.digest(case_ids)
    for system in summary["systems"].values():
        require(set(system["arms"]) == set(campaign.ARMS)
                and system["common_scored_cases"] == EXPECTED_CASES
                and system["common_scored_case_ids_sha256"] == ids_hash,
                "Analysis common cohort/arms are incomplete")
        for arm in system["arms"].values():
            require(all(arm.get(key) == EXPECTED_CASES
                        for key in ("expected_cases", "generated_cases", "scored_cases"))
                    and all(arm.get(key) == [] for key in
                            ("missing_generation", "missing_scores", "generated_unscored"))
                    and arm.get("available_cases_sha256") == ids_hash,
                    "Analysis arm coverage is incomplete")
    audit = summary.get("score_audit", {})
    require(audit.get("score_rows") == EXPECTED_ROWS
            and all(value == 0 for key, value in audit.items() if key != "score_rows"),
            "Analysis excluded/deduplicated/unbound score rows")
    require((run / "analysis/SUMMARY.md").stat().st_size > 0, "Analysis report is missing")
    require(all(campaign.file_hash(path) == value for path, value in hashes.items()),
            "Artifacts changed during completion verification")
    return {
        "verified_at": campaign.now(), "run_dir": str(run), "generation": counts,
        "scores": coverage, "protocol_sha256": campaign.digest(protocol),
        "supervisor_state_sha256": hashes[state_path], "plan_sha256": hashes[plan_path],
        "analysis_sha256": hashes[run / "analysis/summary.json"],
        "analysis_source_sha256": summary["source_sha256"],
        "case_files_sha256": campaign.digest([
            [str(path.relative_to(run)), hashes[path]] for path in sorted(hashes)
            if run / "cases" in path.parents]),
        "report": str(run / "analysis/SUMMARY.md"),
    }


def existing_receipt(run):
    path = run / DIRECTORY / RECEIPT
    if not path.exists():
        return None
    value = campaign.read_sealed(path)
    require(value.get("run_dir") == str(run) and value.get("status") in SUBMISSION_STATES,
            "Notification receipt identity/status differs")
    return value


def write_summary(run):
    target = run / "COMPLETION.md"
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w") as handle:
        handle.write("# External baselines 全部完成\n\n"
                     "PropMem、Mem0、SimpleMem 各 1,986 题、4 个实验臂的生成、评分与分析"
                     "均已核验完成，共 23,832 个唯一评分绑定。\n\n"
                     "- [分析报告](analysis/SUMMARY.md)\n"
                     "- [通知提交收据](completion_notifier/notification_receipt.json)\n\n"
                     "收据仅记录本机通知命令的提交结果，不证明用户已看到通知。\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def submit_notification(run, evidence):
    """Caller holds the notifier and campaign locks; reserve before the side effect."""
    previous = existing_receipt(run)
    if previous is not None:
        return previous
    write_summary(run)
    receipt = {
        "version": 1, "status": "submission_started", "run_dir": str(run),
        "channel": "local macOS system notification", "started_at": campaign.now(),
        "notifier_sha256": campaign.file_hash(SELF), "evidence": evidence,
        "summary": str(run / "COMPLETION.md"), "user_visibility": "unknown",
        "retry_policy": "Never automatically resubmit an existing attempt receipt",
    }
    path = run / DIRECTORY / RECEIPT
    campaign.write_sealed(path, receipt)
    script = ('on run argv\ndisplay notification (item 2 of argv) with title '
              '(item 1 of argv) sound name "Glass"\nend run')
    try:
        response = subprocess.run(
            ["osascript", "-e", script, "External baselines 全部实验已完成",
             "三个系统各1,986题、4个实验臂的生成、评分和分析均已核验完成。详见COMPLETION.md。"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        receipt.update(status="notification_submitted" if response.returncode == 0
                       else "submission_failed", returncode=response.returncode)
    except Exception as exc:
        receipt.update(status="submission_outcome_unknown", error_type=type(exc).__name__)
    receipt["command_finished_at"] = campaign.now()
    campaign.write_sealed(path, receipt)
    return receipt


def inspect(run, *, submit=False):
    previous = existing_receipt(run)
    if previous is not None:
        return {"ready_to_notify": False, "status": previous["status"],
                "receipt": str(run / DIRECTORY / RECEIPT)}
    try:
        with campaign_snapshot(run):
            evidence = completion_evidence(run)
            if evidence is None:
                return {"ready_to_notify": False, "status": "waiting"}
            if submit:
                value = submit_notification(run, evidence)
                return {"ready_to_notify": False, "status": value["status"],
                        "receipt": str(run / DIRECTORY / RECEIPT)}
            return {"ready_to_notify": True, "status": "verified_complete", "evidence": evidence}
    except (FileNotFoundError, BlockingIOError):
        return {"ready_to_notify": False, "status": "waiting"}
    except Exception as exc:
        return {"ready_to_notify": False, "status": "verification_failed",
                "error_type": type(exc).__name__}


def run_watcher(run):
    directory = run / DIRECTORY
    with campaign.locked(directory / ".notifier.lock"):
        state = {"version": 1, "pid": os.getpid(), "run_dir": str(run),
                 "started_at": campaign.now(), "poll_seconds": POLL_SECONDS,
                 "notifier_sha256": campaign.file_hash(SELF), "status": "waiting"}
        campaign.write_sealed(directory / "state.json", state)
        while True:
            outcome = inspect(run, submit=True)
            state.update(outcome, checked_at=campaign.now())
            campaign.write_sealed(directory / "state.json", state)
            if outcome["status"] in SUBMISSION_STATES:
                return 0 if outcome["status"] == "notification_submitted" else 1
            time.sleep(POLL_SECONDS)


def detached_start(run):
    directory = run / DIRECTORY
    with campaign.locked(directory / ".launch.lock"):
        previous = existing_receipt(run)
        if previous is not None:
            return {"status": previous["status"], "receipt": str(directory / RECEIPT)}
        try:
            with campaign.locked(directory / ".notifier.lock"):
                pass
        except campaign.CampaignAlreadyRunning:
            return {"status": "already_running", "state": str(directory / "state.json")}
        child = subprocess.Popen(
            [sys.executable, str(SELF), "run", "--run-dir", str(run)], cwd=campaign.ROOT,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, close_fds=True,
        )
        for _ in range(100):
            path = directory / "state.json"
            if path.exists() and campaign.read_sealed(path).get("pid") == child.pid:
                return {"status": "started", "pid": child.pid, "state": str(path)}
            if child.poll() is not None:
                raise CompletionVerificationError("Notifier exited before readiness")
            time.sleep(0.1)
        raise CompletionVerificationError("Notifier readiness unconfirmed; inspect state")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "start", "run"))
    parser.add_argument("--run-dir", type=Path, default=campaign.DEFAULT_RUN)
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    require(run.is_dir(), "Run directory is missing")
    if args.command == "run":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        return run_watcher(run)
    result = detached_start(run) if args.command == "start" else inspect(run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
