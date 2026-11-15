#!/usr/bin/env python3
"""Send one Mac notification after the whole experiment is audited complete."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def completed_reports(directory):
    config, state = read(directory / "campaign.json"), read(directory / "status.json")
    if state.get("status") != "complete":
        return None
    watch = directory / "watch_status.json"
    if watch.exists() and read(watch).get("status") in {"repairing", "resuming"}:
        return None
    reports = []
    for job in config["jobs"]:
        job_state = state["jobs"].get(job["name"], {})
        if (
            job_state.get("status") != "complete"
            or job_state.get("stage") != "analyze"
            or job_state.get("returncode") != 0
        ):
            return None
        output = Path(job["output"])
        manifest, report = read(output / "manifest.json"), read(output / "report.json")
        identity = manifest["identity"]
        expected = len(identity["case_ids"]) * len(identity["arms"]) * len(identity["budgets"])
        coverage = report["coverage"]
        if (
            manifest.get("status") != "judged"
            or report.get("status") != "complete"
            or manifest.get("expected_result_rows") != expected
            or manifest.get("completed_result_rows") != expected
            or manifest.get("completed_score_rows") != expected
            or coverage.get("expected_rows") != expected
            or coverage.get("complete_rows") != expected
            or coverage.get("incomplete_rows") != 0
            or report["source"].get("identity_sha256") != manifest["identity_sha256"]
        ):
            return None
        for field, filename in (
            ("manifest_sha256", "manifest.json"),
            ("results_sha256", "results.jsonl"),
            ("scores_sha256", "scores.jsonl"),
        ):
            if report["source"].get(field) != sha(output / filename):
                return None
        reports.append(
            {
                "name": job["name"],
                "questions": len(identity["case_ids"]),
                "result_cells": expected,
                "summary": str(output / "RESULTS.md"),
            }
        )
    return reports


def run(directory, check_only=False):
    directory = directory.resolve()
    if check_only:
        reports = completed_reports(directory)
        print(json.dumps({"ready_to_notify": reports is not None, "reports": reports}))
        return 0
    with (directory / ".completion-notifier.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = directory / "completion_notification.json"
        if status_path.exists() and read(status_path).get("status") == "notification_submitted":
            return 0
        status = {
            "status": "waiting",
            "channel": "macOS system notification",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "poll_seconds": 30,
        }
        while True:
            status["checked_at"] = datetime.now(timezone.utc).isoformat()
            try:
                reports = completed_reports(directory)
                if reports is not None:
                    total = sum(row["result_cells"] for row in reports)
                    summary = directory / "COMPLETION.md"
                    lines = [
                        "# EviMem 全部实验完成",
                        "",
                        f"生成、评分和汇总已核验完成，共 {total:,} 项结果。",
                        "",
                    ]
                    lines += [
                        f"- {r['name']}：{r['questions']} 题，[结果报告]({r['summary']})"
                        for r in reports
                    ]
                    summary.write_text("\n".join(lines) + "\n")
                    message = (
                        f"两套实验的生成、评分和汇总均已完成，共 {total:,} 项结果。"
                        "报告见 MemEval 全量运行目录中的 COMPLETION.md。"
                    )
                    script = (
                        "on run argv\n"
                        "display notification (item 2 of argv) with title (item 1 of argv) "
                        'sound name "Glass"\nend run'
                    )
                    response = subprocess.run(
                        ["osascript", "-e", script, "EviMem 全部实验已完成", message],
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    )
                    if response.returncode != 0:
                        raise RuntimeError("macOS notification command failed")
                    status.update(
                        status="notification_submitted",
                        reports=reports,
                        summary=str(summary),
                        submitted_at=datetime.now(timezone.utc).isoformat(),
                    )
                    save(status_path, status)
                    return 0
                status.update(status="waiting")
            except Exception as exc:
                status.update(status="waiting_after_error", error_type=type(exc).__name__)
            save(status_path, status)
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    return run(args.directory, args.check)


if __name__ == "__main__":
    raise SystemExit(main())
