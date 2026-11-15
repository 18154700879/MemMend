"""Offline full-cohort notifier tests; subprocess notification/launch is always faked."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/notify_external_baselines_completion_20261114.py"
SPEC = importlib.util.spec_from_file_location("completion_notifier_under_test", SOURCE)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
c = m.campaign


def write(path, value, *, sealed=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if sealed:
        value = {**value, "record_sha256": c.digest(value)}
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """Real Inventory and analyzer over all 5,958 files / 23,832 score bindings."""
    run = tmp_path_factory.mktemp("external-completion")
    manifest = [{"case_id": f"case-{i:04d}", "conversation_id": f"conv-{i % 10}",
                 "group_id": f"group-{i}", "question": f"Offline question {i}?"}
                for i in range(1986)]
    protocol = {
        "systems": list(c.SYSTEMS), "arms": list(c.ARMS), "case_manifest": manifest,
        "benchmark": "locomo", "pilot_prefix": 100, "smoke_prefix": 10,
        "transport": {"requests_per_minute": 100, "judge_model": "gpt-5.2",
                      "judge_reasoning_effort": "none", "judge_max_output_tokens": 512},
        "code_sha256": {"src/agents_memory/checkpoint.py":
                        c.file_hash(ROOT / "src/agents_memory/checkpoint.py")},
    }
    write(run / "protocol.json", protocol, sealed=True)
    score = {"metrics": {"f1": 1.0, "judge_accuracy": 1, "judge_relevance": 1,
                         "judge_completeness": 1},
             "protocol": {"benchmark": "locomo", "judge_model": "gpt-5.2",
                          "reasoning_effort": "none", "max_output_tokens": 512}}
    with (run / "scores.jsonl").open("w") as handle:
        for system in c.SYSTEMS:
            for item in manifest:
                answer = f"Offline answer for {item['case_id']}"
                write(run / "cases" / system / f"{item['case_id']}.json",
                      {**item, "system": system, "status": "complete",
                       "answers": {arm: {"answer": answer} for arm in c.ARMS}}, sealed=True)
                for arm in c.ARMS:
                    handle.write(json.dumps({"system": system, "case_id": item["case_id"],
                                             "conversation_id": item["conversation_id"],
                                             "arm": arm, "answer": answer,
                                             "answer_sha256": c.digest(answer), "score": score})
                                 + "\n")
    plan = {"run_dir": str(run), "protocol_sha256": c.digest(protocol),
            "supervisor_sha256": c.file_hash(c.SELF),
            "analyzer_sha256": c.file_hash(c.ANALYZER)}
    write(run / "campaign_supervisor/plan.json", plan, sealed=True)
    inventory = c.Inventory(run, protocol)
    stages = {f"generate/{s}/{limit or 'full'}": {"status": "complete"}
              for s in c.SYSTEMS for limit in c.STAGES[s]}
    stages.update({key: {"status": "complete"}
                   for key in ("score/all/full", "analysis/all/full")})
    write(run / "campaign_supervisor/state.json", {
        "status": "complete", "completed_at": "2026-11-14T14:00:00+00:00",
        "analysis_status": "complete", "stages": stages,
        "plan_identity_sha256": c.digest(c.plan_identity(plan)),
        "generation": {s: inventory.counts(s) for s in c.SYSTEMS},
        "scores": inventory.score_coverage(),
    }, sealed=True)
    (run / "campaign_supervisor/.campaign.lock").touch()
    spec = importlib.util.spec_from_file_location("notifier_fixture_analyzer", c.ANALYZER)
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    report = analyzer.analyze_run(run, bootstrap_draws=2,
                                  reuse_audit_path=run / "absent-reuse-audit.json")
    assert report["status"] == "complete"
    write(run / "analysis/summary.json", report)
    (run / "analysis/SUMMARY.md").write_text(analyzer.markdown_report(report))
    return run


@pytest.fixture
def fixture(full_run, monkeypatch):
    monkeypatch.setattr(c, "PYTHONS", dict.fromkeys(c.SYSTEMS, Path(sys.executable)))
    originals = {}

    def edit(relative, value, *, sealed=False):
        path = full_run / relative
        originals.setdefault(path, path.read_bytes())
        if value is None:
            path.unlink()
        elif isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write(path, value, sealed=sealed)

    def forbidden(*args, **kwargs):
        pytest.fail("An actual launch/notification was attempted")

    monkeypatch.setattr(m.subprocess, "run", forbidden)
    monkeypatch.setattr(m.subprocess, "Popen", forbidden)
    yield full_run, edit
    for path, raw in originals.items():
        path.write_bytes(raw)
    shutil.rmtree(full_run / m.DIRECTORY, ignore_errors=True)
    (full_run / "COMPLETION.md").unlink(missing_ok=True)


def test_check_verifies_real_full_cohort_and_writes_nothing(fixture):
    run, _ = fixture
    before = {str(p) for p in run.rglob("*")}
    result = m.inspect(run)
    assert result["ready_to_notify"] is True
    assert result["evidence"]["scores"]["scored_arm_rows"] == 23832
    assert set(result["evidence"]["generation"]) == set(c.SYSTEMS)
    assert {str(p) for p in run.rglob("*")} == before


@pytest.mark.parametrize("boundary", ["supervisor", "generation", "scores", "analysis"])
def test_partial_work_never_notifies(fixture, boundary):
    run, edit = fixture
    if boundary == "supervisor":
        state = c.read_sealed(run / "campaign_supervisor/state.json")
        state["status"] = "incomplete_attempt_limit_or_error"
        edit("campaign_supervisor/state.json", state, sealed=True)
    elif boundary == "generation":
        case = c.read_sealed(run / "cases/mem0/case-0000.json")
        del case["answers"]["native"]
        edit("cases/mem0/case-0000.json", case, sealed=True)
    elif boundary == "scores":
        lines = (run / "scores.jsonl").read_bytes().splitlines(keepends=True)
        edit("scores.jsonl", b"".join(lines[:-1]))
    else:
        summary = json.loads((run / "analysis/summary.json").read_text())
        summary["status"] = "incomplete"
        edit("analysis/summary.json", summary)
    assert m.inspect(run, submit=True)["ready_to_notify"] is False
    assert not (run / m.DIRECTORY / m.RECEIPT).exists()


@pytest.mark.parametrize("source", ["protocol.json", "scores.jsonl", "analyzer"])
def test_stale_analysis_source_hash_never_notifies(fixture, source):
    run, edit = fixture
    summary = json.loads((run / "analysis/summary.json").read_text())
    summary["source_sha256"][source] = "0" * 64
    edit("analysis/summary.json", summary)
    assert m.inspect(run, submit=True)["status"] == "verification_failed"
    assert not (run / "COMPLETION.md").exists()


@pytest.mark.parametrize("binding", ["answer", "conversation", "judge", "duplicate"])
def test_invalid_current_case_or_score_binding_never_notifies(fixture, binding):
    run, edit = fixture
    lines = (run / "scores.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    if binding == "answer":
        row["answer"] = "An older answer"
        row["answer_sha256"] = c.digest(row["answer"])
    elif binding == "conversation":
        row["conversation_id"] = "another-conversation"
    elif binding == "judge":
        row["score"]["protocol"]["reasoning_effort"] = "high"
    else:
        lines.append(lines[0])
    lines[0] = json.dumps(row)
    edit("scores.jsonl", ("\n".join(lines) + "\n").encode())
    assert m.inspect(run, submit=True)["status"] == "verification_failed"
    assert not (run / m.DIRECTORY / m.RECEIPT).exists()


@pytest.mark.parametrize("path", ["campaign_supervisor/state.json", "protocol.json",
                                 "cases/simplemem/case-0000.json"])
def test_invalid_seal_never_notifies(fixture, path):
    run, edit = fixture
    row = json.loads((run / path).read_text())
    row["record_sha256"] = "0" * 64
    edit(path, row)
    assert m.inspect(run, submit=True)["status"] == "verification_failed"


def test_success_is_submitted_once_and_does_not_claim_visibility(fixture, monkeypatch):
    run, _ = fixture
    calls = []

    def notify(argv, **kwargs):
        reserved = c.read_sealed(run / m.DIRECTORY / m.RECEIPT)
        assert reserved["status"] == "submission_started"
        assert reserved["user_visibility"] == "unknown"
        assert (run / "COMPLETION.md").exists()
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(m.subprocess, "run", notify)
    assert m.run_watcher(run) == 0
    assert m.run_watcher(run) == 0
    assert m.detached_start(run)["status"] == "notification_submitted"
    assert len(calls) == 1
    assert calls[0][0][0:2] == ["osascript", "-e"]
    assert calls[0][1]["timeout"] == 20
    receipt = c.read_sealed(run / m.DIRECTORY / m.RECEIPT)
    assert receipt["status"] == "notification_submitted"
    assert receipt["user_visibility"] == "unknown"
    assert "delivered_at" not in receipt and "seen_at" not in receipt


@pytest.mark.parametrize("failure", ["timeout", "returncode", "crash"])
def test_uncertain_or_failed_submission_is_never_repeated(fixture, monkeypatch, failure):
    run, _ = fixture
    calls = []

    def notify(*args, **kwargs):
        calls.append(True)
        if failure == "timeout":
            raise subprocess.TimeoutExpired("private-details", 20)
        if failure == "crash":
            raise SystemExit(99)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(m.subprocess, "run", notify)
    if failure == "crash":
        with pytest.raises(SystemExit):
            m.run_watcher(run)
    else:
        assert m.run_watcher(run) == 1
    assert m.run_watcher(run) == 1
    assert len(calls) == 1
    receipt = c.read_sealed(run / m.DIRECTORY / m.RECEIPT)
    assert receipt["status"] == {"timeout": "submission_outcome_unknown",
                                 "returncode": "submission_failed",
                                 "crash": "submission_started"}[failure]
    assert "private-details" not in (run / m.DIRECTORY / m.RECEIPT).read_text()


def test_campaign_or_notifier_lock_prevents_notification_and_duplicate_start(fixture):
    run, _ = fixture
    with c.locked(run / "campaign_supervisor/.campaign.lock"):
        assert m.inspect(run, submit=True)["status"] == "waiting"
    with c.locked(run / m.DIRECTORY / ".notifier.lock"):
        assert m.detached_start(run)["status"] == "already_running"
        with pytest.raises(c.CampaignAlreadyRunning):
            m.run_watcher(run)


def test_watcher_waits_thirty_seconds_without_model_polling(fixture, monkeypatch):
    run, _ = fixture
    states = iter([{"status": "waiting"}, {"status": "notification_submitted"}])
    waits = []
    monkeypatch.setattr(m, "inspect", lambda *args, **kwargs: next(states))
    monkeypatch.setattr(m.time, "sleep", waits.append)
    assert m.run_watcher(run) == 0
    assert waits == [30]


def test_detached_start_disconnects_stdio_and_confirms_child_readiness(fixture, monkeypatch):
    run, _ = fixture
    launched = []

    def launch(argv, **kwargs):
        launched.append((argv, kwargs))
        c.write_sealed(run / m.DIRECTORY / "state.json", {"pid": 123456, "status": "waiting"})
        return SimpleNamespace(pid=123456, poll=lambda: None)

    monkeypatch.setattr(m.subprocess, "Popen", launch)
    assert m.detached_start(run)["pid"] == 123456
    argv, options = launched[0]
    assert argv == [sys.executable, str(SOURCE), "run", "--run-dir", str(run)]
    assert options["start_new_session"] and options["close_fds"]
    assert options["stdin"] == options["stdout"] == options["stderr"] == subprocess.DEVNULL
