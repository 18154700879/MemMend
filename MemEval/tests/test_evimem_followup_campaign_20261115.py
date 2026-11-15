"""Operational guards for the authorized sequential follow-up campaign."""
from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evimem_followup_campaign_20261115.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("followup_20261115", SCRIPT)
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


@contextmanager
def unlocked(*args, **kwargs):
    yield


class FakeAwake:
    pid = 701

    def __init__(self):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True

    def wait(self, **kwargs):
        return 0


@pytest.fixture
def runner(tmp_path, monkeypatch):
    plan = {"version": 1, "directory": str(tmp_path), "dependency_run": "/fake/base",
            "native_run": "/fake/native", "gate_output": "/fake/gate",
            "max_attempts": 3, "stages": []}
    q.base.write_sealed(tmp_path / "plan.json", plan)
    monkeypatch.setattr(q, "validate_plan", lambda *args: None)
    result = q.Followup(tmp_path, poll_seconds=0.001)
    result.load_state()
    return result


def test_order_and_separate_outputs():
    stages = q.stage_specs(Path("/new/native"), Path("/new/gate"))
    assert [s["key"] for s in stages] == [
        "gate_analysis", "native_prepare", "native_run", "native_score", "native_analyze"]
    assert stages[0]["argv"] == [str(q.GATE_PYTHON), str(q.GATE), "run", "--output", "/new/gate"]
    assert [s["field"] for s in stages] == ["analysis_complete", "prepared",
                                            "generation_complete", "scoring_complete",
                                            "analysis_complete"]


@pytest.mark.parametrize("overlap", ["/old", "/old/sub", "/new/native", "/new/native/sub"])
def test_gate_cannot_overlap_other_outputs(overlap):
    with pytest.raises(q.FollowupError, match="overlap"):
        q.validate_output_paths(Path("/queue"), Path("/old"), Path("/new/native"), Path(overlap))


def test_constructor_does_not_read_mutable_state_before_lifetime_lock(runner, monkeypatch):
    real = q.base.read_sealed
    def read(path):
        assert Path(path).name != "state.json"
        return real(path)
    monkeypatch.setattr(q.base, "read_sealed", read)
    again = q.Followup(runner.directory)
    assert again.state is None


def test_status_does_not_accept_truthy_nonboolean(monkeypatch):
    monkeypatch.setattr(q.subprocess, "run", lambda *a, **kw:
                        SimpleNamespace(returncode=0, stdout='{"prepared": "true"}'))
    with pytest.raises(q.FollowupError, match="flag"):
        q.check_stage({"check": ["status"], "field": "prepared"})


def test_failed_status_cannot_release_next_stage(monkeypatch):
    monkeypatch.setattr(q.subprocess, "run", lambda *a, **kw:
                        SimpleNamespace(returncode=1, stdout='{"prepared": true}'))
    with pytest.raises(q.FollowupError, match="verification command"):
        q.check_stage({"check": ["status"], "field": "prepared"})


def test_true_flag_with_integrity_errors_is_rejected(monkeypatch):
    monkeypatch.setattr(q.subprocess, "run", lambda *a, **kw:
                        SimpleNamespace(returncode=0, stdout=json.dumps(
                            {"prepared": True, "errors": ["source binding changed"]})))
    with pytest.raises(q.FollowupError, match="integrity"):
        q.check_stage({"check": ["status"], "field": "prepared"})


def test_status_rejects_unstructured_output(monkeypatch):
    monkeypatch.setattr(q.subprocess, "run", lambda *a, **kw:
                        SimpleNamespace(returncode=0, stdout="looks finished"))
    with pytest.raises(q.FollowupError, match="structured JSON"):
        q.check_stage({"check": ["status"], "field": "prepared"})


def test_duplicate_processes_are_not_adopted(monkeypatch):
    row = {"pid": 3, "started": "today", "argv": ["worker"]}
    monkeypatch.setattr(q.base, "process_rows", lambda: [row, {**row, "pid": 4}])
    monkeypatch.setattr(q.base, "process_cwd", lambda pid: q.ROOT)
    with pytest.raises(q.FollowupError, match="Duplicate"):
        q.matching_processes(["worker"])


def test_process_working_directory_is_checked(monkeypatch):
    monkeypatch.setattr(q.base, "process_rows", lambda:
                        [{"pid": 3, "started": "today", "argv": ["worker"]}])
    monkeypatch.setattr(q.base, "process_cwd", lambda pid: Path("/wrong"))
    with pytest.raises(q.FollowupError, match="working directory"):
        q.matching_processes(["worker"])


def test_pid_reuse_is_rejected():
    record = {"pid": 3, "process_started": "before", "argv": ["worker"]}
    assert not q.process_matches(record, {"pid": 3, "started": "after", "argv": ["worker"]})


def test_exhausted_attempts_are_preserved(runner, monkeypatch):
    stage = {"key": "native_run", "argv": ["worker"], "check": [], "field": "generation_complete"}
    saved = runner.stage(stage)
    saved.update(attempts=[{"number": i} for i in range(1, 4)], status="running")
    monkeypatch.setattr(q, "matching_processes", lambda argv: [])
    monkeypatch.setattr(q, "check_stage", lambda spec: (False, {}))
    with pytest.raises(q.FollowupError, match="attempt limit"):
        runner.execute_stage(stage)
    assert len(saved["attempts"]) == 3


def test_completed_artifacts_are_not_silently_regenerated(runner, monkeypatch):
    stage = {"key": "native_run", "argv": ["worker"]}
    runner.stage(stage)["status"] = "complete"
    monkeypatch.setattr(q, "matching_processes", lambda argv: [])
    monkeypatch.setattr(q, "check_stage", lambda spec: (False, {}))
    with pytest.raises(q.FollowupError, match="Previously complete"):
        runner.execute_stage(stage)


def test_unregistered_worker_blocks_launch(runner, monkeypatch):
    stage = {"key": "native_run", "argv": ["worker"]}
    monkeypatch.setattr(q, "matching_processes", lambda argv:
                        [{"pid": 3, "started": "today", "argv": ["worker"]}])
    with pytest.raises(q.FollowupError, match="Unregistered"):
        runner.execute_stage(stage)


def test_already_complete_stage_does_not_launch(runner, monkeypatch):
    stage = {"key": "native_run", "argv": ["worker"]}
    monkeypatch.setattr(q, "matching_processes", lambda argv: [])
    monkeypatch.setattr(q, "check_stage", lambda spec: (True, {"generation_complete": True}))
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: pytest.fail("duplicate launch"))
    assert runner.execute_stage(stage)
    assert runner.stage(stage)["attempts"] == []


def test_exit_zero_without_verified_artifacts_does_not_advance(runner, monkeypatch):
    stage = {"key": "native_run", "argv": ["worker"]}
    launches = []
    monkeypatch.setattr(q, "matching_processes", lambda argv: [])
    monkeypatch.setattr(q, "check_stage", lambda spec: (False, {}))
    monkeypatch.setattr(runner.stop, "wait", lambda seconds: False)
    def launch(*args, **kwargs):
        launches.append(1)
        return SimpleNamespace(pid=100 + len(launches), poll=lambda: 0)
    monkeypatch.setattr(q.subprocess, "Popen", launch)
    with pytest.raises(q.FollowupError, match="attempt limit"):
        runner.execute_stage(stage)
    assert len(launches) == 3
    assert runner.stage(stage)["status"] != "complete"
    assert all(a["exit_code"] == 0 for a in runner.stage(stage)["attempts"])


def test_stop_during_status_prevents_new_launch(runner, monkeypatch):
    stage = {"key": "native_run", "argv": ["worker"]}
    monkeypatch.setattr(q, "matching_processes", lambda argv: [])
    def check(spec):
        runner.stop.set()
        return False, {}
    monkeypatch.setattr(q, "check_stage", check)
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: pytest.fail("launch after stop"))
    assert runner.execute_stage(stage) is False
    assert runner.stage(stage)["attempts"] == []


def test_dependency_wait_never_starts_studies(runner, monkeypatch):
    monkeypatch.setattr(q.base, "locked", unlocked)
    monkeypatch.setattr(q.completion, "campaign_snapshot", unlocked)
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: FakeAwake())
    def incomplete(run):
        runner.stop.set()
        return None
    monkeypatch.setattr(q.completion, "completion_evidence", incomplete)
    monkeypatch.setattr(runner, "run_stages", lambda: pytest.fail("early studies"))
    assert runner.run() == 1
    assert "dependency_evidence" not in runner.state


def test_dependency_lock_stays_held_for_entire_chain(runner, monkeypatch):
    held = {"value": False}
    @contextmanager
    def shared(run):
        held["value"] = True
        try:
            yield
        finally:
            held["value"] = False
    monkeypatch.setattr(q.base, "locked", unlocked)
    monkeypatch.setattr(q.completion, "campaign_snapshot", shared)
    monkeypatch.setattr(q.completion, "completion_evidence", lambda run: {"full": True})
    monkeypatch.setattr(q.base, "discover_workers", lambda run: [])
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: FakeAwake())
    def stages():
        assert held["value"]
        assert runner.state["dependency_evidence"] == {"full": True}
        return True
    monkeypatch.setattr(runner, "run_stages", stages)
    monkeypatch.setattr(runner, "notify", lambda *args: None)
    assert runner.run() == 0
    assert runner.state["status"] == "complete"
    assert not held["value"]


def test_dependency_workers_block_even_after_verified_files(runner, monkeypatch):
    monkeypatch.setattr(q.base, "locked", unlocked)
    monkeypatch.setattr(q.completion, "campaign_snapshot", unlocked)
    monkeypatch.setattr(q.completion, "completion_evidence", lambda run: {"full": True})
    monkeypatch.setattr(q.base, "discover_workers", lambda run: [{"pid": 1}])
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: FakeAwake())
    monkeypatch.setattr(runner, "notify", lambda *args: None)
    monkeypatch.setattr(runner, "run_stages", lambda: pytest.fail("live prerequisite worker"))
    with pytest.raises(q.FollowupError, match="workers still present"):
        runner.run()
    assert runner.state["status"] == "needs_attention"


def test_notification_is_reserved_before_submission_and_never_retried(runner, monkeypatch):
    runner.state["status"] = "complete"
    calls = []
    def submit(*args, **kwargs):
        state = q.base.read_sealed(runner.directory / "state.json")
        assert state["notification_complete"]["status"] == "submission_reserved"
        calls.append(1)
        raise TimeoutError()
    monkeypatch.setattr(q.subprocess, "run", submit)
    runner.notify("title", "body")
    runner.notify("title", "body")
    assert calls == [1]
    assert runner.state["notification_complete"]["status"] == "unknown"


def test_sealed_state_detects_corruption(runner):
    runner.save()
    path = runner.directory / "state.json"
    value = json.loads(path.read_text())
    value["plan_sha256"] = "changed"
    path.write_text(json.dumps(value))
    with pytest.raises(q.base.CampaignError, match="integrity"):
        q.Followup(runner.directory).load_state()
