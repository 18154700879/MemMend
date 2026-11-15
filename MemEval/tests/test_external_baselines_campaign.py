"""Operational supervisor tests: fake processes only, no model calls or launch."""

import importlib.util
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/external_baselines_campaign_20261114.py"
SPEC = importlib.util.spec_from_file_location("campaign_under_test", SOURCE)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def worker(system="propmem", limit=0):
    return {"pid": 12345, "started": "Sat Nov 14 10:00:00 2026",
            "argv": m.runner_argv(m.DEFAULT_RUN, system, limit)}


def test_process_identity_requires_exact_script_cwd_interpreter_and_options():
    row = worker("mem0", 10)
    parsed = m.parse_runner(row, m.ROOT, m.DEFAULT_RUN)
    assert parsed["systems"] == ["mem0"] and parsed["limit"] == 10
    for changed in [
        {**row, "argv": [str(m.PYTHONS["propmem"]), *row["argv"][1:]]},
        {**row, "argv": [*row["argv"], "--model", "unapproved-model"]},
        {**row, "argv": [*row["argv"], "--limit", "100"]},
    ]:
        with pytest.raises(m.ProcessIdentityError):
            m.parse_runner(changed, m.ROOT, m.DEFAULT_RUN)
    with pytest.raises(m.ProcessIdentityError):
        m.parse_runner(row, Path("/another/directory"), m.DEFAULT_RUN)
    with pytest.raises(m.ProcessIdentityError):
        m.parse_runner(row, m.ROOT, Path("/another/run"))


def test_generation_argv_preserves_virtualenv_and_fixed_conditions():
    for system in m.SYSTEMS:
        argv = m.runner_argv(m.DEFAULT_RUN, system, 100)
        assert argv[0] == str(m.PYTHONS[system])
        assert argv[-4:] == ["--workers", "10", "--stages", "all"]
        assert argv[argv.index("--limit") + 1] == "100"
    score = m.runner_argv(m.DEFAULT_RUN, action="score")
    assert score[score.index("--systems") + 1:score.index("--limit")] == list(m.SYSTEMS)
    assert score[score.index("--limit") + 1] == "0"


def test_explicit_attachment_checks_pid_identity_not_just_liveness(monkeypatch):
    row = worker()
    parsed = m.parse_runner(row, m.ROOT, m.DEFAULT_RUN)
    monkeypatch.setattr(m, "process_rows", lambda: [row, {"pid": 999, "argv": ["unrelated"]}])
    assert m.validate_attached([row["pid"]], [parsed]) == [parsed]
    assert m.validate_attached([888], [parsed]) == [{"pid": 888, "status": "already_exited"}]
    with pytest.raises(m.ProcessIdentityError):
        m.validate_attached([999], [parsed])


def test_output_lock_prevents_two_supervisors(tmp_path):
    path = tmp_path / "guard.lock"
    with m.locked(path):
        with pytest.raises(m.CampaignAlreadyRunning):
            with m.locked(path):
                pass
    with m.locked(path):
        pass


class FakeInventory:
    def __init__(self):
        self.completed = set()
        self.cases = [{"conversation_id": "conv-26"}]

    def counts(self, system, limit=0):
        expected = limit or 1986
        complete = (system, limit) in self.completed or (system, 0) in self.completed
        return {"complete": expected if complete else 0, "expected": expected,
                "arms": dict.fromkeys(m.ARMS, expected if complete else 0)}


def bare_campaign(tmp_path, monkeypatch):
    c = m.Campaign(tmp_path, poll_seconds=0)
    c.directory.mkdir()
    c.state = {"stages": {}, "generation": {}, "errors": []}
    c.inventory = FakeInventory()
    c.plan = {"analysis": ["fake-analysis"]}
    monkeypatch.setattr(c.stop, "wait", lambda seconds: False)
    monkeypatch.setattr(c, "wait_workers", lambda *args, **kwargs: True)
    return c


@pytest.mark.parametrize("system,expected", [("propmem", [0]), ("mem0", [100, 0]), ("simplemem", [10, 100, 0])])
def test_ordered_stage_chains_use_exact_limits_and_stop_at_complete(tmp_path, monkeypatch, system, expected):
    c = bare_campaign(tmp_path, monkeypatch)
    invoked = []

    def execute(key, argv):
        limit = int(argv[argv.index("--limit") + 1])
        invoked.append(limit)
        c.stage(key)["attempts"].append({"number": 1})
        c.inventory.completed.add((system, limit))
        return 0

    monkeypatch.setattr(c, "execute", execute)
    assert c.generate_system(system)
    assert invoked == expected
    assert c.generate_system(system)
    assert invoked == expected  # Resume never regenerates a completed stage.


def test_incomplete_generation_has_three_persistent_attempts_and_no_full_escalation(tmp_path, monkeypatch):
    c = bare_campaign(tmp_path, monkeypatch)
    invoked = []

    def execute(key, argv):
        invoked.append(key)
        c.stage(key)["attempts"].append({"number": len(invoked), "exit_code": 1})
        c.save()
        return 1

    monkeypatch.setattr(c, "execute", execute)
    assert c.generate_system("mem0") is False
    assert invoked == ["generate/mem0/100"] * 3
    c.state = m.read_sealed(c.directory / "state.json")  # A supervisor restart preserves bounds.
    assert c.generate_system("mem0") is False
    assert len(invoked) == 3
    assert c.stage("generate/mem0/100")["status"] == "incomplete_attempt_limit"


def test_finalization_runs_after_generation_error_without_raw_error_logging(tmp_path, monkeypatch):
    c = m.Campaign(tmp_path)
    finalized = []

    def initialize():
        c.state = {"stages": {}, "generation": {}, "errors": []}

    def generation(system):
        if system == "mem0":
            raise RuntimeError("SECRET_MUST_NOT_BE_LOGGED")
        return True

    monkeypatch.setattr(c, "initialize", initialize)
    monkeypatch.setattr(c, "generate_system", generation)
    monkeypatch.setattr(c, "finalize", lambda: finalized.append(True) or False)
    assert c.run_campaign() == 1
    assert finalized == [True]
    assert c.state["status"] == "incomplete_attempt_limit_or_error"
    assert "SECRET_MUST_NOT_BE_LOGGED" not in (c.directory / "events.jsonl").read_text()
    assert "SECRET_MUST_NOT_BE_LOGGED" not in (c.directory / "state.json").read_text()


def test_export_phase_holds_all_generation_locks(tmp_path, monkeypatch):
    c = bare_campaign(tmp_path, monkeypatch)
    with c.export_locks():
        for system in m.SYSTEMS:
            with pytest.raises(m.CampaignAlreadyRunning):
                with m.locked(tmp_path / "locks" / f"{system}_conv-26.lock"):
                    pass
    with m.locked(tmp_path / "locks/propmem_conv-26.lock"):
        pass


@pytest.mark.parametrize("score_succeeds", [True, False])
def test_final_scorer_uses_all_systems_analysis_still_runs_and_resume_is_bounded(tmp_path, monkeypatch, score_succeeds):
    c = bare_campaign(tmp_path, monkeypatch)
    c.inventory.completed.update((s, 0) for s in m.SYSTEMS)
    observed = {"scored": False}
    calls = []

    def coverage():
        return {"generated_arm_rows": 23832, "planned_arm_rows": 23832,
                "scored_arm_rows": 23832 if observed["scored"] else 0,
                "all_generated_scored": observed["scored"]}

    def execute(key, argv):
        calls.append(key)
        c.stage(key)["attempts"].append({"number": len(c.stage(key)["attempts"]) + 1})
        if key.startswith("score/"):
            assert argv == m.runner_argv(c.run, action="score")
            observed["scored"] = score_succeeds
            return 0 if score_succeeds else 1
        path = c.run / "analysis/summary.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"status": "complete" if score_succeeds else "incomplete"}))
        return 0

    monkeypatch.setattr(c.inventory, "score_coverage", coverage, raising=False)
    monkeypatch.setattr(c, "execute", execute)
    assert c.finalize() is score_succeeds
    assert calls.count("score/all/full") == (1 if score_succeeds else 3)
    assert calls[-1] == "analysis/all/full"
    assert c.finalize() is score_succeeds
    assert calls.count("score/all/full") == (1 if score_succeeds else 3)
    if score_succeeds:
        assert calls == ["score/all/full", "analysis/all/full"]


def test_inventory_validates_seals_case_bindings_and_score_rows(tmp_path):
    case = {"case_id": "case_a", "conversation_id": "conv-26", "group_id": "group_a", "question": "Tea?"}
    inventory = m.Inventory(tmp_path, {"case_manifest": [case]})
    path = tmp_path / "cases/propmem/case_a.json"
    state = {**case, "system": "propmem", "answers": {a: {"answer": "Tea"} for a in m.ARMS}}
    m.write_sealed(path, state)
    assert inventory.counts("propmem")["complete"] == 1
    rows = [{"system": "propmem", "case_id": "case_a", "arm": a, "answer_sha256": m.digest("Tea"),
             "score": {"metrics": {"f1": 1.0, "judge_accuracy": 1, "judge_relevance": 1, "judge_completeness": 1}}}
            for a in m.ARMS]
    score_path = tmp_path / "scores.jsonl"
    score_path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert inventory.score_coverage()["all_generated_scored"]
    score_path.write_text("\n".join(map(json.dumps, rows + [rows[0]])) + "\n")
    with pytest.raises(m.CampaignError, match="unique completed answers"):
        inventory.score_coverage()
    m.write_sealed(path, {**state, "question": "changed"})
    with pytest.raises(m.CampaignError, match="identity mismatch"):
        inventory.counts("propmem")


@pytest.mark.parametrize("timeout", [90, 75.25])
def test_detached_launch_has_no_terminal_pipe_or_raw_output_logs(tmp_path, monkeypatch, timeout):
    monkeypatch.setattr(m, "action_plan", lambda *args: {"existing_verified_workers": []})
    captured = []

    def fake_popen(argv, **kwargs):
        captured.append((argv, kwargs))
        m.write_sealed(tmp_path / "campaign_supervisor/state.json", {"supervisor_pid": 555, "status": "running"})
        return SimpleNamespace(pid=555, poll=lambda: None)

    monkeypatch.setattr(m.subprocess, "Popen", fake_popen)
    assert m.detached_start(tmp_path, [], timeout)['pid'] == 555
    argv, kwargs = captured[0]
    assert kwargs["start_new_session"] and kwargs["close_fds"]
    assert kwargs["stdout"] == kwargs["stderr"] == kwargs["stdin"] == subprocess.DEVNULL
    assert argv[2] == "run"
    assert float(argv[argv.index("--http-timeout-seconds") + 1]) == timeout
    assert "env" not in kwargs  # Pass the setting by CLI, not supervisor environment.


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), float("-inf"), True, None, "invalid"])
def test_http_timeout_must_be_finite_and_positive(tmp_path, timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        m.Campaign(tmp_path, http_timeout_seconds=timeout)


@pytest.mark.parametrize("argv,expected", [([], 90), (["--http-timeout-seconds", "75.25"], 75.25)])
def test_cli_forwards_default_and_custom_timeout(monkeypatch, capsys, argv, expected):
    observed = []

    def plan(run, attach, timeout):
        observed.append(timeout)
        return {"http_timeout_seconds": timeout}

    monkeypatch.setattr(m, "action_plan", plan)
    assert m.main(["plan", *argv]) == 0
    assert observed == [expected]
    assert json.loads(capsys.readouterr().out)["http_timeout_seconds"] == expected


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf", "invalid"])
def test_cli_rejects_invalid_timeout_before_planning(monkeypatch, capsys, timeout):
    def unexpected_plan(*args):
        pytest.fail("Invalid timeout reached planning")

    monkeypatch.setattr(m, "action_plan", unexpected_plan)
    with pytest.raises(SystemExit) as caught:
        m.main(["plan", "--http-timeout-seconds", timeout])
    assert caught.value.code == 2
    capsys.readouterr()


def test_timeout_is_sealed_in_plan_state_and_restart_identity(tmp_path, monkeypatch):
    row = worker("simplemem", 10)
    row["argv"][row["argv"].index("--run-dir") + 1] = str(tmp_path)
    monkeypatch.setattr(m, "process_rows", lambda: [row])
    monkeypatch.setattr(m, "process_cwd", lambda pid: m.ROOT)
    monkeypatch.setattr(m, "validate_protocol", lambda run: {"case_manifest": []})
    campaign = m.Campaign(tmp_path, attach=[row["pid"]], http_timeout_seconds=75.25)
    campaign.initialize()
    plan = m.read_sealed(campaign.directory / "plan.json")
    state = m.read_sealed(campaign.directory / "state.json")
    assert plan["http_timeout_seconds"] == state["http_timeout_seconds"] == 75.25
    assert plan["http_timeout_scope"] == state["http_timeout_scope"] == m.HTTP_TIMEOUT_SCOPE
    # `env ... python ...` execs Python, so discovery sees this unchanged Python argv.
    assert plan["existing_verified_workers"][0]["argv"] == row["argv"]
    assert state["attached_workers"] == plan["existing_verified_workers"]
    assert "http_timeout_seconds" not in state["attached_workers"][0]
    m.Campaign(tmp_path, http_timeout_seconds=75.25).initialize()
    with pytest.raises(m.CampaignError, match="plan changed"):
        m.Campaign(tmp_path, http_timeout_seconds=90).initialize()


@pytest.mark.parametrize("action", ["run", "score", "analysis"])
@pytest.mark.parametrize("inherited_timeout", [None, "600"])
def test_timeout_override_only_reaches_future_runner_children(tmp_path, monkeypatch, action, inherited_timeout):
    campaign = bare_campaign(tmp_path, monkeypatch)
    campaign.http_timeout_seconds = 75.25
    campaign.plan["analyzer_sha256"] = m.file_hash(m.ANALYZER)
    monkeypatch.setattr(m, "validate_protocol", lambda run: {})
    if inherited_timeout is None:
        monkeypatch.delenv("OPENAI_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", inherited_timeout)
    observed = []

    def fake_popen(argv, **kwargs):
        observed.append(kwargs["env"])
        return SimpleNamespace(pid=444, poll=lambda: 0, returncode=0)

    monkeypatch.setattr(m.subprocess, "Popen", fake_popen)
    argv = ([str(m.PYTHONS["propmem"]), str(m.ANALYZER), str(tmp_path)] if action == "analysis"
            else m.runner_argv(tmp_path, system="propmem", action=action))
    assert campaign.execute(f"{action}/test", argv) == 0
    child_env = observed[0]
    assert child_env.get("OPENAI_TIMEOUT_SECONDS") == (
        inherited_timeout if action == "analysis" else "75.25")
    assert os.environ.get("OPENAI_TIMEOUT_SECONDS") == inherited_timeout
    assert child_env["MEM0_TELEMETRY"] == "false"


def recovery_parent(tmp_path, monkeypatch):
    protocol = {"case_manifest": []}
    monkeypatch.setattr(m, "validate_protocol", lambda run: protocol)
    monkeypatch.setattr(m, "discover_workers", lambda run: [])
    monkeypatch.setattr(m, "process_rows", lambda: [])
    m.write_sealed(tmp_path / "protocol.json", protocol)
    plan = m.action_plan(tmp_path)
    plan["supervisor_sha256"] = "old-supervisor-source"
    state = {
        "version": 1, "status": "stopped_workers_retained", "errors": [], "generation": {},
        "plan_identity_sha256": m.digest(m.plan_identity(plan)),
        "stages": {
            key: {"status": "incomplete_attempt_limit", "attempts": [
                {"number": number, "status": "exited", "exit_code": 1}
                for number in range(1, 4)
            ]} for key in m.RECOVERY_STAGES
        },
    }
    directory = tmp_path / "campaign_supervisor"
    m.write_sealed(directory / "plan.json", plan)
    m.write_sealed(directory / "state.json", state)
    (directory / "events.jsonl").write_text('{"status":"prior_network_failure"}\n')
    evidence = tmp_path / "network_recovered.json"
    evidence.write_text('{"embedding_count":16,"status":"complete"}\n')
    return directory, state, evidence


def test_explicit_recovery_preserves_history_and_allows_only_two_more_attempts(
    tmp_path, monkeypatch,
):
    directory, original, evidence = recovery_parent(tmp_path, monkeypatch)
    snapshots = {name: (directory / name).read_bytes()
                 for name in ("state.json", "plan.json", "events.jsonl")}
    result = m.prepare_recovery(tmp_path, "Network service recovered", [evidence])
    assert result["status"] == "recovery_prepared"
    assert result["extra_attempts"] == dict.fromkeys(m.RECOVERY_STAGES, 2)
    migrated = m.read_sealed(directory / "state.json")
    assert migrated["stages"] == original["stages"]
    for name, content in snapshots.items():
        assert (directory / "recovery" / ("prior_" + name)).read_bytes() == content

    campaign = m.Campaign(tmp_path, poll_seconds=0)
    campaign.initialize()
    campaign.inventory = FakeInventory()
    monkeypatch.setattr(campaign, "wait_workers", lambda *args: True)
    monkeypatch.setattr(campaign.stop, "wait", lambda seconds: False)
    launches = []

    def failed_child(argv, **kwargs):
        launches.append(argv)
        return SimpleNamespace(pid=444, poll=lambda: 1, returncode=1)

    monkeypatch.setattr(m.subprocess, "Popen", failed_child)
    assert campaign.attempt_limit("generate/mem0/full") == 3
    assert campaign.attempt_limit("score/all/full") == 3
    assert campaign.attempt_limit("generate/simplemem/10") == 5
    assert campaign.generate_system("mem0") is False
    attempts = campaign.stage("generate/mem0/100")["attempts"]
    assert [a["number"] for a in attempts] == [1, 2, 3, 4, 5]
    assert attempts[:3] == original["stages"]["generate/mem0/100"]["attempts"]
    assert len(launches) == 2
    # Repeating preparation and restarting never replenishes the spent grant.
    assert m.prepare_recovery(tmp_path, "Network service recovered", [evidence])["status"] == (
        "recovery_already_prepared"
    )
    resumed = m.Campaign(tmp_path, poll_seconds=0)
    resumed.initialize()
    resumed.inventory = FakeInventory()
    monkeypatch.setattr(resumed, "wait_workers", lambda *args: True)
    assert resumed.generate_system("mem0") is False
    assert len(launches) == 2
    assert resumed.stage("generate/mem0/100")["attempts"] == attempts
    assert m.MAX_ATTEMPTS == 3


@pytest.mark.parametrize("bad", [-1, 3, True, 1.5, float("inf"), float("nan"), "2"])
def test_recovery_rejects_resealed_invalid_attempt_limits(tmp_path, monkeypatch, bad):
    directory, _, evidence = recovery_parent(tmp_path, monkeypatch)
    m.prepare_recovery(tmp_path, "Recovered", [evidence])
    path = directory / "recovery/allowance.json"
    grant = m.read_sealed(path)
    grant["extra_attempts"]["generate/mem0/100"] = bad
    path.write_text(json.dumps({**grant, "record_sha256": m.digest(grant)}))
    with pytest.raises(m.CampaignError, match="schema or limits"):
        m.Campaign(tmp_path).initialize()


def test_recovery_cannot_grant_other_stages_or_reset_prior_attempts(tmp_path, monkeypatch):
    directory, _, evidence = recovery_parent(tmp_path, monkeypatch)
    m.prepare_recovery(tmp_path, "Recovered", [evidence])
    path = directory / "recovery/allowance.json"
    grant = m.read_sealed(path)
    modified = deepcopy(grant)
    modified["extra_attempts"]["generate/mem0/full"] = 2
    m.write_sealed(path, modified)
    with pytest.raises(m.CampaignError, match="schema or limits"):
        m.Campaign(tmp_path).initialize()
    m.write_sealed(path, grant)
    state = m.read_sealed(directory / "state.json")
    state["stages"]["generate/mem0/100"]["attempts"].pop(0)
    m.write_sealed(directory / "state.json", state)
    with pytest.raises(m.CampaignError, match="attempts were changed or removed"):
        m.Campaign(tmp_path).initialize()


@pytest.mark.parametrize("changed", ["prior_state.json", "prior_plan.json", "prior_events.jsonl",
                                      "evidence", "protocol", "events"])
def test_recovery_evidence_and_protocol_are_revalidated(tmp_path, monkeypatch, changed):
    directory, _, evidence = recovery_parent(tmp_path, monkeypatch)
    m.prepare_recovery(tmp_path, "Recovered", [evidence])
    target = {
        "evidence": evidence, "protocol": tmp_path / "protocol.json",
        "events": directory / "events.jsonl",
    }.get(changed, directory / "recovery" / changed)
    if changed == "protocol":
        m.write_sealed(target, {"case_manifest": [], "changed": True})
    else:
        target.write_text("changed original evidence\n")
    with pytest.raises(m.CampaignError):
        m.Campaign(tmp_path).initialize()


def test_recovery_requires_idle_campaign_and_exhausted_stages(tmp_path, monkeypatch):
    directory, state, evidence = recovery_parent(tmp_path, monkeypatch)
    with m.locked(directory / ".campaign.lock"):
        with pytest.raises(m.CampaignAlreadyRunning):
            m.prepare_recovery(tmp_path, "Recovered", [evidence])
    state["stages"]["generate/simplemem/10"]["attempts"].pop()
    m.write_sealed(directory / "state.json", state)
    with pytest.raises(m.CampaignError, match="exhausted original"):
        m.prepare_recovery(tmp_path, "Recovered", [evidence])
    assert not (directory / "recovery/allowance.json").exists()


def test_recovery_does_not_migrate_changed_execution_settings(tmp_path, monkeypatch):
    directory, _, evidence = recovery_parent(tmp_path, monkeypatch)
    with pytest.raises(m.CampaignError, match="only the supervisor source"):
        m.prepare_recovery(tmp_path, "Recovered", [evidence], http_timeout_seconds=45)
    assert not (directory / "recovery/allowance.json").exists()


def test_interrupted_recovery_migration_resumes_without_losing_history(tmp_path, monkeypatch):
    directory, original, evidence = recovery_parent(tmp_path, monkeypatch)
    write = m.write_sealed

    def fail_state_publish(path, value):
        if Path(path) == directory / "state.json":
            raise OSError("simulated interruption before migrated state publication")
        return write(path, value)

    monkeypatch.setattr(m, "write_sealed", fail_state_publish)
    with pytest.raises(OSError):
        m.prepare_recovery(tmp_path, "Recovered", [evidence])
    assert m.read_sealed(directory / "state.json") == original
    monkeypatch.setattr(m, "write_sealed", write)
    m.prepare_recovery(tmp_path, "Recovered", [evidence])
    campaign = m.Campaign(tmp_path)
    campaign.initialize()
    assert campaign.state["stages"] == original["stages"]
    assert campaign.attempt_limit("generate/mem0/100") == 5
