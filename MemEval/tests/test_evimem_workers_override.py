from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "workers_override", ROOT / "scripts/set_evimem_workers.py"
)
workers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workers)
GATEWAY_SPEC = importlib.util.spec_from_file_location(
    "workers_gateway", ROOT / "scripts/evimem_gateway_runtime.py"
)
gateway = importlib.util.module_from_spec(GATEWAY_SPEC)
GATEWAY_SPEC.loader.exec_module(gateway)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def fixture(tmp_path):
    campaign, data = tmp_path / "campaign", tmp_path / "data"
    output, runtime = campaign / "evaluation", campaign / "runtime"
    output.mkdir(parents=True)
    runtime.mkdir()
    data.mkdir()
    (campaign / ".supervisor.lock").touch()
    (output / ".run.lock").touch()
    (data / "inputs.jsonl").write_text('{"case_id":"offline"}\n')
    (data / "targets.jsonl").write_text('{"reference":"never used for eligibility"}\n')
    input_sha = workers.file_sha(data / "inputs.jsonl")
    write_json(data / "manifest.json", {"inputs_sha256": input_sha})
    write_json(campaign / "study_provenance.json", {"study": "source_edit_factorial_v1"})
    design_sha = workers.file_sha(campaign / "study_provenance.json")
    protocol = {
        "study": "source_edit_factorial_v1",
        "source_edit_factorial": {"design_record_sha256": design_sha},
    }
    write_json(runtime / "protocol.json", protocol)
    (runtime / "frozen.py").write_text("# frozen source\n")
    write_json(
        runtime / "source_hashes.json", {"frozen.py": workers.file_sha(runtime / "frozen.py")}
    )
    identity = {"protocol": protocol, "inputs_sha256": input_sha}
    write_json(
        output / "manifest.json",
        {"identity": identity, "identity_sha256": workers.digest(identity)},
    )
    write_json(
        campaign / "campaign.json",
        {
            "study": "source_edit_factorial_v1",
            "runtime": str(runtime),
            "protocol_sha256": workers.file_sha(runtime / "protocol.json"),
            "provenance_path": str(campaign / "study_provenance.json"),
            "selection_sha256": design_sha,
            "source_hashes": {
                str(data / name): workers.file_sha(data / name)
                for name in ("manifest.json", "inputs.jsonl", "targets.jsonl")
            },
            "jobs": [
                {
                    "name": "evaluation",
                    "output": str(output),
                    "data": str(data),
                    "workers": 4,
                    "rpm": 100.0,
                    "budgets": [3],
                }
            ],
            "max_attempts": 3,
            "bootstrap_draws": 50000,
        },
    )
    return campaign


def snapshot(directory):
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_inspect_has_no_mutation_or_reference_parse(tmp_path, monkeypatch):
    campaign = fixture(tmp_path)
    before = snapshot(tmp_path)
    original = workers.read

    def no_reference_parse(path):
        assert Path(path).name != "targets.jsonl"
        return original(path)

    monkeypatch.setattr(workers, "read", no_reference_parse)
    result = workers.inspect(campaign, snapshot_factory=lambda: [])
    assert result["workers"] == 4 and result["rpm"] == 100
    assert not result["active_processes"] and not result["prepared"]
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("lock_name", ["supervisor", "run"])
def test_both_locks_refuse_before_process_check_or_mutation(tmp_path, lock_name):
    campaign = fixture(tmp_path)
    lock_path = campaign / (
        ".supervisor.lock" if lock_name == "supervisor" else "evaluation/.run.lock"
    )
    before = snapshot(tmp_path)
    with lock_path.open("r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(workers.OverrideError, match="campaign_is_active"):
            workers.apply(
                campaign, snapshot_factory=lambda: pytest.fail("Inspected after held lock")
            )
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("script", ["run_evimem_validation.py", "evimem_selected_campaign.py"])
def test_orphan_or_starting_process_refused_without_signals(tmp_path, monkeypatch, script):
    campaign = fixture(tmp_path)
    before = snapshot(tmp_path)
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("No signals permitted"))
    rows = [{"pid": 999, "ppid": 1, "command": f"python {campaign}/runtime/scripts/{script} run"}]
    with pytest.raises(workers.OverrideError, match="active_supervisor_or_child"):
        workers.apply(campaign, snapshot_factory=lambda: rows)
    assert snapshot(tmp_path) == before


def test_apply_exact_bytes_frozen_identity_and_idempotence(tmp_path):
    campaign = fixture(tmp_path)
    before = snapshot(tmp_path)
    config_before = (campaign / "campaign.json").read_bytes()
    stat_before = workers.file_stat(campaign / "campaign.json")
    result = workers.apply(campaign, snapshot_factory=lambda: [])
    root = campaign / workers.SIDECAR
    assert result["status"] == "applied"
    assert (root / "campaign.before.json").read_bytes() == config_before
    config_after = config_before.replace(b'"workers": 4', b'"workers": 12')
    assert (root / "campaign.after.json").read_bytes() == config_after
    assert (campaign / "campaign.json").read_bytes() == config_after
    prepared = workers.checked_record(root / "prepared.json")
    assert prepared["before_file_stat"] == stat_before
    assert result["campaign_before_sha256"] == workers.bytes_sha(config_before)
    assert result["campaign_after_sha256"] == workers.bytes_sha(config_after)
    assert result["rpm_before"] == result["rpm_after"] == 100
    for name, value in before.items():
        if name != "campaign/campaign.json":
            assert (tmp_path / name).read_bytes() == value
    after = snapshot(tmp_path)
    replay = workers.apply(campaign, snapshot_factory=lambda: [])
    assert replay["status"] == "already_applied"
    assert snapshot(tmp_path) == after


@pytest.mark.parametrize("target", ["runtime/frozen.py", "study_provenance.json"])
def test_changed_frozen_source_or_design_refused(tmp_path, target):
    campaign = fixture(tmp_path)
    (campaign / target).write_text("changed\n")
    before = snapshot(tmp_path)
    with pytest.raises(workers.OverrideError, match="frozen_file_changed"):
        workers.apply(campaign, snapshot_factory=lambda: [])
    assert snapshot(tmp_path) == before


def test_no_implicit_permission_for_workers_twelve(tmp_path):
    campaign = fixture(tmp_path)
    path = campaign / "campaign.json"
    path.write_bytes(path.read_bytes().replace(b'"workers": 4', b'"workers": 12'))
    before = snapshot(tmp_path)
    with pytest.raises(workers.OverrideError, match="twelve_workers_without_override"):
        workers.inspect(campaign, snapshot_factory=lambda: [])
    with pytest.raises(workers.OverrideError, match="workers_before_not_four"):
        workers.apply(campaign, snapshot_factory=lambda: [])
    assert snapshot(tmp_path) == before


def test_crash_after_replacement_finishes_existing_prepared_chain(tmp_path, monkeypatch):
    campaign = fixture(tmp_path)
    original = workers.write_once

    def interrupt_manifest(path, value):
        if path.name == "manifest.json":
            raise OSError("offline interruption")
        return original(path, value)

    monkeypatch.setattr(workers, "write_once", interrupt_manifest)
    with pytest.raises(OSError):
        workers.apply(campaign, snapshot_factory=lambda: [])
    root = campaign / workers.SIDECAR
    prepared_bytes = (root / "prepared.json").read_bytes()
    assert workers.read(campaign / "campaign.json")["jobs"][0]["workers"] == 12
    assert not (root / "manifest.json").exists()
    after_stat = workers.file_stat(campaign / "campaign.json")
    monkeypatch.setattr(workers, "write_once", original)
    result = workers.apply(campaign, snapshot_factory=lambda: [])
    assert result["status"] == "applied"
    assert (root / "prepared.json").read_bytes() == prepared_bytes
    assert workers.file_stat(campaign / "campaign.json") == after_stat


@pytest.mark.parametrize("change", ["snapshot", "config", "prepared"])
def test_tampered_chain_blocks_replay(tmp_path, change):
    campaign = fixture(tmp_path)
    workers.apply(campaign, snapshot_factory=lambda: [])
    root = campaign / workers.SIDECAR
    path = {
        "snapshot": root / "campaign.before.json",
        "config": campaign / "campaign.json",
        "prepared": root / "prepared.json",
    }[change]
    value = workers.read(path)
    if change == "prepared":
        value["rpm_after"] = 101
    else:
        value["max_attempts"] = 4
    write_json(path, value)
    before = snapshot(tmp_path)
    with pytest.raises(workers.OverrideError):
        workers.apply(campaign, snapshot_factory=lambda: [])
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "route, command, module_name",
    [
        ("schema-recover", "inspect", "recover_evimem_reader_schema"),
        ("schema-recover", "recover", "recover_evimem_reader_schema"),
        ("set-workers", "inspect", "set_evimem_workers"),
        ("set-workers", "apply", "set_evimem_workers"),
    ],
)
def test_gateway_operational_dispatch_never_bootstraps_early(
    monkeypatch, route, command, module_name
):
    calls = []
    monkeypatch.setattr(gateway, "bootstrap", lambda: pytest.fail("Premature credentials"))
    monkeypatch.setitem(
        sys.modules, module_name, SimpleNamespace(main=lambda args: calls.append(args) or 0)
    )
    assert gateway.main([route, "--", command, "--campaign", "offline"]) == 0
    assert calls == [[command, "--campaign", "offline"]]


@pytest.mark.parametrize(
    "route, command",
    [
        ("schema-recover", "exec"),
        ("schema-recover", "apply"),
        ("set-workers", "recover"),
        ("set-workers", "launch"),
    ],
)
def test_gateway_rejects_commands_outside_narrow_allowlist(monkeypatch, capsys, route, command):
    monkeypatch.setattr(gateway, "bootstrap", lambda: pytest.fail("Premature credentials"))
    assert gateway.main([route, command]) == 2
    assert json.loads(capsys.readouterr().err)["error_type"] == "InvalidOperationalCommand"


def test_gateway_redacts_operational_exceptions(monkeypatch, capsys):
    def fail(_args):
        raise RuntimeError("secret header must not print")

    monkeypatch.setattr(gateway, "bootstrap", lambda: pytest.fail("Premature credentials"))
    monkeypatch.setitem(sys.modules, "recover_evimem_reader_schema", SimpleNamespace(main=fail))
    assert gateway.main(["schema-recover", "recover"]) == 1
    output = capsys.readouterr()
    assert "secret" not in output.err + output.out
    assert json.loads(output.err) == {"status": "error", "error_type": "RuntimeError"}
