"""Offline checks for the final, bounded OpenAI schema-recovery pass."""

import fcntl
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_fixture_path = Path(__file__).with_name("test_openai_invalid_answer_recovery.py")
_fixture_spec = importlib.util.spec_from_file_location("openai_recovery_fixtures", _fixture_path)
_fixtures = importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(_fixtures)
campaign = _fixtures.campaign
file_snapshot = _fixtures.file_snapshot


def terminal_progress(campaign, message="Reader JSON response has no nonempty answer"):
    progress = {
        "status": "interrupted", "n_expected": 1986, "n_complete_all_arms": 1985,
        "errors": {campaign.qid: {"type": "RuntimeError", "message": message}},
    }
    (campaign.output / "progress.json").write_text(json.dumps(progress))
    return progress


def mark_complete(campaign):
    (campaign.output / "analysis").mkdir(exist_ok=True)
    (campaign.output / "progress.json").write_text(json.dumps({
        "status": "complete", "n_expected": 1986, "n_complete_all_arms": 1986,
        "errors": {}, "analysis_completed_at": "2026-09-18T00:00:00Z",
    }))


def tail_directory(campaign):
    return campaign.output / "technical_recovery/rsr_array_answer_tail_once"


def cli_args(campaign):
    return ["--output-dir", str(campaign.output), "--campaign", campaign.name]


@pytest.fixture
def recovery(monkeypatch, campaign):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/recover_propmem_openai_tail_once.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("openai_tail_recovery_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def no_real_subprocess(*args, **kwargs):
        pytest.fail("Tail recovery tests must never launch a real experiment")

    def fixture_identity(output, supplied_campaign):
        assert output == campaign.output
        assert supplied_campaign == campaign.name
        return campaign.identity

    monkeypatch.setattr(module.subprocess, "run", no_real_subprocess)
    monkeypatch.setattr(module, "validated_identity", fixture_identity)
    campaign.recovery.mkdir(parents=True)
    (campaign.recovery / ".recovery.lock").write_text("previous technical recovery lock")
    return module


@pytest.mark.parametrize("failure_kind,payload", [
    ("answer_array", {"answer": ["first", "second"]}),
    ("plural_answers_string", {"answers": "a fact"}),
])
def test_late_schema_failure_is_discovered_after_previous_recovery_and_archived(
    recovery, campaign, monkeypatch, failure_kind, payload,
):
    campaign.trace["response"]["choices"][0]["message"]["content"] = json.dumps(payload)
    original = campaign.save_trace()
    campaign.target.unlink()
    (campaign.output / "progress.json").write_text(json.dumps({
        "status": "running", "n_expected": 1986, "n_complete_all_arms": 1985,
        "errors": {},
    }))
    previous_lock = campaign.recovery / ".recovery.lock"
    previous_lock.write_text("previous technical recovery is still running")
    marker = tail_directory(campaign) / "resume_once.json"
    original_flock = fcntl.flock
    real_discover = recovery.discover_invalid_rsr
    events, selected, calls = [], [], []

    with previous_lock.open("r+") as held_previous:
        original_flock(held_previous, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def finish_previous_recovery(delay):
            assert 0 < delay <= 60
            assert not campaign.target.exists()
            assert not marker.exists()
            events.append("previous_recovery_wait")
            campaign.target.write_bytes(original)
            terminal_progress(campaign)
            original_flock(held_previous, fcntl.LOCK_UN)

        def capture_discovery(output, identity, progress):
            assert events == ["previous_recovery_wait"]
            before = file_snapshot(campaign.output)
            entries = real_discover(output, identity, progress)
            assert file_snapshot(campaign.output) == before
            selected.extend(entries)
            return entries

        def fake_resume(command, **kwargs):
            calls.append(command)
            assert marker.exists()
            assert not campaign.target.exists()
            archived = tail_directory(campaign) / "quarantine" / campaign.target.name
            assert archived.read_bytes() == original
            for path in (
                campaign.output / "execution_overrides/.resume100.launcher.lock",
                campaign.output / ".run.lock",
            ):
                with path.open("r+") as handle:
                    original_flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            mark_complete(campaign)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(recovery.support.time, "sleep", finish_previous_recovery)
        monkeypatch.setattr(recovery, "discover_invalid_rsr", capture_discovery)
        monkeypatch.setattr(recovery.subprocess, "run", fake_resume)
        assert recovery.main(cli_args(campaign)) == 0

    assert len(selected) == len(calls) == 1
    assert selected[0] == {**campaign.entry, "failure_kind": failure_kind}
    assert Path(calls[0][1]).name == "resume_propmem_openai_100rpm.py"
    assert calls[0][2:] == ["--campaign", campaign.name, "--output-dir", str(campaign.output)]
    assert json.loads(marker.read_text())["maximum_recovery_runner_invocations"] == 1
    assert (tail_directory(campaign) / "outcome.json").is_file()


@pytest.mark.parametrize("case,payload", [
    ("valid_none", {"answer": "None"}),
    ("answer_present", {"answer": "a fact", "answers": "another fact"}),
    ("null_answer", {"answer": None, "answers": "a fact"}),
    ("empty_answer", {"answer": "", "answers": "a fact"}),
    ("empty_plural", {"answers": " \n "}),
    ("nonstring_plural", {"answers": ["a fact"]}),
    ("unaudited_error", {"answer": ["a fact"]}),
    ("stage_checkpoint", {"answer": ["a fact"]}),
    ("result_checkpoint", {"answer": ["a fact"]}),
    ("duplicate", {"answer": ["a fact"]}),
    ("nested_trace", {"answer": ["a fact"]}),
])
def test_valid_or_unaudited_cache_is_never_selected(recovery, campaign, case, payload):
    campaign.trace["response"]["choices"][0]["message"]["content"] = json.dumps(payload)
    campaign.save_trace()
    progress = terminal_progress(
        campaign,
        "unrelated transport error" if case == "unaudited_error"
        else "Reader JSON response has no nonempty answer",
    )
    if case == "stage_checkpoint":
        checkpoint = campaign.output / "stage_checkpoints/LR" / f"{campaign.stem}.json"
        checkpoint.write_text("an accepted answer must survive")
    elif case == "result_checkpoint":
        checkpoint = campaign.output / "Full_VAR/result_checkpoints" / f"{campaign.stem}.json"
        checkpoint.write_text("an accepted result must survive")
    elif case == "duplicate":
        campaign.target.with_name("duplicate.json.gz").write_bytes(campaign.target.read_bytes())
    elif case == "nested_trace":
        nested = campaign.target.parent / "old_snapshot" / campaign.target.name
        nested.parent.mkdir()
        campaign.target.rename(nested)

    before = file_snapshot(campaign.output)
    selected = recovery.discover_invalid_rsr(campaign.output, campaign.identity, progress)
    assert selected == []
    assert file_snapshot(campaign.output) == before


@pytest.mark.parametrize("completed", [True, False])
def test_complete_or_no_matching_failure_is_a_noop(recovery, campaign, completed):
    if completed:
        mark_complete(campaign)
    else:
        terminal_progress(campaign, "unrelated transport error")
    before = file_snapshot(campaign.output)
    result = recovery.main(cli_args(campaign))
    assert result == 0
    for relative, raw in before.items():
        assert (campaign.output / relative).read_bytes() == raw
    assert not (tail_directory(campaign) / "resume_once.json").exists()
    outcome = json.loads((tail_directory(campaign) / "outcome.json").read_text())
    assert outcome["status"] == "no_op"
    assert outcome["reason"] == (
        "already_complete" if completed else "no_matching_terminal_schema_failure"
    )
    assert outcome["additional_runner_invocations"] == 0


def test_marker_prevents_a_second_invocation_even_after_runner_failure(
    recovery, campaign, monkeypatch,
):
    terminal_progress(campaign)
    marker = tail_directory(campaign) / "resume_once.json"
    calls = []

    def failed_resume(command, **kwargs):
        assert marker.exists()
        assert not campaign.target.exists()
        calls.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(recovery.subprocess, "run", failed_resume)
    assert recovery.main(cli_args(campaign)) == 1
    marker_bytes = marker.read_bytes()
    campaign.save_trace()  # Another invalid response does not authorize another pass.
    after_first_invocation = file_snapshot(campaign.output)
    assert recovery.main(cli_args(campaign)) == 1
    assert len(calls) == 1
    assert marker.read_bytes() == marker_bytes
    assert file_snapshot(campaign.output) == after_first_invocation
