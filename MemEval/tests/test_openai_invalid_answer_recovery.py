"""Offline preservation and retry-budget checks for audited OpenAI recovery."""

import fcntl
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def content_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def file_snapshot(directory):
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def recovery(monkeypatch):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/recover_propmem_openai_invalid_answer.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("openai_invalid_answer_recovery_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def no_real_subprocess(*args, **kwargs):
        pytest.fail("Recovery tests must never launch a real experiment")

    monkeypatch.setattr(module.subprocess, "run", no_real_subprocess)
    return module


@pytest.fixture(params=["gpt4o", "gpt51"])
def campaign(request, tmp_path):
    name = request.param
    model = "gpt-4o-2024-11-20" if name == "gpt4o" else "gpt-5.1"
    response_model = model if name == "gpt4o" else "gpt-5.1-2025-11-13"
    output = tmp_path / "run"
    traces = output / "reader_traces"
    traces.mkdir(parents=True)
    source = tmp_path / "source"
    source.mkdir()
    (source / "core.py").write_text("frozen source")
    archive = output / "runtime_code"
    archive.mkdir()
    (archive / "core.py").write_text("frozen source")
    identity = {
        "model": model,
        "observed_response_model": response_model,
        "arms": ["RSR", "LR", "Full_VAR"],
        "run_id": (
            "gpt4o_2024_11_20_r1_20260918" if name == "gpt4o"
            else "gpt51_none_r1_20260918"
        ),
        "code_sha256": {"core.py": hashlib.sha256(b"frozen source").hexdigest()},
    }
    identity_sha = content_hash(identity)
    qid = "conv-48:187:audited-failure"
    stem = hashlib.sha256(qid.encode()).hexdigest()
    request_body = {
        "model": model,
        "messages": [{"role": "user", "content": "frozen question"}],
        "response_format": {"type": "json_object"},
    }
    if name == "gpt51":
        request_body["reasoning_effort"] = "none"
    metadata = {"question_id": qid, "stage": "RSR", "sample_id": "conv-48"}
    request_sha = content_hash([identity_sha, request_body])
    cache_key = content_hash([request_sha, metadata])
    trace = {
        "schema_version": 1,
        "status": "complete",
        "metadata": metadata,
        "identity_sha256": identity_sha,
        "cache_key_sha256": cache_key,
        "request_sha256": request_sha,
        "request": request_body,
        "response": {
            "model": response_model,
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": json.dumps({"answer": ["first", "second"]})},
            }],
        },
    }
    entry = {
        "question_id": qid,
        "stage": "RSR",
        "cache_key_sha256": cache_key,
        "request_sha256": request_sha,
    }
    target = traces / f"{cache_key}.json.gz"

    def save_trace():
        trace["response_sha256"] = content_hash(trace["response"])
        raw = gzip.compress(json.dumps(trace).encode(), mtime=0)
        target.write_bytes(raw)
        entry["response_sha256"] = trace["response_sha256"]
        entry["trace_sha256"] = hashlib.sha256(raw).hexdigest()
        return raw

    original = save_trace()
    (output / "manifest.json").write_text(json.dumps({
        "identity": identity, "identity_sha256": identity_sha,
    }))
    (output / "progress.json").write_text(json.dumps({
        "status": "interrupted", "n_expected": 1986, "n_complete_all_arms": 1985,
        "errors": {qid: {"type": "RuntimeError"}},
    }))
    (output / ".run.lock").write_text("original run lock; preserve its contents")
    overrides = output / "execution_overrides"
    overrides.mkdir()
    (overrides / ".resume100.launcher.lock").write_text("original 100 RPM wrapper lock")
    (traces / "unrelated-success.json.gz").write_bytes(b"successful response, unchanged")
    for relative in (
        "stage_checkpoints/RSR/unrelated-success.json",
        "stage_checkpoints/LR/unrelated-success.json",
        "Full_VAR/result_checkpoints/unrelated-success.json",
        "Full_VAR/Full_VAR_results.json",
    ):
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("successful checkpoint or answer, unchanged")
    return SimpleNamespace(
        name=name, output=output, source=source, identity=identity,
        identity_sha=identity_sha, target=target, trace=trace, entry=entry,
        original=original, stem=stem, qid=qid, save_trace=save_trace,
        recovery=output / "technical_recovery/rsr_array_answer_once",
    )


@pytest.mark.parametrize("answer", [[], ["first", "second"]])
def test_only_audited_invalid_cache_is_quarantined_byte_for_byte(recovery, campaign, answer):
    campaign.trace["response"]["choices"][0]["message"]["content"] = json.dumps({
        "answer": answer,
    })
    original = campaign.save_trace()
    before = file_snapshot(campaign.output)
    audit = recovery.quarantine_invalid_rsr(
        campaign.output, campaign.recovery, campaign.identity, campaign.entry,
    )
    assert not campaign.target.exists()
    assert Path(audit["archived_trace_path"]).read_bytes() == original
    for relative, raw in before.items():
        if relative != campaign.target.relative_to(campaign.output):
            assert (campaign.output / relative).read_bytes() == raw
    assert not audit["answer_hand_edited"]
    assert audit["successful_checkpoints_preserved"]


@pytest.mark.parametrize("answer", ["None", "a fact", "  None  ", None, 7, "", " \n "])
def test_valid_answers_and_unaudited_failure_types_are_never_quarantined(
    recovery, campaign, answer,
):
    campaign.trace["response"]["choices"][0]["message"]["content"] = json.dumps({
        "answer": answer,
    })
    campaign.save_trace()
    before = file_snapshot(campaign.output)
    with pytest.raises(ValueError):
        recovery.quarantine_invalid_rsr(
            campaign.output, campaign.recovery, campaign.identity, campaign.entry,
        )
    assert file_snapshot(campaign.output) == before
    assert not campaign.recovery.exists()


@pytest.mark.parametrize(
    "corruption", [
        "trace_hash", "request_hash", "metadata", "model", "finish",
        "checkpoint", "result_checkpoint",
    ],
)
def test_changed_or_accepted_cache_is_refused_without_writes(recovery, campaign, corruption):
    if corruption == "trace_hash":
        campaign.target.write_bytes(campaign.original + b"changed")
    elif corruption == "request_hash":
        campaign.entry["request_sha256"] = "0" * 64
    elif corruption == "metadata":
        campaign.trace["metadata"]["question_id"] = "a-different-question"
        campaign.save_trace()
    elif corruption == "model":
        campaign.trace["response"]["model"] = "a-different-model"
        campaign.save_trace()
    elif corruption == "finish":
        campaign.trace["response"]["choices"][0]["finish_reason"] = "length"
        campaign.save_trace()
    elif corruption == "checkpoint":
        checkpoint = campaign.output / "stage_checkpoints/RSR" / f"{campaign.stem}.json"
        checkpoint.write_text("already accepted RSR answer; never invalidate")
    else:
        checkpoint = (
            campaign.output / "Full_VAR/result_checkpoints" / f"{campaign.stem}.json"
        )
        checkpoint.write_text("already accepted result; never invalidate")
    before = file_snapshot(campaign.output)
    with pytest.raises(ValueError):
        recovery.quarantine_invalid_rsr(
            campaign.output, campaign.recovery, campaign.identity, campaign.entry,
        )
    assert file_snapshot(campaign.output) == before
    assert not campaign.recovery.exists()


def test_waits_for_both_locks_and_commits_only_one_100rpm_resume(
    recovery, campaign, monkeypatch,
):
    plan = {
        "schema_version": 1,
        "campaign": campaign.name,
        "identity_sha256": campaign.identity_sha,
        "failures": [campaign.entry],
    }
    plan_path = campaign.output.parent / "recovery_plan.json"
    plan_path.write_text(json.dumps(plan))

    def identity_for_fixture(output, supplied_plan):
        assert output == campaign.output
        assert supplied_plan == plan
        return campaign.identity

    monkeypatch.setattr(recovery, "validated_identity", identity_for_fixture)
    marker = campaign.recovery / "resume_once.json"
    outer_path = campaign.output / "execution_overrides/.resume100.launcher.lock"
    inner_path = campaign.output / ".run.lock"
    original_flock = fcntl.flock
    events, calls = [], []
    before = file_snapshot(campaign.output)

    with outer_path.open("r+") as held_outer, inner_path.open("r+") as held_inner:
        original_flock(held_outer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original_flock(held_inner, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def release_outer_when_waited_on(handle, operation):
            if operation == fcntl.LOCK_EX and Path(handle.name) == outer_path:
                assert campaign.target.read_bytes() == campaign.original
                assert not marker.exists()
                events.append("outer_wait")
                original_flock(held_outer, fcntl.LOCK_UN)
            return original_flock(handle, operation)

        def release_inner_when_waited_on(delay):
            assert events == ["outer_wait"]
            assert campaign.target.read_bytes() == campaign.original
            assert not marker.exists()
            assert 0 < delay <= 60
            events.append("inner_wait")
            original_flock(held_inner, fcntl.LOCK_UN)

        monkeypatch.setattr(recovery.support.fcntl, "flock", release_outer_when_waited_on)
        monkeypatch.setattr(recovery.support.time, "sleep", release_inner_when_waited_on)

        def fake_resume(command, **kwargs):
            calls.append((command, kwargs))
            assert events == ["outer_wait", "inner_wait"]
            assert marker.exists()
            assert not campaign.target.exists()
            for path in (outer_path, inner_path):
                with path.open("r+") as handle:
                    original_flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return SimpleNamespace(returncode=1)

        monkeypatch.setattr(recovery.subprocess, "run", fake_resume)
        args = ["--output-dir", str(campaign.output), "--plan", str(plan_path)]
        assert recovery.main(args) == 1

    assert len(calls) == 1
    command = calls[0][0]
    assert Path(command[1]).name == "resume_propmem_openai_100rpm.py"
    assert command[2:] == ["--campaign", campaign.name, "--output-dir", str(campaign.output)]
    committed = json.loads(marker.read_text())
    assert committed["command"] == command
    assert committed["maximum_recovery_runner_invocations"] == 1
    assert "one invocation only" in committed["extra_retry_policy"]
    prepared = json.loads((campaign.recovery / "prepared.json").read_text())
    assert prepared["source_sha256"][str(plan_path)] == hashlib.sha256(
        plan_path.read_bytes()
    ).hexdigest()
    assert recovery.main(args) == 1
    assert len(calls) == 1
    for relative, raw in before.items():
        if relative != campaign.target.relative_to(campaign.output):
            assert (campaign.output / relative).read_bytes() == raw

    (campaign.output / "analysis").mkdir()
    (campaign.output / "progress.json").write_text(json.dumps({
        "status": "complete", "n_expected": 1986, "n_complete_all_arms": 1986,
        "errors": {}, "analysis_completed_at": "2026-09-18T00:00:00Z",
    }))
    completed = file_snapshot(campaign.output)
    assert recovery.main(args) == 0
    assert len(calls) == 1
    assert file_snapshot(campaign.output) == completed
