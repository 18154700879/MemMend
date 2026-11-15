"""Offline checks of the exact-response Gemini technical recovery."""

import fcntl
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def recovery():
    script = Path(__file__).resolve().parents[1] / "scripts/resume_propmem_gemini_json_failure.py"
    spec = importlib.util.spec_from_file_location("gemini_json_recovery_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def campaign(recovery, tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "core.py").write_text("frozen source")
    output = tmp_path / "run"
    archive = output / "runtime_code"
    archive.mkdir(parents=True)
    (archive / "core.py").write_text("frozen source")
    identity = {"code_sha256": {"core.py": recovery.file_hash(source / "core.py")}}
    identity_sha = recovery.content_hash(identity)
    monkeypatch.setattr(recovery, "ROOT", source)
    monkeypatch.setattr(recovery, "IDENTITY_SHA", identity_sha)
    (output / "manifest.json").write_text(json.dumps({
        "identity": identity, "identity_sha256": identity_sha,
    }))
    (output / "progress.json").write_text(json.dumps({
        "status": "interrupted", "n_expected": 1986, "n_complete_all_arms": 1985,
        "errors": {recovery.QUESTION_ID: {"type": "RuntimeError"}},
    }))
    (output / ".run.lock").write_text("original lock, must not be truncated")
    request = {"model": "gemini-3.8-flash", "messages": [{"role": "user", "content": "frozen"}]}
    response = {
        "model": "google/gemini-3.8-flash",
        "choices": [{"finish_reason": "stop", "message": {
            "content": '{"answer":""Veterans and their families"", "decision":"keep"}',
        }}],
    }
    metadata = {"question_id": recovery.QUESTION_ID, "stage": "LR", "sample_id": "conv-41"}
    request_sha = recovery.content_hash([identity_sha, recovery.MODEL_CONTRACT, request])
    cache_key = recovery.content_hash([request_sha, metadata])
    response_sha = recovery.content_hash(response)
    trace = {
        "schema_version": 1, "status": "complete", "metadata": metadata,
        "identity_sha256": identity_sha, "cache_key_sha256": cache_key,
        "model_contract": recovery.MODEL_CONTRACT,
        "model_contract_sha256": recovery.content_hash(recovery.MODEL_CONTRACT),
        "requested_model": "gemini-3.8-flash", "returned_model": "google/gemini-3.8-flash",
        "request_sha256": request_sha, "request": request,
        "response_sha256": response_sha, "response": response,
    }
    original = gzip.compress(json.dumps(trace).encode(), mtime=0)
    for name, value in {
        "CACHE_KEY": cache_key, "REQUEST_SHA": request_sha, "RESPONSE_SHA": response_sha,
        "TRACE_SHA": hashlib.sha256(original).hexdigest(),
    }.items():
        monkeypatch.setattr(recovery, name, value)
    traces = output / "reader_traces"
    traces.mkdir()
    target = traces / f"{cache_key}.json.gz"
    target.write_bytes(original)
    (traces / "other-success.json.gz").write_bytes(b"unrelated original response")
    stem = hashlib.sha256(recovery.QUESTION_ID.encode()).hexdigest()
    checkpoint = output / "stage_checkpoints" / "RSR" / f"{stem}.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("unchanged RSR checkpoint")
    return SimpleNamespace(
        output=output, source=source, identity=identity, target=target, original=original,
        recovery=output / "technical_recovery/lr_malformed_json", stem=stem,
    )


def test_quarantine_preserves_original_bytes_and_every_other_artifact(recovery, campaign):
    before = {p.relative_to(campaign.output): p.read_bytes()
              for p in campaign.output.rglob("*") if p.is_file()}
    identity = recovery.validated_identity(campaign.output)
    audit = recovery.quarantine_invalid_lr(campaign.output, campaign.recovery, identity)
    assert not campaign.target.exists()
    assert Path(audit["quarantined_trace_path"]).read_bytes() == campaign.original
    for relative, original in before.items():
        if relative != campaign.target.relative_to(campaign.output):
            assert (campaign.output / relative).read_bytes() == original
    assert audit["original_question_attempts_exhausted"] == 3
    assert audit["original_lr_physical_http_requests"] == 1
    assert "additional technical retry" in audit["protocol_deviation"]
    assert not audit["answer_hand_edited"]


@pytest.mark.parametrize(
    "corruption", ["trace_hash", "checkpoint", "source", "archive", "contract"]
)
def test_changed_or_already_accepted_input_refuses_without_quarantine(
    recovery, campaign, monkeypatch, corruption
):
    if corruption == "trace_hash":
        campaign.target.write_bytes(campaign.original + b"changed")
    elif corruption == "checkpoint":
        checkpoint = campaign.output / "stage_checkpoints/LR" / f"{campaign.stem}.json"
        checkpoint.parent.mkdir()
        checkpoint.write_text("already accepted LR")
    elif corruption == "contract":
        trace = json.loads(gzip.decompress(campaign.original))
        trace["model_contract_sha256"] = "changed"
        raw = gzip.compress(json.dumps(trace).encode(), mtime=0)
        campaign.target.write_bytes(raw)
        monkeypatch.setattr(recovery, "TRACE_SHA", hashlib.sha256(raw).hexdigest())
    else:
        base = campaign.source if corruption == "source" else campaign.output / "runtime_code"
        (base / "core.py").write_text("changed source")
    original = campaign.target.read_bytes()
    with pytest.raises(ValueError):
        identity = recovery.validated_identity(campaign.output)
        recovery.quarantine_invalid_lr(campaign.output, campaign.recovery, identity)
    assert campaign.target.read_bytes() == original
    assert not campaign.recovery.exists()


def test_waits_for_lock_launches_once_and_completed_run_is_read_only(
    recovery, campaign, monkeypatch
):
    calls = []
    lock_path = campaign.output / ".run.lock"
    with lock_path.open("r+") as original_lock:
        fcntl.flock(original_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        waited = []

        def release(delay):
            waited.append(delay)
            assert campaign.target.read_bytes() == campaign.original
            assert not (campaign.recovery / "resume_once.json").exists()
            fcntl.flock(original_lock, fcntl.LOCK_UN)

        monkeypatch.setattr(recovery.time, "sleep", release)

        def fake_resume(command, **kwargs):
            calls.append((command, kwargs))
            assert (campaign.recovery / "resume_once.json").exists()
            assert not campaign.target.exists()
            with lock_path.open("r+") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return SimpleNamespace(returncode=1)

        monkeypatch.setattr(recovery.subprocess, "run", fake_resume)
        args = ["--output-dir", str(campaign.output)]
        assert recovery.main(args) == 1
    assert waited == [5]
    assert len(calls) == 1
    assert calls[0][0][1] == str(campaign.source / "scripts/run_propmem_gemini.py")
    assert calls[0][0][-2:] == ["--resume", "--analyze"]
    assert recovery.main(args) == 1
    assert len(calls) == 1
    assert lock_path.read_text() == "original lock, must not be truncated"

    (campaign.output / "analysis").mkdir()
    (campaign.output / "progress.json").write_text(json.dumps({
        "status": "complete", "n_expected": 1986, "n_complete_all_arms": 1986,
        "errors": {}, "analysis_completed_at": "2026-09-17T12:00:00Z",
    }))
    before = {p.relative_to(campaign.output): p.read_bytes()
              for p in campaign.output.rglob("*") if p.is_file()}
    assert recovery.main(args) == 0
    assert len(calls) == 1
    assert before == {p.relative_to(campaign.output): p.read_bytes()
                      for p in campaign.output.rglob("*") if p.is_file()}
