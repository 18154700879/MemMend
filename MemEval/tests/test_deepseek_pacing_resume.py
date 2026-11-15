"""Offline checks for audited operational-only resumption and preserved caches."""

import copy
import fcntl
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_propmem_cross_model as shared
import test_propmem_deepseek as deepseek

from agents_memory.checkpoint import content_hash


@pytest.fixture
def wrapper():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "deepseek_pacing_resume_test", scripts / "resume_propmem_deepseek_pacing.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def fake_clock(wrapper, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(wrapper.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(wrapper.time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay))
    return now


def test_effective_gate_is_28_while_original_competitor_is_running(wrapper, tmp_path, monkeypatch):
    now = fake_clock(wrapper, monkeypatch)
    historical = {"requests_per_minute": 28, "overlap_requests_per_minute": 1,
                  "competing_progress_path": str(tmp_path / "sol.json")}
    (tmp_path / "sol.json").write_text('{"status":"running"}')
    path = tmp_path / "dispatches.jsonl"
    pacer = wrapper.RuntimePacer(historical, path)
    for _ in range(3):
        pacer.wait()
    assert now[0] == pytest.approx(3 * 60 / 28)
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["monotonic_seconds"] for e in entries] == pytest.approx(
        [60 / 28, 120 / 28, 180 / 28]
    )
    assert pacer.public_dict() == historical
    pacer.public_dict()["requests_per_minute"] = 999
    assert pacer.public_dict() == historical


def test_waiter_cannot_continue_while_old_lock_is_held(wrapper, tmp_path, monkeypatch):
    path = tmp_path / ".run.lock"
    path.write_text("original lock content")
    with path.open("r+") as old:
        fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
        waited = []

        def sleep(delay):
            waited.append(delay)
            assert path.read_text() == "original lock content"
            fcntl.flock(old, fcntl.LOCK_UN)

        monkeypatch.setattr(wrapper.time, "sleep", sleep)
        wrapper.wait_for_original_lock(tmp_path)
        assert waited == [5]


def test_frozen_code_and_archived_code_must_both_match(wrapper, tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "core.py").write_text("frozen")
    archive = tmp_path / "runtime_code"
    archive.mkdir()
    (archive / "core.py").write_text("frozen")
    monkeypatch.setattr(wrapper.frozen, "ROOT", source)
    monkeypatch.setattr(wrapper.frozen, "DEPENDENCIES", ("core.py",))
    identity = {"run_id": "deepseek_nothinking_r1_20260917",
                "model": wrapper.frozen.REQUESTED_MODEL, "appid": wrapper.frozen.EXPECTED_APPID,
                "code_sha256": {"core.py": wrapper.frozen.sha(source / "core.py")}}
    manifest = {"identity": identity, "identity_sha256": content_hash(identity)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert wrapper.validated_identity(tmp_path) == identity
    (archive / "core.py").write_text("changed")
    with pytest.raises(ValueError, match="archived code changed"):
        wrapper.validated_identity(tmp_path)
    (archive / "core.py").write_text("frozen")
    (source / "core.py").write_text("changed")
    with pytest.raises(ValueError, match="archived code changed"):
        wrapper.validated_identity(tmp_path)
    (source / "core.py").write_text("frozen")
    manifest["identity_sha256"] = "foreign"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint identity"):
        wrapper.validated_identity(tmp_path)


def test_resume_preserves_generated_checkpoints_and_records_actual_policy(
    wrapper, tmp_path, monkeypatch
):
    runner = wrapper.frozen
    args, _, expected, systems, navigation, behavior, first = deepseek.context(runner, tmp_path)
    second = first + "_second"
    expected[second] = {**expected[first], "question_id": second}
    navigation["questions"][second] = copy.deepcopy(navigation["questions"][first])
    monkeypatch.setattr(runner, "prepare_sources", lambda *a: (
        [{"sample_id": "conversation", "qa": [expected[first]]}], navigation,
        expected, systems, behavior,
    ))
    monkeypatch.setattr(runner, "audit_historical_evidence", lambda *a: {"matched_questions": 2})
    monkeypatch.setattr(runner, "load_authorized_key", lambda *a: (
        "https://offline.example/v1", "test-fingerprint",
    ))
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    historical = {"requests_per_minute": 28, "overlap_requests_per_minute": 1}
    monkeypatch.setattr(runner, "make_pacer", lambda *a: SimpleNamespace(
        public_dict=lambda: historical, wait=lambda: None,
    ))
    clients = []

    def make_client(config):
        client, calls = shared.fake_client(shared.responses())
        client._client = SimpleNamespace(event_hooks={"request": []})
        client.close = lambda: None
        create = client.chat.completions.create

        def request(**kwargs):
            for hook in client._client.event_hooks["request"]:
                hook(object())
            response = create(**kwargs)
            if kwargs["model"] == runner.REQUESTED_MODEL:
                response.model = runner.OBSERVED_RESPONSE_MODEL
            return response

        client.chat.completions.create = request
        clients.append(calls)
        return client

    monkeypatch.setattr(runner, "create_openai_client", make_client)
    command = ["--output-dir", str(tmp_path)]
    runner.main([*command, "--max-new-questions", "1"])
    manifest_path = tmp_path / "manifest.json"
    original_identity = json.loads(manifest_path.read_text())["identity"]
    saved_checkpoints = {p: p.read_bytes() for p in tmp_path.rglob("*checkpoints/**/*.json")}
    assert saved_checkpoints
    fake_clock(wrapper, monkeypatch)
    wrapper.main([*command, "--request-rpm", "28"])
    assert list(map(len, clients)) == [8, 8]  # Exactly one new question after resumption.
    assert all(path.read_bytes() == value for path, value in saved_checkpoints.items())
    manifest = json.loads(manifest_path.read_text())
    assert manifest["identity"] == original_identity
    assert manifest["identity_sha256"] == content_hash(original_identity)
    metadata = manifest["execution_metadata"]
    assert metadata["effective_request_pacing"]["requests_per_minute"] == 28
    assert runner.sha(Path(metadata["authorization_path"])) == metadata["authorization_sha256"]
    for arm in runner.ARMS:
        payload = json.loads((tmp_path / arm / f"{arm}_results.json").read_text())
        assert payload["gateway_configuration"] == original_identity
        assert payload["experiment_metadata"]["execution_override"] == metadata
    assert len(Path(metadata["dispatch_gate_log"]).read_text().splitlines()) == 8
    # A watcher released after natural completion must leave analyzed inputs immutable.
    artifacts = [manifest_path, tmp_path / "progress.json", *[
        tmp_path / arm / f"{arm}_results.json" for arm in runner.ARMS
    ]]
    snapshot = {p: p.read_bytes() for p in artifacts}
    wrapper.main(command)
    assert all(p.read_bytes() == value for p, value in snapshot.items())
    assert list(map(len, clients)) == [8, 8]
