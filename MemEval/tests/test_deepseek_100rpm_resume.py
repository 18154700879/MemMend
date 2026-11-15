"""Offline checks for the 100 RPM quota upgrade with preserved experiment identity."""

import copy
import fcntl
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import test_propmem_cross_model as shared
import test_propmem_deepseek as deepseek
from openai import OpenAI

from agents_memory.checkpoint import content_hash


@pytest.fixture
def wrapper():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "deepseek_100rpm_resume_test", scripts / "resume_propmem_deepseek_100rpm.py"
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


def test_reader_judge_and_sdk_retries_all_obey_98_rpm(wrapper, tmp_path, monkeypatch):
    fake_clock(wrapper, monkeypatch)
    historical = {"requests_per_minute": 28, "overlap_requests_per_minute": 1}
    path = tmp_path / "dispatches.jsonl"
    pacer = wrapper.RuntimePacer(historical, path)
    models = []

    def handle(request):
        model = json.loads(request.content)["model"]
        models.append(model)
        if len(models) == 1:
            return httpx.Response(500, json={"error": {"message": "retry once"}})
        return httpx.Response(200, json={
            "id": "offline", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
        })

    with OpenAI(
        api_key="offline-test", base_url="https://offline.example/v1", max_retries=1,
        http_client=httpx.Client(transport=httpx.MockTransport(handle),
                                 event_hooks={"request": [lambda r: pacer.wait()]}),
    ) as client:
        for model in ("deepseek-v4-flash", "gpt-5.2"):
            client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": "offline"}]
            )
    assert models == ["deepseek-v4-flash", "deepseek-v4-flash", "gpt-5.2"]
    dispatches = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(dispatches) == 3
    times = [0, *[row["monotonic_seconds"] for row in dispatches]]
    assert all(b - a >= 60 / 98 - 1e-12 for a, b in zip(times, times[1:]))
    assert all(row["effective_rpm"] == 98 for row in dispatches)
    assert pacer.public_dict() == historical
    pacer.public_dict()["requests_per_minute"] = 98
    assert pacer.public_dict() == historical


def test_replacement_waits_on_run_lock_despite_old_launcher_lock(wrapper, tmp_path, monkeypatch):
    (tmp_path / ".run.lock").write_text("original")
    root = tmp_path / "execution_overrides"
    root.mkdir()
    with (root / ".launcher.lock").open("a+") as launcher, (
        tmp_path / ".run.lock"
    ).open("r+") as old:
        fcntl.flock(launcher, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
        waited = []

        def sleep(delay):
            waited.append(delay)
            assert (tmp_path / ".run.lock").read_text() == "original"
            fcntl.flock(old, fcntl.LOCK_UN)

        monkeypatch.setattr(wrapper.time, "sleep", sleep)
        with (root / ".resume100.launcher.lock").open("a+") as replacement:
            fcntl.flock(replacement, fcntl.LOCK_EX | fcntl.LOCK_NB)
            wrapper.previous.wait_for_original_lock(tmp_path)
        assert waited == [5]


def test_resume_keeps_checkpoints_and_prior_audit_without_changing_identity(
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
    manifest = json.loads(manifest_path.read_text())
    original_identity = manifest["identity"]
    prior = {"authorization_path": "old-audit.json", "effective_request_pacing": {
        "requests_per_minute": 28,
    }}
    manifest["execution_metadata"] = prior
    manifest_path.write_text(json.dumps(manifest))
    checkpoints = {p: p.read_bytes() for p in tmp_path.rglob("*checkpoints/**/*.json")}
    assert checkpoints
    fake_clock(wrapper, monkeypatch)
    wrapper.main([*command, "--request-rpm", "98"])
    assert list(map(len, clients)) == [8, 8]
    assert all(path.read_bytes() == value for path, value in checkpoints.items())
    manifest = json.loads(manifest_path.read_text())
    assert manifest["identity"] == original_identity
    assert manifest["identity_sha256"] == content_hash(original_identity)
    metadata = manifest["execution_metadata"]
    assert metadata["previous_execution_override"] == prior
    assert metadata["effective_request_pacing"]["requests_per_minute"] == 98
    assert metadata["effective_request_pacing"]["authorized_model_quota_rpm"] == 100
    authorization = Path(metadata["authorization_path"])
    assert runner.sha(authorization) == metadata["authorization_sha256"]
    record = json.loads(authorization.read_text())
    assert record["user_authorization"] == wrapper.AUTHORIZATION
    assert record["previous_execution_override"] == prior
    for source, digest in record["wrapper_source_sha256"].items():
        assert runner.sha(authorization.parent / Path(source).name) == digest
    for arm in runner.ARMS:
        payload = json.loads((tmp_path / arm / f"{arm}_results.json").read_text())
        assert payload["gateway_configuration"] == original_identity
        assert payload["experiment_metadata"]["execution_override"] == metadata
    assert len(Path(metadata["dispatch_gate_log"]).read_text().splitlines()) == 8
    artifacts = [manifest_path, tmp_path / "progress.json", *[
        tmp_path / arm / f"{arm}_results.json" for arm in runner.ARMS
    ]]
    snapshot = {p: p.read_bytes() for p in artifacts}
    wrapper.main(command)
    assert all(p.read_bytes() == value for p, value in snapshot.items())
    assert list(map(len, clients)) == [8, 8]
