"""Offline checks for 100 RPM execution with frozen GPT checkpoint identities."""

import copy
import importlib.util
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import test_propmem_cross_model as shared

from agents_memory.checkpoint import content_hash


def load_script(name):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            f"openai_100rpm_test_{name}", scripts / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


@pytest.fixture(scope="module")
def wrapper():
    return load_script("resume_propmem_openai_100rpm")


def test_concurrent_dispatches_use_100_rpm_but_expose_isolated_historical_policy(
    wrapper, tmp_path, monkeypatch
):
    now = [0.0]
    monkeypatch.setattr(wrapper.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(wrapper.time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay))
    original = {"requests_per_minute": 28, "nested": {"model": "frozen"}}
    historical = copy.deepcopy(original)
    path = tmp_path / "dispatches.jsonl"
    pacer = wrapper.RuntimePacer(historical, path)
    historical["requests_per_minute"] = 100
    historical["nested"]["model"] = "changed"
    public = pacer.public_dict()
    public["requests_per_minute"] = 1
    public["nested"]["model"] = "also changed"
    assert pacer.public_dict() == original

    barrier = threading.Barrier(6)

    def dispatch(_):
        barrier.wait(timeout=5)
        pacer.wait()

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(dispatch, range(6)))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [event["monotonic_seconds"] for event in events] == pytest.approx(
        [0.6, 1.2, 1.8, 2.4, 3.0, 3.6]
    )
    assert all(event["effective_rpm"] == 100 for event in events)
    assert pacer.public_dict() == original


@pytest.mark.parametrize("campaign_name", ["gpt4o", "gpt51"])
def test_rate_override_reuses_all_checkpoints_and_only_changes_artifact_metadata(
    wrapper, tmp_path, campaign_name
):
    module_name, run_id = wrapper.CAMPAIGNS[campaign_name]
    runner = load_script(module_name)
    args, identity, expected, systems, navigation, behavior, qid = shared.context(runner, tmp_path)
    defaults = runner.parse_args(["--output-dir", str(tmp_path)])
    args.model = defaults.model
    args.reasoning_effort = defaults.reasoning_effort
    historical = runner.make_pacer(defaults).public_dict()
    assert historical["requests_per_minute"] == 28
    identity.update(
        run_id=run_id, model=args.model, reasoning_effort=args.reasoning_effort,
        request_pacing=historical,
    )
    original_identity = copy.deepcopy(identity)
    client, calls = shared.fake_client(shared.responses())
    first = runner.Campaign(args, identity, expected, systems, navigation, behavior, client)
    rows = first.run_question(qid)
    assert len(calls) == 8
    assert sum(call["model"] == args.model for call in calls) == 6
    assert sum(call["model"] == args.judge_model for call in calls) == 2
    # Before aggregate persistence, every file is an immutable checkpoint or trace.
    checkpoint_and_trace_bytes = {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    }
    assert checkpoint_and_trace_bytes
    records = runner.load_records(tmp_path, first.identity_sha, expected)
    runner.persist_results(
        tmp_path, identity, records, expected, "answers_complete", {}, time.monotonic()
    )
    original_artifacts = {
        arm: json.loads((tmp_path / arm / f"{arm}_results.json").read_text())
        for arm in runner.ARMS
    }

    dispatch_path = tmp_path / "dispatches.jsonl"
    pacer = wrapper.RuntimePacer(historical, dispatch_path)
    resumed_identity = {**copy.deepcopy(identity), "request_pacing": pacer.public_dict()}
    resumed_client, resumed_calls = shared.fake_client([])
    create = resumed_client.chat.completions.create

    def request(**kwargs):
        pacer.wait()
        return create(**kwargs)

    resumed_client.chat.completions.create = request
    resumed = runner.Campaign(
        args, resumed_identity, expected, systems, navigation, behavior, resumed_client
    )
    assert resumed.identity_sha == first.identity_sha == content_hash(original_identity)
    assert resumed.run_question(qid) == rows
    metadata = {
        "effective_request_pacing": {"requests_per_minute": 100},
        "historical_identity_retained_for_checkpoint_compatibility": True,
        "dispatch_gate_log": str(dispatch_path),
    }
    persist = wrapper.with_execution_metadata(runner, runner.persist_results, metadata)
    progress = persist(
        tmp_path, resumed_identity,
        runner.load_records(tmp_path, resumed.identity_sha, expected), expected,
        "answers_complete", {}, time.monotonic(),
    )
    assert resumed_calls == []
    assert not dispatch_path.exists()
    assert identity == resumed_identity == original_identity
    assert all(path.read_bytes() == value for path, value in checkpoint_and_trace_bytes.items())
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["identity"] == original_identity
    assert manifest["identity_sha256"] == content_hash(original_identity)
    assert manifest["execution_metadata"] == metadata
    assert manifest["progress"] == progress
    assert json.loads((tmp_path / "progress.json").read_text()) == progress
    assert progress["execution_metadata"] == metadata
    assert progress["n_complete_all_arms"] == progress["n_expected"] == 1
    for arm in runner.ARMS:
        payload = json.loads((tmp_path / arm / f"{arm}_results.json").read_text())
        assert payload["experiment_metadata"].pop("execution_override") == metadata
        assert payload == original_artifacts[arm]
