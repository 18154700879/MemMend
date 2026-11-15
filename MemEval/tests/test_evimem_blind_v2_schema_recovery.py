"""Offline tests for bounded exact native-schema V2 consistency recovery."""

from __future__ import annotations

import copy
import fcntl
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recovery = _load("blind_v2_recovery_tests", ROOT / "scripts/recover_evimem_blind_v2_schema.py")
old_tests = _load("old_recovery_fixtures_v2", ROOT / "tests/test_evimem_blind_schema_recovery.py")
blind = recovery.blind


def valid_text(packet, mapping):
    value = old_tests.fixtures._judgment(packet, mapping)
    return json.dumps({"assessments": {x["label"]: x for x in value["assessments"]}})


def invalid_text(packet, mapping):
    value = json.loads(valid_text(packet, mapping))
    entry = value["assessments"][packet["baseline_label"]]
    entry["factual_support"] = "supported"
    entry["unsupported_or_uncertain_claims"] = [{
        "text": "Synthetic claim", "verdict": "uncertain", "source_ids": [],
        "reason": "Synthetic consistency mismatch, without target or score.",
    }]
    text = json.dumps(value)
    with pytest.raises(blind.AuditResponseError, match="aggregate_support_disagrees_with_claims"):
        blind.validate_judgment(text, packet, set(mapping["source_ids"]))
    return text


@pytest.fixture
def state(tmp_path, monkeypatch):
    data, run = old_tests.fixtures._make_factorial_fixture(tmp_path)
    source, output = tmp_path / "v1", tmp_path / "v2"
    blind.v1.prepare(data, source)
    blind.v1.attach(data, run, source)
    protocol_data = json.loads(blind.DEFAULT_PROTOCOL.read_text())
    protocol_data["source_artifacts"] = {
        name: blind.file_sha(source / name) for name in protocol_data["source_artifacts"]
    }
    protocol_path = tmp_path / "synthetic_v2_protocol.json"
    protocol_path.write_text(json.dumps(protocol_data))
    policy = json.loads(recovery.POLICY.read_text())
    policy["source_protocol_sha256"] = blind.file_sha(protocol_path)
    policy_path = tmp_path / "synthetic_recovery_policy.json"
    policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(recovery, "POLICY", policy_path)
    monkeypatch.setattr(recovery, "POLICY_SHA256", blind.file_sha(policy_path))
    blind.attach(source, output, protocol_path)
    common = recovery.common_context(output, protocol_path)
    pid = sorted(common["packets"])[0]
    packet, mapping = common["packets"][pid], common["mappings"][pid]
    return {"output": output, "protocol_path": protocol_path, "common": common,
            "pid": pid, "packet": packet, "mapping": mapping,
            "invalid": invalid_text(packet, mapping), "valid": valid_text(packet, mapping),
            "observed": []}


def make_exhausted(state):
    with pytest.raises(blind.AuditResponseError, match="v2_schema_retry_exhausted"):
        blind._judge_one(
            state["packet"], state["mapping"], state["common"]["attachment"],
            state["common"]["protocol"], state["output"],
            old_tests.fake_client([state["invalid"]] * 2, state["observed"]),
        )
    return recovery.packet_context(state["common"], state["pid"])


def factory(responses, observed):
    def build(ctx):
        base = old_tests.fake_client(responses, observed)

        def invoke(request, metadata):
            client = blind.bound_client(
                base, ctx["output"], ctx["run_sha"], metadata["case_id"], metadata["stage"],
                "gpt-5.2", "none", 4096, response_model="gpt-5.2-2025-12-11",
            )
            return client.chat.completions.create(**request)
        return invoke
    return build


def recover(state, responses=None, invoke_factory=None):
    return recovery.recover(
        state["output"], state["pid"], protocol_path=state["protocol_path"],
        invoke_factory=invoke_factory or factory(responses, state["observed"]),
    )


def test_inspect_is_read_only_and_requires_two_invalid_native_requests(state):
    make_exhausted(state)
    before = old_tests.snapshot(state["output"])
    result = recovery.inspect(state["output"], protocol_path=state["protocol_path"])
    assert [row["packet_id"] for row in result["eligible"]] == [state["pid"]]
    assert result["eligible"][0]["invalid_reason"] == "aggregate_support_disagrees_with_claims"
    assert result["max_additional_physical_attempts"] == 3
    assert result["excluded"] == {"attempt_1_transport_pending": 299}
    assert old_tests.snapshot(state["output"]) == before


@pytest.mark.parametrize("stage", [1, 2])
def test_valid_original_cache_is_never_retried(state, stage):
    responses = [state["valid"]] if stage == 1 else [state["invalid"], state["valid"]]
    blind._judge_one(state["packet"], state["mapping"], state["common"]["attachment"],
                    state["common"]["protocol"], state["output"],
                    old_tests.fake_client(responses, state["observed"]))
    (state["output"] / "judge_checkpoints" / f"{state['pid']}.json").unlink()
    with pytest.raises(ValueError):
        recover(state, invoke_factory=lambda _: pytest.fail("Retried a valid judgment"))
    assert not (state["output"] / "blind_v2_schema_recovery_v1").exists()


@pytest.mark.parametrize("lockname", [".audit.lock", ".blind_v2_schema_recovery.lock"])
def test_both_locks_precede_client_plan_archive_and_mutation(state, lockname):
    make_exhausted(state)
    path = state["output"] / lockname
    path.touch()
    before = old_tests.snapshot(state["output"])
    with path.open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(recovery.RecoveryError, match="audit_is_active"):
            recover(state, invoke_factory=lambda _: pytest.fail("Client before locks"))
    assert old_tests.snapshot(state["output"]) == before


def test_first_valid_exact_native_request_stops_and_preserves_original_evidence(state):
    ctx = make_exhausted(state)
    physical_before = old_tests.snapshot(state["output"] / "physical_traces")
    cache, logical = ctx["cache_path"].read_bytes(), ctx["logical_path"].read_bytes()
    result = recover(state, [state["invalid"], state["valid"], state["invalid"]])
    assert result["status"] == "recovered" and result["additional_physical_attempts"] == 2
    calls = state["observed"]
    assert len(calls) == 4 and calls[1] == calls[2] == calls[3]
    assert calls[1]["response_format"] == {
        "type": "json_schema", "json_schema": {
            "name": "blind_assessments_v2", "strict": True,
            "schema": blind.response_schema(state["packet"]),
        },
    }
    assert not (state["output"] / "judge_checkpoints" / f"{state['pid']}.json").exists()
    for name, payload in physical_before.items():
        assert (state["output"] / "physical_traces" / name).read_bytes() == payload
    plan = json.loads((ctx["recovery"] / "plan.json").read_text())
    archive = ctx["recovery"] / "archives" / plan["initial_source_physical_attempt_id"]
    assert (archive / "request.json.gz").read_bytes() == cache
    assert (archive / "logical.json").read_bytes() == logical
    repeated = recover(state, invoke_factory=lambda _: pytest.fail("Request after first valid"))
    assert repeated["status"] == "recovered"
    saved = blind._judge_one(state["packet"], state["mapping"], ctx["attachment"],
                            ctx["protocol"], state["output"], None)
    assert saved["schema_attempt"] == 2 and saved["schema_version"] == 2
    assert saved["usage"]["calls"] == 2
    assert saved["usage"]["observed_physical_usage"]["calls"] == 4


def test_three_invalid_attempts_are_finite_and_cache_fences_normal_resume(state):
    ctx = make_exhausted(state)
    result = recover(state, [state["invalid"]] * 3)
    assert result["status"] == "exhausted" and result["additional_physical_attempts"] == 3
    assert len(state["observed"]) == 5 and ctx["cache_path"].exists()
    repeated = recover(state, invoke_factory=lambda _: pytest.fail("Fourth additional attempt"))
    assert repeated["status"] == "exhausted" and len(state["observed"]) == 5
    with pytest.raises(blind.AuditResponseError):
        blind._judge_one(state["packet"], state["mapping"], ctx["attachment"],
                        ctx["protocol"], state["output"], None)
    assert len(state["observed"]) == 5


def test_transport_failures_consume_limit_and_unknown_usage_is_not_zero(state):
    ctx = make_exhausted(state)
    original = ctx["cache_path"].read_bytes()
    result = recover(state, [RuntimeError("offline")] * 3)
    assert result["status"] == "exhausted" and result["additional_physical_attempts"] == 3
    assert len(state["observed"]) == 5
    assert ctx["cache_path"].read_bytes() == original
    usage = result["usage"]  # Original attempt_2 plus its three additional physical attempts.
    assert usage["calls"] == 4 and not usage["usage_complete"]
    assert usage["input_tokens"] is None and usage["output_tokens"] is None


def test_missing_physical_accounting_blocks_before_second_request(state):
    make_exhausted(state)
    invocations = []

    def empty_factory(_ctx):
        def invoke(request, metadata):
            invocations.append(copy.deepcopy(request))
            raise RuntimeError("No physical record was durably written")
        return invoke

    result = recover(state, invoke_factory=empty_factory)
    assert result["status"] == "blocked_unknown_physical_accounting"
    assert len(invocations) == 1
    again = recover(state, invoke_factory=lambda _: pytest.fail("Retry with missing accounting"))
    assert again["status"] == "blocked_unknown_physical_accounting"
