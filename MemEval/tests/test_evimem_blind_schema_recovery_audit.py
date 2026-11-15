"""Independent evidence checks on offline blind-Judge recovery traces."""

from __future__ import annotations

import fcntl
import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_evimem_blind_schema_recovery as audit  # noqa: E402
from test_evimem_blind_schema_recovery import (  # noqa: E402
    INVALID,
    blind,
    factory,
    fake_client,
    fixture,
    fixtures,
    recovery,
    snapshot,
)


def recovered(tmp_path, *, transport_error=False, initial_error=False):
    args = [INVALID, RuntimeError("offline before recovery")] if initial_error else None
    output, pid, packet, mapping, observed = fixture(tmp_path, args)
    if initial_error:
        common = recovery.common_context(output)
        with pytest.raises(blind.AuditResponseError):
            blind._judge_one(packet, mapping, common["attachment"], common["protocol"],
                             output, fake_client([INVALID], observed))
    valid = json.dumps(fixtures._judgment(packet, mapping))
    responses = [RuntimeError("offline recovery transport error"), valid] if transport_error else [
        INVALID, valid,
    ]
    recovery.recover(output, pid, invoke_factory=factory(responses, observed))
    return output, pid, packet, mapping, observed


@pytest.mark.parametrize("checkpoint", [False, True])
def test_independent_recovery_audit_accepts_all_costs_without_mutating_or_reading_gold(
    tmp_path, monkeypatch, checkpoint
):
    output, pid, packet, mapping, observed = recovered(tmp_path)
    if checkpoint:
        common = recovery.common_context(output)
        blind._judge_one(packet, mapping, common["attachment"], common["protocol"], output, None)
    before = snapshot(tmp_path)
    original = Path.open

    def guard(path, *args, **kwargs):
        if path.name in {"targets.jsonl", "scores.jsonl"}:
            pytest.fail("Recovery audit accessed gold or benchmark scores")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guard)
        result = audit.analyze(output)
    assert result["status"] == "complete" and result["max_additional_attempts"] == 5
    assert result["events"][0]["checkpoint_present"] is checkpoint
    assert result["events"][0]["additional_physical_attempts"] == 2
    assert result["schema_invalid_physical_usage"]["calls"] == 2
    assert result["additional_operational_usage"]["calls"] == 2
    assert result["all_observed_physical_usage"]["calls"] == len(observed) == 4
    assert result["all_observed_physical_usage"]["input_tokens"] == 400
    assert snapshot(tmp_path) == before


def test_recovery_transport_error_is_counted_and_never_reported_as_zero_usage(tmp_path):
    output, _, _, _, observed = recovered(tmp_path, transport_error=True, initial_error=True)
    result = audit.analyze(output)
    assert result["additional_operational_usage"]["calls"] == 2
    assert result["all_observed_physical_usage"]["calls"] == len(observed) == 5
    assert result["all_observed_physical_usage"]["input_tokens"] is None
    assert result["additional_operational_usage"]["input_tokens"] is None
    assert result["all_observed_physical_usage"]["observed_partial_token_sums"][
        "input_tokens"
    ] == 300


def rewrite_record(path, transform):
    value = json.loads(path.read_text())
    transform(value)
    value["record_sha256"] = blind.content_hash({
        k: v for k, v in value.items() if k != "record_sha256"
    })
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("mutation", ["archive", "physical", "first_attempt", "initial_error",
                                     "extra_ordinal", "false_terminal", "favorable_only_retry"])
def test_independent_audit_rejects_tampering_or_unbounded_recovery(tmp_path, mutation):
    output, _, _, _, _ = recovered(tmp_path, initial_error=True)
    folder = next((output / "blind_schema_recovery_v1").iterdir())
    if mutation == "archive":
        path = next((folder / "archives").glob("*/logical.json"))
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "physical":
        plan = json.loads((folder / "plan.json").read_text())
        path = output / next(iter(plan["initial_physical_sha256"]))
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "first_attempt":
        plan = json.loads((folder / "plan.json").read_text())
        path = output / plan["first_attempt"]["original_paths"]["logical"]
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "initial_error":
        path = next((output / "request_traces/errors").glob("*.json.gz"))
        with gzip.open(path, "rt") as stream:
            value = json.load(stream)
        with gzip.open(path, "wt", compresslevel=1) as stream:
            json.dump(value, stream)
    elif mutation == "extra_ordinal":
        for index in range(3, 7):
            for suffix in ("intent", "result"):
                target = folder / "attempts" / f"{index:03d}.{suffix}.json"
                target.write_bytes((folder / "attempts" / f"002.{suffix}.json").read_bytes())
    elif mutation == "false_terminal":
        rewrite_record(folder / "status.json", lambda value: value.update(status="exhausted"))
    else:
        rewrite_record(folder / "attempts/001.result.json", lambda value: value.update(
            status="schema_valid", invalid_reason=None,
        ))
    with pytest.raises((audit.IntegrityError, ValueError)):
        audit.analyze(output)


@pytest.mark.parametrize("name", [".audit.lock", ".blind_schema_recovery.lock"])
def test_audit_refuses_active_mutator_without_writing(tmp_path, name):
    output, _, _, _, _ = recovered(tmp_path)
    before = snapshot(output)
    with (output / name).open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(audit.IntegrityError, match="audit_or_recovery_is_active"):
            audit.analyze(output)
    assert snapshot(output) == before


def test_exhausted_recovery_cannot_pass_complete_audit(tmp_path):
    output, pid, _, _, observed = fixture(tmp_path)
    status = recovery.recover(output, pid, invoke_factory=factory([INVALID] * 5, observed))
    assert status["status"] == "exhausted"
    with pytest.raises(audit.IntegrityError, match="recovery_not_complete"):
        audit.analyze(output)
