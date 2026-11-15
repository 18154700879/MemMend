"""Independent V2 bounded-recovery checks on synthetic request traces only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_evimem_blind_v2_schema_recovery as audit  # noqa: E402
from test_evimem_blind_v2_schema_recovery import (  # noqa: E402
    blind,
    make_exhausted,
    old_tests,
    recover,
    recovery,
)
from test_evimem_blind_v2_schema_recovery import (  # noqa: E402
    state as state_fixture,
)

state = state_fixture


def prepare(state, monkeypatch, responses=None):
    ctx = make_exhausted(state)
    recover(state, responses or [state["invalid"], state["valid"]])
    monkeypatch.setattr(audit, "POLICY", recovery.POLICY)
    monkeypatch.setattr(audit, "POLICY_SHA", recovery.POLICY_SHA256)
    return ctx


@pytest.mark.parametrize("checkpoint", [False, True])
def test_independent_sidecar_proves_bound_archives_and_exact_native_request(
    state, monkeypatch, checkpoint,
):
    ctx = prepare(state, monkeypatch)
    if checkpoint:
        blind._judge_one(state["packet"], state["mapping"], ctx["attachment"],
                         ctx["protocol"], state["output"], None)
    before = old_tests.snapshot(state["output"])
    result = audit.analyze(state["output"], state["protocol_path"])
    assert result["status"] == "complete" and result["max_additional_attempts"] == 3
    assert result["events"][0]["checkpoint_present"] is checkpoint
    assert len(result["events"][0]["archived_invalid_physical_attempt_ids"]) == 2
    assert result["additional_operational_usage"]["calls"] == 2
    assert result["all_observed_physical_usage"]["calls"] == 4
    assert old_tests.snapshot(state["output"]) == before


def test_transport_error_counts_toward_bound_with_unknown_cost(state, monkeypatch):
    prepare(state, monkeypatch, [RuntimeError("offline"), state["valid"]])
    result = audit.analyze(state["output"], state["protocol_path"])
    assert result["all_observed_physical_usage"]["input_tokens"] is None
    assert result["additional_operational_usage"]["calls"] == 2
    assert result["additional_operational_usage"]["input_tokens"] is None


@pytest.mark.parametrize("mutation", ["archive", "extra_attempt", "false_first_valid"])
def test_independent_sidecar_rejects_modified_or_unbounded_evidence(state, monkeypatch, mutation):
    ctx = prepare(state, monkeypatch)
    if mutation == "archive":
        path = next((ctx["recovery"] / "archives").glob("*/request.json.gz"))
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "extra_attempt":
        for ordinal in (3, 4):
            for suffix in ("intent", "result"):
                folder = ctx["recovery"] / "attempts"
                (folder / f"{ordinal:03d}.{suffix}.json").write_bytes(
                    (folder / f"002.{suffix}.json").read_bytes())
    else:
        path = ctx["recovery"] / "attempts/001.result.json"
        row = json.loads(path.read_text())
        row.update(status="schema_valid", invalid_reason=None)
        row["record_sha256"] = blind.content_hash({
            key: value for key, value in row.items() if key != "record_sha256"
        })
        path.write_text(json.dumps(row))
    with pytest.raises((audit.IntegrityError, ValueError)):
        audit.analyze(state["output"], state["protocol_path"])


def test_exhausted_recovery_never_passes_complete_sidecar(state, monkeypatch):
    prepare(state, monkeypatch, [state["invalid"]] * 3)
    with pytest.raises(audit.IntegrityError, match="recovery_not_complete"):
        audit.analyze(state["output"], state["protocol_path"])
