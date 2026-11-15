"""Complete synthetic study verifies the separate bounded-recovery adapter."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import summarize_evimem_edit_blind_factorial as original  # noqa: E402
import summarize_evimem_edit_blind_factorial_v2_recovered as analysis  # noqa: E402
from test_evimem_blind_v2_schema_recovery import (  # noqa: E402
    blind,
    make_exhausted,
    old_tests,
    recover,
    recovery,
    valid_text,
)
from test_evimem_blind_v2_schema_recovery import state as state_fixture  # noqa: E402

state = state_fixture


def configure(state, tmp_path, monkeypatch):
    audit = analysis.recovery_audit
    monkeypatch.setattr(audit, "POLICY", recovery.POLICY)
    monkeypatch.setattr(audit, "POLICY_SHA", recovery.POLICY_SHA256)
    rb = json.loads(analysis.BINDING.read_text())
    rb["recovery_policy_sha256"] = recovery.POLICY_SHA256
    rp = tmp_path / "fixture_recovered_binding.json"
    rp.write_text(json.dumps(rb))
    monkeypatch.setattr(analysis, "BINDING", rp)
    monkeypatch.setattr(analysis, "BINDING_SHA", blind.file_sha(rp))
    original_factory = analysis.private_base

    def fixture_base():
        base = original_factory()
        binding = json.loads(base.BINDING.read_text())
        binding["v2_protocol_sha256"] = blind.file_sha(state["protocol_path"])
        path = tmp_path / "fixture_base_binding.json"
        path.write_text(json.dumps(binding))
        base.V2_PROTOCOL_SHA256 = blind.file_sha(state["protocol_path"])
        base.BINDING_SHA256 = blind.file_sha(path)
        run = base.analyze
        base.analyze = lambda directory, protocol_path: run(
            directory, protocol_path=protocol_path, binding_path=path,
        )
        return base

    monkeypatch.setattr(analysis, "private_base", fixture_base)


def test_full_study_retains_exact_statistics_and_every_recovery_cost(state, tmp_path, monkeypatch):
    make_exhausted(state)
    recover(state, [state["invalid"], state["valid"]])
    common = state["common"]
    for packet in common["packets"].values():
        mapping = common["mappings"][packet["packet_id"]]
        blind._judge_one(packet, mapping, common["attachment"], common["protocol"], state["output"],
                         old_tests.fake_client([valid_text(packet, mapping)], []))
    blind.summarize(state["output"], state["protocol_path"])
    configure(state, tmp_path, monkeypatch)
    before = old_tests.snapshot(state["output"])
    monkeypatch.setattr(blind, "make_client", lambda *_a, **_k: pytest.fail("Model call"))
    result = analysis.analyze(state["output"], state["protocol_path"])
    assert result["status"] == "complete" and result["study"] == analysis.STUDY
    assert result["authorized_archived_invalid_physical_responses"] == 2
    assert result["usage"]["physical_all_attempts"]["calls"] == 303
    assert result["usage"]["logical_successful_requests"]["calls"] == 301
    assert result["independent_recovery_audit"]["additional_operational_usage"]["calls"] == 2
    assert result["main_questions"] == 250 and result["reverse_questions_excluded"] == 50
    assert result["estimates"]["draws"] == 50000
    attachment, packets, mappings, protocol = blind._load_attachment(
        state["output"], state["protocol_path"],
    )
    complete, missing = blind._checked_judge_results(
        state["output"], attachment, packets, mappings, protocol,
    )
    assert not missing
    sample = json.loads((state["output"] / "sample.json").read_text())
    questions = original.checked_questions(
        sample, attachment, packets, mappings, complete, protocol, original.Inspector(),
    )
    expected = original.estimate(questions, json.loads(original.PLAN.read_text()))
    assert result["estimates"] == expected
    assert old_tests.snapshot(state["output"]) == before
    ordinary = next(path for path in (state["output"] / "judge_checkpoints").glob("*.json")
                    if path.stem != state["pid"])
    held = ordinary.with_suffix(".held")
    ordinary.rename(held)
    try:
        pending = analysis.analyze(state["output"], state["protocol_path"])
        assert pending["status"] == "pending" and pending["estimates"] is None
    finally:
        held.rename(ordinary)


def test_unproved_archive_ids_cannot_relax_original_complete_response_guard(
    state, tmp_path, monkeypatch,
):
    make_exhausted(state)
    recover(state, [state["valid"]])
    configure(state, tmp_path, monkeypatch)
    proof = analysis.recovery_audit.analyze(state["output"], state["protocol_path"])
    allowed, _ = analysis.authorize_archived_ids(state["output"], proof)
    assert len(allowed) == 1
    changed = copy.deepcopy(proof)
    changed["events"][0]["archived_invalid_physical_attempt_ids"] = []
    with pytest.raises(ValueError, match="differ from proved invalid archives"):
        analysis.authorize_archived_ids(state["output"], changed)
