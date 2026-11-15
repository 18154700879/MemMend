"""Offline V2 input/provenance tests; no model calls or study-data access."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import summarize_evimem_edit_blind_factorial_v2 as analysis  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


fixture = load("v2_factorial_fixture", ROOT / "tests/test_evimem_edit_blind_factorial_summary.py")
blind = analysis.blind


def structured(packet, mapping):
    original = fixture.fixtures._judgment(packet, mapping)
    return json.dumps({"assessments": {row["label"]: row for row in original["assessments"]}})


def verify(output, packet, mapping, attachment, saved):
    return analysis.verify_traces(
        output, attachment, [packet], {packet["packet_id"]: mapping},
        {packet["packet_id"]: saved}, blind.protocol_record()[0], analysis.Inspector(),
    )


def test_original_plan_and_statistical_functions_are_reused_unchanged():
    assert blind.file_sha(analysis.PLAN) == analysis.PLAN_SHA256
    assert blind.file_sha(analysis.ORIGINAL) == analysis.ORIGINAL_SHA256
    assert analysis.engine.STUDY == "source_edit_blind_factorial_analysis_v1"
    rows = [fixture.question(
        str(i), f"group{i}", i + 1, ["adequate", "inadequate", "uncertain", "adequate"],
        baseline="inadequate" if i % 2 else "adequate",
    ) for i in range(10)]
    for row in rows:
        for entry in row["assessments"].values():
            entry["preserves_baseline_supported_information"] = "uncertain"
    plan = fixture.plan()
    assert analysis.engine.estimate(rows, plan, draws=99) == fixture.analysis.estimate(
        rows, plan, draws=99,
    )
    assert analysis.engine.diagnostics(rows) == fixture.analysis.diagnostics(rows)


def test_physical_error_and_schema_retry_keep_exact_request_and_unknown_cost(tmp_path):
    (packet, mapping), _ = fixture.fixtures._packet_pair()
    client = fixture.fake_client([
        RuntimeError("offline transport failure"), '{"assessments":{}}',
        structured(packet, mapping),
    ])
    attachment = {"identity_sha256": "offline-v2-only"}
    protocol = blind.protocol_record()[0]
    with pytest.raises(Exception, match="Physical completion failed"):
        blind._judge_one(packet, mapping, attachment, protocol, tmp_path, client)
    saved = blind._judge_one(packet, mapping, attachment, protocol, tmp_path, client)
    report = verify(tmp_path, packet, mapping, attachment, saved)
    assert report["physical_all_attempts"]["calls"] == 3
    assert report["logical_successful_requests"]["calls"] == 2
    assert report["physical_all_attempts"]["input_tokens"] is None
    assert report["physical_all_attempts"]["observed_partial_token_sums"]["input_tokens"] == 200
    assert report["judgments_using_schema_retry"] == 1


def test_independent_schema_verifier_rejects_self_consistent_producer_tampering(
    tmp_path, monkeypatch,
):
    (packet, mapping), _ = fixture.fixtures._packet_pair()
    schema = blind.response_schema(packet)
    schema["properties"]["assessments"]["properties"]["A"]["properties"][
        "factual_support"
    ]["enum"] = ["supported"]
    monkeypatch.setattr(blind, "response_schema", lambda _packet: schema)
    attachment = {"identity_sha256": "tampered-v2-only"}
    saved = blind._judge_one(
        packet, mapping, attachment, blind.protocol_record()[0], tmp_path,
        fixture.fake_client([structured(packet, mapping)]),
    )
    with pytest.raises(analysis.IntegrityError, match="checkpoint_independent_schema_hash"):
        verify(tmp_path, packet, mapping, attachment, saved)


@pytest.mark.parametrize("mutation", ["v1_stage", "extra_complete"])
def test_old_trace_or_discarded_success_cannot_enter_v2(tmp_path, mutation):
    (packet, mapping), _ = fixture.fixtures._packet_pair()
    attachment = {"identity_sha256": "offline-v2-only"}
    saved = blind._judge_one(
        packet, mapping, attachment, blind.protocol_record()[0], tmp_path,
        fixture.fake_client([structured(packet, mapping)]),
    )
    path = next((tmp_path / "physical_traces").rglob("*.json"))
    row = json.loads(path.read_text())
    if mutation == "v1_stage":
        row["metadata"]["stage"] = "BLIND_AUDIT/attempt_1"
        error = "v2_trace_packet_stage"
    else:
        row["attempt_id"] = "unexpected_extra_success"
        path = path.with_name(row["attempt_id"] + ".json")
        error = "no_discarded_complete_v2_responses"
    row["record_sha256"] = blind.content_hash({
        key: value for key, value in row.items() if key != "record_sha256"
    })
    path.write_text(json.dumps(row))
    with pytest.raises(analysis.IntegrityError, match=error):
        verify(tmp_path, packet, mapping, attachment, saved)


@pytest.fixture(scope="module")
def completed_v2(tmp_path_factory):
    directory = tmp_path_factory.mktemp("v2_factorial_offline")
    data, run = fixture.fixtures._make_factorial_fixture(directory)
    source, output = directory / "v1", directory / "v2"
    blind.v1.prepare(data, source)
    blind.v1.attach(data, run, source)
    amendment = json.loads(blind.DEFAULT_PROTOCOL.read_text())
    amendment["source_artifacts"] = {
        name: blind.file_sha(source / name) for name in amendment["source_artifacts"]
    }
    protocol_path = directory / "fixture_protocol.json"
    protocol_path.write_text(json.dumps(amendment))
    blind.attach(source, output, protocol_path)
    attachment, packets, mappings, protocol = blind._load_attachment(output, protocol_path)
    for packet in packets:
        mapping = mappings[packet["packet_id"]]
        blind._judge_one(packet, mapping, attachment, protocol, output,
                         fixture.fake_client([structured(packet, mapping)]))
    blind.summarize(output, protocol_path)
    return output, protocol_path


def test_complete_300_integration_preserves_statistics_and_read_only_inputs(
    completed_v2, tmp_path, monkeypatch,
):
    output, protocol = completed_v2
    binding = json.loads(analysis.BINDING.read_text())
    binding["v2_protocol_sha256"] = blind.file_sha(protocol)
    binding_path = tmp_path / "fixture_binding.json"
    binding_path.write_text(json.dumps(binding))
    monkeypatch.setattr(analysis, "V2_PROTOCOL_SHA256", blind.file_sha(protocol))
    monkeypatch.setattr(analysis, "BINDING_SHA256", blind.file_sha(binding_path))
    before = {str(p): blind.file_sha(p) for p in output.rglob("*") if p.is_file()}
    original_open = Path.open

    def protect(path, *args, **kwargs):
        if path.name in {"targets.jsonl", "scores.jsonl"}:
            pytest.fail("Reference or score access")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", protect)
    monkeypatch.setattr(blind, "make_client", lambda *_a, **_k: pytest.fail("Model call"))
    result = analysis.analyze(output, protocol_path=protocol, binding_path=binding_path)
    assert result["status"] == "complete" and result["study"] == analysis.STUDY
    assert result["main_questions"] == 250 and result["reverse_questions_excluded"] == 50
    assert result["usage"]["completed_judgments"] == 300
    assert result["usage"]["physical_all_attempts"]["calls"] == 300
    assert result["estimates"]["draws"] == 50000
    assert len(result["estimates"]["endpoints"]) == 6
    assert all(len(value["contrasts"]) == 7 for value in result["estimates"]["endpoints"].values())
    assert result["imported_v1_judgments"] == 0
    assert "fixed sampling strata" in analysis.markdown(result)
    after = {str(p): blind.file_sha(p) for p in output.rglob("*") if p.is_file()}
    assert before == after


def test_missing_inputs_never_generate_estimates_and_binding_tampering_rejected(tmp_path):
    missing = tmp_path / "missing"
    report = analysis.analyze(missing)
    assert report["status"] == "pending" and report["estimates"] is None
    assert not missing.exists()
    binding = copy.deepcopy(json.loads(analysis.BINDING.read_text()))
    binding["v2_protocol_sha256"] = "wrong"
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(binding))
    with pytest.raises(analysis.IntegrityError, match="frozen_v2_analysis_dependency_hash"):
        analysis.analyze(missing, binding_path=changed)


def test_outputs_cannot_overwrite_v1_or_inputs(tmp_path):
    source, output = tmp_path / "input", tmp_path / "output"
    with pytest.raises(ValueError, match="separate"):
        analysis.output_path_checked(source, source)
    output.mkdir()
    (output / "summary.json").write_text(json.dumps({
        "study": "source_edit_blind_factorial_analysis_v1",
        "analysis_plan_sha256": analysis.PLAN_SHA256, "audit_input": str(source),
    }))
    with pytest.raises(ValueError, match="different artifact"):
        analysis.output_path_checked(output, source)
