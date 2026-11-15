"""Focused offline checks for uniform native-structured blind audit V2."""

from __future__ import annotations

import copy
import fcntl
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = _load("blind_v2_tests", ROOT / "scripts/audit_evimem_edit_blind_v2.py")
fixtures = _load("blind_v1_fixtures_for_v2", ROOT / "tests/test_evimem_edit_blind_audit.py")


def _packet():
    return fixtures._packet_pair()[0]


def _valid(packet, mapping):
    original = fixtures._judgment(packet, mapping)
    return {"assessments": {x["label"]: x for x in original["assessments"]}}


def _client(texts, calls):
    def create(**request):
        calls.append(request)
        return ChatCompletion.model_validate({
            "id": f"offline-v2-{len(calls)}", "object": "chat.completion", "created": 1,
            "model": "gpt-5.2-2025-12-11",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": texts.pop(0),
            }}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        })
    return SimpleNamespace(max_retries=0, chat=SimpleNamespace(
        completions=SimpleNamespace(create=create),
    ))


def test_native_schema_fixes_only_container_label_and_identity():
    packet, _ = _packet()
    schema = v2.response_schema(packet)
    assert schema["required"] == ["assessments"]
    assert schema["additionalProperties"] is False
    assessments = schema["properties"]["assessments"]
    assert assessments["required"] == list("ABCDE")
    answers = {x["label"]: x["text"] for x in packet["answers"]}
    baseline = packet["baseline_label"]
    for label, entry in assessments["properties"].items():
        assert set(entry["required"]) == set(entry["properties"])
        assert entry["additionalProperties"] is False
        fields = entry["properties"]
        assert fields["label"]["enum"] == [label]
        assert fields["factual_support"]["enum"] == [
            "supported", "unsupported", "uncertain", "no_factual_claim",
        ]
        assert fields["answer_sufficiency"]["enum"] == ["sufficient", "insufficient", "uncertain"]
        if label == baseline:
            assert fields["preserves_baseline_supported_information"]["enum"] == ["baseline"]
            assert fields["new_or_changed_claims"]["maxItems"] == 0
        elif answers[label] == answers[baseline]:
            assert fields["preserves_baseline_supported_information"]["enum"] == ["yes"]
            assert fields["new_or_changed_claims"]["maxItems"] == 0
        else:
            assert fields["preserves_baseline_supported_information"]["enum"] == [
                "yes", "no", "uncertain",
            ]
            assert fields["new_or_changed_claims"]["maxItems"] == 80
        for name in ("new_or_changed_claims", "unsupported_or_uncertain_claims"):
            claim = fields[name]["items"]
            assert claim["additionalProperties"] is False
            assert set(claim["required"]) == {"text", "verdict", "source_ids", "reason"}


def test_request_contract_and_unchanged_semantic_rubric():
    packet, _ = _packet()
    protocol, _ = v2.protocol_record()
    prompt = v2.render_prompt(packet)
    original = v2.v1.render_prompt(packet)
    assert prompt[prompt.index("\nORIGINAL RECORDS (DATA)"):] == original[
        original.index("\nORIGINAL RECORDS (DATA)"):
    ]
    assert v2.AUDIT_INSTRUCTIONS.startswith(v2.v1.AUDIT_INSTRUCTIONS.split("Return ONLY")[0])
    assert v2.v1.AUDIT_INSTRUCTIONS.split("Allowed factual_support values:")[1] in (
        v2.AUDIT_INSTRUCTIONS
    )
    request = v2.build_request(packet, prompt, protocol)
    assert request == {
        "model": "gpt-5.2", "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 4096, "reasoning_effort": "none",
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "blind_assessments_v2", "strict": True, "schema": v2.response_schema(packet),
        }},
    }
    assert all(arm not in prompt for arm in v2.FACTORIAL_ARMS)


def test_normalization_preserves_all_judgments_and_uncertainty():
    packet, mapping = _packet()
    structured = _valid(packet, mapping)
    baseline = packet["baseline_label"]
    for label, entry in structured["assessments"].items():
        if label == baseline:
            entry["factual_support"] = "uncertain"
            entry["answer_sufficiency"] = "uncertain"
            entry["unsupported_or_uncertain_claims"] = [{
                "text": "Alice wrote Alpha", "verdict": "uncertain", "source_ids": [],
                "reason": "Synthetic uncertainty retained as model judgment.",
            }]
    original = copy.deepcopy(structured)
    normalized = v2.validate_judgment(json.dumps(structured), packet, set(mapping["source_ids"]))
    assert normalized == {"assessments": [structured["assessments"][x] for x in "ABCDE"]}
    assert structured == original
    assert normalized == v2.v1.validate_judgment(
        json.dumps(normalized), packet, set(mapping["source_ids"]),
    )


@pytest.mark.parametrize("mutation", ["missing", "wrong_label", "identity", "old_list"])
def test_parser_does_not_silently_repair_gateway_schema_violations(mutation):
    packet, mapping = _packet()
    value = _valid(packet, mapping)
    if mutation == "missing":
        del value["assessments"]["E"]
    elif mutation == "wrong_label":
        value["assessments"]["A"]["label"] = "B"
    elif mutation == "identity":
        value["assessments"][packet["baseline_label"]][
            "preserves_baseline_supported_information"
        ] = "uncertain"
    else:
        value["assessments"] = list(value["assessments"].values())
    with pytest.raises(v2.AuditResponseError):
        v2.validate_judgment(json.dumps(value), packet, set(mapping["source_ids"]))


def test_retry_exact_request_regeneration_cache_resume_and_costs(tmp_path):
    packet, mapping = _packet()
    good = json.dumps(_valid(packet, mapping))
    calls = []
    client = _client(['{"assessments":{}}', good], calls)
    attachment = {"identity_sha256": "distinct-v2-test-identity"}
    protocol = v2.protocol_record()[0]
    saved = v2._judge_one(packet, mapping, attachment, protocol, tmp_path, client)
    assert saved["schema_attempt"] == 2
    assert saved["schema_version"] == 2 and saved["study"] == v2.RUN_STUDY
    assert saved["usage"]["observed_physical_usage"]["calls"] == 2
    assert len(calls) == 2
    assert calls[0]["response_format"] == calls[1]["response_format"]
    assert "v2_requires_assessment_keys_A_E" in calls[1]["messages"][0]["content"]
    assert v2._judge_one(packet, mapping, attachment, protocol, tmp_path, client) == saved
    assert len(calls) == 2
    assert len(list((tmp_path / "physical_traces").rglob("*.json"))) == 2
    raw = v2._checked_cached_judge_text(
        tmp_path, attachment, packet, "BLIND_AUDIT_V2/attempt_2",
        calls[1]["messages"][0]["content"], protocol,
    )
    assert raw == good
    tampered = copy.deepcopy(packet)
    tampered["baseline_label"] = "A" if packet["baseline_label"] != "A" else "B"
    with pytest.raises((FileNotFoundError, ValueError)):
        v2._checked_cached_judge_text(
            tmp_path, attachment, tampered, "BLIND_AUDIT_V2/attempt_2",
            calls[1]["messages"][0]["content"], protocol,
        )


def test_v1_checkpoint_is_never_accepted(tmp_path):
    packet, mapping = _packet()
    old = {"schema_version": 1, "status": "complete", "packet_id": packet["packet_id"]}
    v2.atomic_write_json(tmp_path / "judge_checkpoints" / f"{packet['packet_id']}.json", old)
    with pytest.raises(ValueError, match="pooling is prohibited"):
        v2._judge_one(packet, mapping, {"identity_sha256": "v2"},
                      v2.protocol_record()[0], tmp_path, None)


def test_attach_copies_all_original_packets_and_never_old_judgments(tmp_path, monkeypatch):
    data, run = fixtures._make_factorial_fixture(tmp_path)
    source, output = tmp_path / "v1", tmp_path / "v2"
    v2.v1.prepare(data, source)
    v2.v1.attach(data, run, source)
    (source / "judge_checkpoints").mkdir()
    (source / "judge_checkpoints" / "old.json").write_text("DO_NOT_READ")
    (source / "request_traces").mkdir()
    (source / "request_traces" / "old.json.gz").write_text("DO_NOT_READ")
    amendment = json.loads(v2.DEFAULT_PROTOCOL.read_text())
    amendment["source_artifacts"] = {
        name: v2.file_sha(source / name) for name in amendment["source_artifacts"]
    }
    protocol = tmp_path / "fixture_v2_protocol.json"
    protocol.write_text(json.dumps(amendment))
    original_open = Path.open

    def checked_open(path, *args, **kwargs):
        if (path.name in {"targets.jsonl", "scores.jsonl", "old.json", "old.json.gz"}):
            pytest.fail("V2 attempted to open a score, target, or old judgment")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "open", checked_open)
        attached = v2.attach(source, output, protocol)
        attachment, packets, mappings, _ = v2._load_attachment(output, protocol)
    assert attached["packet_count"] == 300 and len(packets) == len(mappings) == 300
    assert not (output / "judge_checkpoints").exists()
    assert not (output / "request_traces").exists()
    assert attachment["identity"]["protocol_sha256"] == amendment["source_protocol_sha256"]
    for name in ("sample.json", "blind_packets.jsonl", "private_mapping.jsonl"):
        assert (source / name).read_bytes() == (output / name).read_bytes()
    (output / "blind_packets.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="original frozen artifact"):
        v2._load_attachment(output, protocol)


def test_smoke_lock_precedes_bootstrap_and_requests(tmp_path, monkeypatch):
    gateway = _load("gateway_for_blind_v2_test", ROOT / "scripts/evimem_gateway_runtime.py")
    monkeypatch.setitem(__import__("sys").modules, "evimem_gateway_runtime", gateway)
    monkeypatch.setattr(gateway, "bootstrap", lambda: pytest.fail("Premature bootstrap"))
    monkeypatch.setattr(v2, "make_client", lambda *a, **kw: pytest.fail("Premature client"))
    with (tmp_path / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            v2.smoke(tmp_path, bootstrap_gateway=True)
    assert not (tmp_path / "smoke_manifest.json").exists()
