"""Temporary offline traces exercise recovery; no test contacts a model."""

from __future__ import annotations

import fcntl
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import recover_evimem_reader_schema as recovery  # noqa: E402

from agents_memory.evimem_validation_transport import bound_client  # noqa: E402


def fake_client(responses, observed):
    def create(**request):
        observed.append(request)
        payload = responses.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return ChatCompletion.model_validate(
            {
                "id": f"offline-{len(observed)}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.6-sol-2026-07-09",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": payload},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "total_tokens": 14,
                    "completion_tokens_details": {"reasoning_tokens": 1},
                },
            }
        )

    return SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(tmp_path, initial='{"answer":null}'):
    campaign, data = tmp_path / "campaign", tmp_path / "data"
    output, runtime = campaign / "evaluation", campaign / "runtime"
    output.mkdir(parents=True)
    data.mkdir()
    runtime.mkdir()
    (campaign / ".supervisor.lock").touch()
    (output / ".run.lock").touch()
    (data / "inputs.jsonl").write_text('{"case_id":"offline_case"}\n')
    input_sha = recovery.file_sha(data / "inputs.jsonl")
    write_json(data / "manifest.json", {"inputs_sha256": input_sha})
    protocol = {
        "study": "source_edit_factorial_v1",
        "reader_model": "gpt-5.6-sol",
        "reader_response_model": "gpt-5.6-sol-2026-07-09",
        "reasoning_effort": "low",
        "max_output_tokens": 2400,
    }
    write_json(runtime / "protocol.json", protocol)
    (runtime / "frozen.py").write_text("# immutable offline fixture\n")
    write_json(
        runtime / "source_hashes.json", {"frozen.py": recovery.file_sha(runtime / "frozen.py")}
    )
    identity = {"protocol": protocol, "inputs_sha256": input_sha}
    run_sha = recovery.digest(identity)
    write_json(output / "manifest.json", {"identity": identity, "identity_sha256": run_sha})
    write_json(
        campaign / "campaign.json",
        {
            "study": "source_edit_factorial_v1",
            "runtime": str(runtime),
            "protocol_sha256": recovery.file_sha(runtime / "protocol.json"),
            "jobs": [{"output": str(output), "data": str(data)}],
        },
    )
    observed = []
    base = fake_client([initial], observed)
    request = {
        "model": "gpt-5.6-sol",
        "messages": [{"role": "user", "content": "frozen prompt"}],
        "max_completion_tokens": 2400,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
    }
    client = bound_client(
        base,
        output,
        run_sha,
        "offline_case",
        "UPSTREAM_RSR/call_1",
        "gpt-5.6-sol",
        "low",
        2400,
        response_model="gpt-5.6-sol-2026-07-09",
    )
    client.chat.completions.create(**request)
    cache = next((output / "request_traces").glob("*.json.gz"))
    return campaign, output, cache.name.removesuffix(".json.gz"), request, observed


def factory(responses, observed):
    def make(ctx):
        base = fake_client(responses, observed)

        def invoke(request, metadata):
            client = bound_client(
                base,
                ctx["output"],
                ctx["run_sha"],
                metadata["case_id"],
                metadata["stage"],
                "gpt-5.6-sol",
                "low",
                2400,
                response_model="gpt-5.6-sol-2026-07-09",
            )
            return client.chat.completions.create(**request)

        return invoke

    return make


def snapshot(directory):
    return {str(path): path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def test_inspect_is_reference_free_read_only(tmp_path, monkeypatch):
    campaign, _, key, _, _ = fixture(tmp_path)
    before = snapshot(tmp_path)
    original = Path.open

    def guarded(path, *args, **kwargs):
        if path.name in {"targets.jsonl", "scores.jsonl"}:
            pytest.fail("Recovery consulted a reference or score")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    result = recovery.inspect(campaign, key)
    assert result["status"] == "schema_invalid_cached"
    assert result["invalid_reason"] == "json_answer_not_nonempty_string"
    assert result["physical_usage"]["input_tokens"] == 10
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("lock_name", ["supervisor", "run"])
def test_active_campaign_refuses_without_mutation_or_client(tmp_path, lock_name):
    campaign, output, key, _, _ = fixture(tmp_path)
    path = campaign / ".supervisor.lock" if lock_name == "supervisor" else output / ".run.lock"
    before = snapshot(tmp_path)
    with path.open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(recovery.RecoveryError, match="campaign_is_active"):
            recovery.recover(campaign, key, invoke_factory=lambda _ctx: pytest.fail("Client made"))
    assert snapshot(tmp_path) == before


def test_recovery_preserves_original_bytes_and_stops_at_valid_none(tmp_path):
    campaign, output, key, request, observed = fixture(tmp_path)
    cache = output / "request_traces" / f"{key}.json.gz"
    old_cache = cache.read_bytes()
    logical = next((output / "logical_traces").rglob("*.json"))
    old_logical = logical.read_bytes()
    physical = next((output / "physical_traces").rglob("*.json"))
    old_physical = physical.read_bytes()
    responses = ['{"answer":"None"}', '{"answer":"must not be requested"}']
    result = recovery.recover(campaign, key, invoke_factory=factory(responses, observed))
    assert result["status"] == "recovered" and result["additional_physical_attempts"] == 1
    assert responses == ['{"answer":"must not be requested"}']
    assert observed == [request, request]
    archive = campaign / "schema_recovery_v1" / key / "archives" / physical.stem
    assert (archive / "request.json.gz").read_bytes() == old_cache
    assert (archive / "logical.json").read_bytes() == old_logical
    assert physical.read_bytes() == old_physical
    assert logical.read_bytes() != old_logical and cache.read_bytes() != old_cache
    manifest = recovery.checked_record(archive / "manifest.json")
    assert manifest["classification"] == "schema_invalid_operational_attempt"
    assert manifest["transport_status"] == "complete"
    assert result["usage"]["calls"] == 2 and result["usage"]["input_tokens"] == 20
    replay = recovery.recover(campaign, key, invoke_factory=lambda _ctx: pytest.fail("Reissued"))
    assert replay["status"] == "recovered" and len(observed) == 2


def test_three_invalid_retries_exhaust_without_fourth_request(tmp_path):
    campaign, output, key, request, observed = fixture(tmp_path)
    responses = ['{"answer":null}'] * 3
    result = recovery.recover(campaign, key, invoke_factory=factory(responses, observed))
    assert result["status"] == "exhausted" and result["additional_physical_attempts"] == 3
    assert len(observed) == 4 and all(item == request for item in observed)
    root = campaign / "schema_recovery_v1" / key
    assert len(list((root / "attempts").glob("*.intent.json"))) == 3
    assert len(list((root / "archives").glob("*/manifest.json"))) == 3
    assert (output / "request_traces" / f"{key}.json.gz").exists()
    repeated = recovery.recover(
        campaign, key, invoke_factory=lambda _ctx: pytest.fail("Fourth retry")
    )
    assert repeated["status"] == "exhausted" and len(observed) == 4


def test_transport_errors_consume_limit_unknown_tokens_and_preserved_cache_fence(tmp_path):
    campaign, output, key, _, observed = fixture(tmp_path)
    cache = output / "request_traces" / f"{key}.json.gz"
    original_bytes = cache.read_bytes()
    result = recovery.recover(
        campaign, key, invoke_factory=factory([RuntimeError("offline failure")] * 3, observed)
    )
    assert result["status"] == "exhausted" and result["additional_physical_attempts"] == 3
    assert result["usage"]["calls"] == 4
    assert all(result["usage"][field] is None for field in recovery.COUNT_KEYS)
    assert result["usage"]["observed_partial_token_sums"]["input_tokens"] == 10
    assert cache.read_bytes() == original_bytes
    assert (campaign / "schema_recovery_v1" / key / "terminal_cache_fence.json").exists()


def test_unknown_physical_exposure_blocks_any_further_request(tmp_path):
    campaign, output, key, _, _ = fixture(tmp_path)
    called = []

    def make(_ctx):
        def invoke(_request, _metadata):
            called.append(1)
            raise RuntimeError("simulated interruption before durable accounting")

        return invoke

    result = recovery.recover(campaign, key, invoke_factory=make)
    assert result["status"] == "blocked_unknown_physical_accounting"
    assert len(called) == 1
    assert result["usage"]["unrecorded_attempt_usage_unknown"] is True
    assert result["usage"]["input_tokens"] is None
    assert result["usage"]["calls"] is None
    assert result["additional_physical_attempts"] is None
    assert result["observed_additional_physical_attempts"] == 0
    assert result["reserved_recovery_attempts"] == 1
    assert (output / "request_traces" / f"{key}.json.gz").exists()
    repeated = recovery.recover(
        campaign, key, invoke_factory=lambda _ctx: pytest.fail("Retried unknown")
    )
    assert repeated["status"] == result["status"]


def test_valid_answer_or_existing_checkpoint_never_eligible(tmp_path):
    campaign, _, key, _, _ = fixture(tmp_path / "valid", initial='{"answer":"None"}')
    with pytest.raises(recovery.RecoveryError, match="valid_answer_must_not_be_retried"):
        recovery.recover(campaign, key, invoke_factory=lambda _ctx: pytest.fail("Client made"))
    campaign, output, key, _, _ = fixture(tmp_path / "checkpoint")
    write_json(output / "upstream" / "offline_case.json", {"existing": True})
    with pytest.raises(recovery.RecoveryError, match="downstream_checkpoint"):
        recovery.recover(campaign, key, invoke_factory=lambda _ctx: pytest.fail("Client made"))


def test_client_factory_failure_preserves_live_invalid_cache(tmp_path):
    campaign, output, key, _, _ = fixture(tmp_path)
    cache = output / "request_traces" / f"{key}.json.gz"
    before = cache.read_bytes()

    def fail(_ctx):
        raise RuntimeError("offline factory failure")

    with pytest.raises(RuntimeError, match="factory failure"):
        recovery.recover(campaign, key, invoke_factory=fail)
    assert cache.read_bytes() == before
    assert not list((campaign / "schema_recovery_v1" / key).glob("attempts/*.intent.json"))
    assert len(list((output / "physical_traces").rglob("*.json"))) == 1


def test_intent_write_failure_preserves_live_invalid_cache(tmp_path, monkeypatch):
    campaign, output, key, _, observed = fixture(tmp_path)
    cache = output / "request_traces" / f"{key}.json.gz"
    before, original = cache.read_bytes(), recovery.write_once

    def fail(path, value):
        if path.name.endswith(".intent.json"):
            raise OSError("offline intent failure")
        return original(path, value)

    monkeypatch.setattr(recovery, "write_once", fail)
    with pytest.raises(OSError, match="intent failure"):
        recovery.recover(campaign, key, invoke_factory=factory(['{"answer":"valid"}'], observed))
    assert cache.read_bytes() == before
    assert len(observed) == 1


def test_archive_interruption_restores_fence_and_blocks_unaccounted_retry(tmp_path, monkeypatch):
    campaign, output, key, _, observed = fixture(tmp_path)
    cache = output / "request_traces" / f"{key}.json.gz"
    before, original = cache.read_bytes(), recovery.archive_invalid

    def fail(ctx, trace, plan_sha):
        original(ctx, trace, plan_sha)
        raise OSError("offline archive interruption")

    monkeypatch.setattr(recovery, "archive_invalid", fail)
    with pytest.raises(OSError, match="archive interruption"):
        recovery.recover(campaign, key, invoke_factory=factory(['{"answer":"valid"}'], observed))
    assert cache.read_bytes() == before
    assert len(observed) == 1
    result = recovery.recover(
        campaign, key, invoke_factory=lambda _ctx: pytest.fail("Retried unknown")
    )
    assert result["status"] == "blocked_unknown_physical_accounting"
    assert cache.read_bytes() == before


@pytest.mark.parametrize(
    "payload,valid,reason",
    [
        ('{"answer":null}', False, "json_answer_not_nonempty_string"),
        ('{"answer":[]}', False, "json_answer_not_nonempty_string"),
        ("[]", False, "json_not_object"),
        ("broken", False, "malformed_json"),
        ('{"answer":"Answer: "}', False, "empty_after_answer_prefix"),
        ('```json\n{"answer":"None"}\n```', True, None),
        ('{"answer":"A: Paris"}', True, None),
    ],
)
def test_eligibility_is_structural_only(payload, valid, reason):
    assert recovery.usable_answer({"choices": [{"message": {"content": payload}}]}) == (
        valid,
        reason,
    )
