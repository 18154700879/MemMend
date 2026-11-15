"""Offline, fake-transport checks of the exact-request blind recovery boundary."""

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
SPEC = importlib.util.spec_from_file_location(
    "blind_schema_recovery", ROOT / "scripts/recover_evimem_blind_schema.py"
)
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)
FIXTURE_SPEC = importlib.util.spec_from_file_location(
    "blind_existing_fixtures", ROOT / "tests/test_evimem_edit_blind_audit.py"
)
fixtures = importlib.util.module_from_spec(FIXTURE_SPEC)
FIXTURE_SPEC.loader.exec_module(fixtures)
blind = recovery.blind
INVALID = '{"assessments":[]}'


def fake_client(responses, observed):
    queue = list(responses)

    def create(**request):
        observed.append(copy.deepcopy(request))
        value = queue.pop(0)
        if isinstance(value, BaseException):
            raise value
        return ChatCompletion.model_validate(
            {
                "id": f"offline-{len(observed)}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.2-2025-12-11",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": value},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "total_tokens": 130,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }
        )

    return SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def fixture(tmp_path, responses=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    data, run = fixtures._make_factorial_fixture(tmp_path)
    output = tmp_path / "audit"
    blind.prepare(data, output)
    blind.attach(data, run, output)
    (output / ".audit.lock").touch()
    common = recovery.common_context(output)
    packet_id = sorted(common["packets"])[0]
    packet, mapping = common["packets"][packet_id], common["mappings"][packet_id]
    observed = []
    base = fake_client([INVALID, INVALID] if responses is None else responses, observed)
    with pytest.raises(Exception):
        blind._judge_one(packet, mapping, common["attachment"], common["protocol"], output, base)
    return output, packet_id, packet, mapping, observed


@pytest.mark.parametrize("stage", ["first", "second"])
def test_initially_schema_valid_cache_without_checkpoint_is_ineligible(tmp_path, stage):
    data, run = fixtures._make_factorial_fixture(tmp_path)
    output = tmp_path / "audit"
    blind.prepare(data, output)
    blind.attach(data, run, output)
    (output / ".audit.lock").touch()
    common = recovery.common_context(output)
    packet_id = sorted(common["packets"])[0]
    packet, mapping = common["packets"][packet_id], common["mappings"][packet_id]
    valid = json.dumps(fixtures._judgment(packet, mapping))
    responses = [valid] if stage == "first" else [INVALID, valid]
    blind._judge_one(
        packet,
        mapping,
        common["attachment"],
        common["protocol"],
        output,
        fake_client(responses, []),
    )
    (output / "judge_checkpoints" / f"{packet_id}.json").unlink()
    with pytest.raises(ValueError):
        recovery.recover(
            output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Retried valid")
        )
    assert not (output / "blind_schema_recovery_v1").exists()


def factory(responses, observed):
    def make(ctx):
        base = fake_client(responses, observed)

        def invoke(request, metadata):
            client = blind.bound_client(
                base,
                ctx["output"],
                ctx["run_sha"],
                metadata["case_id"],
                metadata["stage"],
                "gpt-5.2",
                "none",
                4096,
                response_model="gpt-5.2-2025-12-11",
            )
            return client.chat.completions.create(**request)

        return invoke

    return make


def snapshot(path):
    return {
        str(item.relative_to(path)): item.read_bytes() for item in path.rglob("*") if item.is_file()
    }


def test_inspection_is_read_only_and_excludes_transport_pending(tmp_path, monkeypatch):
    output, packet_id, _, _, _ = fixture(tmp_path)
    before = snapshot(output)
    original = Path.open

    def no_gold(path, *args, **kwargs):
        assert path.name not in {"targets.jsonl", "scores.jsonl"}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_gold)
    result = recovery.inspect(output)
    assert [row["packet_id"] for row in result["eligible"]] == [packet_id]
    assert result["max_additional_physical_attempts"] == 5
    assert result["excluded"] == {"attempt_1_transport_pending": 299}
    assert snapshot(output) == before


@pytest.mark.parametrize("name", [".audit.lock", ".blind_schema_recovery.lock"])
def test_both_locks_block_before_credentials_or_archive(tmp_path, name):
    output, packet_id, _, _, _ = fixture(tmp_path)
    (output / name).touch()
    before = snapshot(output)
    with (output / name).open("r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(recovery.RecoveryError, match="audit_is_active"):
            recovery.recover(
                output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Client made")
            )
    assert snapshot(output) == before


def test_first_valid_result_preserved_normal_resume_still_schema_attempt_two(tmp_path):
    output, packet_id, packet, mapping, observed = fixture(tmp_path)
    ctx = recovery.packet_context(recovery.common_context(output), packet_id)
    before = snapshot(output / "physical_traces")
    original_cache, original_logical = (
        ctx["cache_path"].read_bytes(),
        ctx["logical_path"].read_bytes(),
    )
    valid = json.dumps(fixtures._judgment(packet, mapping))
    result = recovery.recover(
        output, packet_id, invoke_factory=factory([INVALID, valid, INVALID], observed)
    )
    assert result["status"] == "recovered" and result["additional_physical_attempts"] == 2
    assert len(observed) == 4
    assert observed[1] == observed[2] == observed[3]  # Original attempt_2 kwargs never change.
    assert not (output / "judge_checkpoints" / f"{packet_id}.json").exists()
    for name, data in before.items():
        assert (output / "physical_traces" / name).read_bytes() == data
    plan = json.loads((ctx["recovery"] / "plan.json").read_text())
    archive = ctx["recovery"] / "archives" / plan["initial_source_physical_attempt_id"]
    assert (archive / "request.json.gz").read_bytes() == original_cache
    assert (archive / "logical.json").read_bytes() == original_logical
    replay = recovery.recover(
        output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Reissued valid recovery")
    )
    assert replay["status"] == "recovered"
    saved = blind._judge_one(packet, mapping, ctx["attachment"], ctx["protocol"], output, None)
    assert saved["schema_attempt"] == 2 and saved["status"] == "complete"
    assert saved["usage"]["observed_physical_usage"]["calls"] == 4
    assert saved["usage"]["calls"] == 2


def test_five_invalid_additional_attempts_never_make_sixth(tmp_path):
    output, packet_id, _, _, observed = fixture(tmp_path)
    result = recovery.recover(output, packet_id, invoke_factory=factory([INVALID] * 5, observed))
    assert result["status"] == "exhausted" and result["additional_physical_attempts"] == 5
    assert len(observed) == 7
    again = recovery.recover(
        output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Sixth retry")
    )
    assert again["status"] == "exhausted" and len(observed) == 7


def test_transport_errors_consume_five_and_restore_original_invalid_fence(tmp_path):
    output, packet_id, _, _, observed = fixture(tmp_path)
    ctx = recovery.packet_context(recovery.common_context(output), packet_id)
    original = ctx["cache_path"].read_bytes()
    result = recovery.recover(
        output, packet_id, invoke_factory=factory([RuntimeError("offline failure")] * 5, observed)
    )
    assert result["status"] == "exhausted" and result["additional_physical_attempts"] == 5
    assert len(observed) == 7
    assert result["usage"]["input_tokens"] is None and not result["usage"]["usage_complete"]
    assert ctx["cache_path"].read_bytes() == original
    assert (ctx["recovery"] / "terminal_cache_fence.json").exists()


def test_unknown_physical_accounting_blocks_further_attempts(tmp_path):
    output, packet_id, _, _, _ = fixture(tmp_path)
    ctx = recovery.packet_context(recovery.common_context(output), packet_id)
    original = ctx["cache_path"].read_bytes()
    result = recovery.recover(output, packet_id, invoke_factory=lambda _ctx: lambda *_: None)
    assert result["status"] == "blocked_unknown_physical_accounting"
    assert result["additional_physical_attempts"] is None and result["usage"]["calls"] is None
    assert ctx["cache_path"].read_bytes() == original
    repeated = recovery.recover(
        output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Retried")
    )
    assert repeated["status"] == result["status"]


def test_checkpoint_and_transport_only_failures_not_eligible(tmp_path):
    output, packet_id, _, _, _ = fixture(tmp_path / "checkpoint")
    path = output / "judge_checkpoints" / f"{packet_id}.json"
    blind.atomic_write_json(path, {"status": "complete"})
    with pytest.raises(recovery.RecoveryError, match="completed_packet"):
        recovery.recover(output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Client made"))
    output, packet_id, _, _, _ = fixture(tmp_path / "transport", [INVALID, RuntimeError("offline")])
    assert not recovery.inspect(output)["eligible"]
    with pytest.raises(FileNotFoundError):
        recovery.recover(output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Client made"))


def test_factory_failure_never_removes_cache(tmp_path):
    output, packet_id, _, _, _ = fixture(tmp_path)
    ctx = recovery.packet_context(recovery.common_context(output), packet_id)
    original = ctx["cache_path"].read_bytes()

    def fail(_ctx):
        raise RuntimeError("offline bootstrap failure")

    with pytest.raises(RuntimeError, match="bootstrap failure"):
        recovery.recover(output, packet_id, invoke_factory=fail)
    assert ctx["cache_path"].read_bytes() == original
    assert not list((ctx["recovery"] / "attempts").glob("*.intent.json"))


def test_original_attempt_one_and_physical_bytes_are_bound(tmp_path):
    output, packet_id, _, _, observed = fixture(tmp_path)
    recovery.recover(output, packet_id, invoke_factory=factory([INVALID] * 5, observed))
    ctx = recovery.packet_context(recovery.common_context(output), packet_id)
    original_path = output / ctx["first_attempt"]["original_paths"]["physical"]
    original_path.write_bytes(original_path.read_bytes() + b"\n")
    with pytest.raises((recovery.RecoveryError, ValueError)):
        recovery.recover(
            output, packet_id, invoke_factory=lambda _ctx: pytest.fail("Retried changed evidence")
        )
