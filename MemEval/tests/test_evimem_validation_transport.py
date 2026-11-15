"""No-network tests of credentials, cache boundaries, and physical costs."""

import copy
import json
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory import evimem_validation_transport as transport
from agents_memory.checkpoint import content_hash
from agents_memory.cross_model_transport import CrossModelTransportError

MODEL = "gpt-5.1"
SNAPSHOT = "gpt-5.1-2025-11-13"


def response(model=SNAPSHOT, *, finish="stop", usage=True):
    value = {
        "id": "offline", "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": '{"answer":"Paris"}'}}],
    }
    if usage:
        value["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                          "completion_tokens_details": {"reasoning_tokens": 0}}
    return ChatCompletion.model_validate(value)


def fake_client(values):
    values, calls = list(values), []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if not values:
            pytest.fail("Unexpected physical request")
        value = values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    return SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    ), calls


def bind(base, output, **kwargs):
    defaults = {
        "identity_sha": "frozen-run", "case_id": "case-one", "stage": "budget_7/VAR/call_1",
        "model": MODEL, "reasoning_effort": "none", "max_output_tokens": 2400,
        "response_model": SNAPSHOT,
    }
    return transport.bound_client(base, output, **{**defaults, **kwargs})


def ask(client, **kwargs):
    return client.chat.completions.create(**{
        "model": MODEL, "messages": [{"role": "user", "content": "PRIVATE_SOURCE_TEXT"}],
        "max_tokens": 500, "temperature": 0.5,
        "response_format": {"type": "json_object"}, **kwargs,
    })


def clear_config(monkeypatch):
    for name in (
        "READER_API_KEYS", "READER_API_KEY", "READER_BASE_URL",
        "EVALUATOR_API_KEYS", "EVALUATOR_API_KEY", "EVALUATOR_BASE_URL",
        "OPENAI_API_KEYS", "OPENAI_API_KEY", "OPENAI_BASE_URL", "GATEWAY_BASE_URL",
        "OPENAI_TIMEOUT_SECONDS", "OPENAI_MAX_RETRIES",
    ):
        monkeypatch.delenv(name, raising=False)


def test_role_credentials_precede_global_fallback_without_network(monkeypatch):
    clear_config(monkeypatch)
    monkeypatch.setenv("READER_API_KEYS", "reader-one,reader-two")
    monkeypatch.setenv("OPENAI_API_KEY", "global-secret")
    monkeypatch.setenv("READER_BASE_URL", "https://reader.example/v1/chat/completions")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "8")
    configs = []
    monkeypatch.setattr(transport, "create_openai_client", lambda config: configs.append(config))
    transport.make_client("reader", MODEL)
    transport.make_client("judge", "gpt-5.2", requests_per_minute=20)
    reader, judge = configs
    assert reader.keys_env == "READER_API_KEYS" and reader.pool_size == 2
    assert reader.base_url == "https://reader.example/v1" and reader.max_retries == 0
    assert judge.keys_env == "OPENAI_API_KEYS" and judge.single_env == "OPENAI_API_KEY"
    assert judge.base_url == "https://api.openai.com/v1" and judge.requests_per_minute == 20


def test_missing_credentials_fails_without_creating_client(monkeypatch):
    clear_config(monkeypatch)
    monkeypatch.setattr(transport, "create_openai_client", lambda config: pytest.fail("No client"))
    with pytest.raises(transport.GatewayConfigurationError, match="Missing API credentials"):
        transport.make_client("reader", MODEL)


def test_cache_replay_restores_real_latency_without_new_physical_work(tmp_path, monkeypatch):
    base, calls = fake_client([response()])
    ticks = iter([20.0, 22.5])
    monkeypatch.setattr(transport.time, "monotonic", lambda: next(ticks))
    assert ask(bind(base, tmp_path)).model == SNAPSHOT
    assert ask(bind(base, tmp_path)).model == SNAPSHOT
    assert len(calls) == 1
    request = calls[0]
    assert request["reasoning_effort"] == "none" and request["max_completion_tokens"] == 2400
    assert "temperature" not in request and "max_tokens" not in request
    usage = transport.usage_for_stages(tmp_path, "case-one", ["budget_7/VAR"])
    assert usage["calls"] == 1 and usage["elapsed_seconds"] == 2.5
    assert usage["input_tokens"] == 10 and usage["usage_complete"] is True
    assert usage["failed_attempts"] == 0
    physical = transport.write_physical_usage(tmp_path)
    assert physical["calls"] == physical["successful_calls"] == 1
    assert physical["elapsed_seconds"] == 2.5
    assert json.loads((tmp_path / "physical_usage.json").read_text()) == physical


def test_physical_traces_never_contain_credentials_prompt_or_exception_text(tmp_path):
    secret = "secret-key-and-private-http-header"
    base, calls = fake_client([TimeoutError(secret), response()])
    client = bind(base, tmp_path)
    with pytest.raises(CrossModelTransportError):
        ask(client)
    ask(client)
    for path in (tmp_path / "physical_traces").rglob("*.json"):
        text = path.read_text()
        assert secret not in text and "PRIVATE_SOURCE_TEXT" not in text and "Paris" not in text
        assert '"request"' not in text and '"response"' not in text
    usage = transport.usage_for_stages(tmp_path, "case-one", ["budget_7/VAR"])
    assert usage["calls"] == 1 and usage["failed_attempts"] == 1
    assert usage["failed_attempt_usage"]["usage_complete"] is False
    assert usage["observed_physical_usage"]["calls"] == len(calls) == 2
    assert transport.summarize_physical_usage(tmp_path)["usage_complete"] is False


def test_response_snapshot_is_enforced_before_cache_success(tmp_path):
    base, _ = fake_client([response("gpt-5.1-2025-12-01"), response()])
    client = bind(base, tmp_path)
    with pytest.raises(CrossModelTransportError):
        ask(client)
    assert not list((tmp_path / "request_traces").glob("*.json.gz"))
    ask(client)
    totals = transport.summarize_physical_usage(tmp_path)
    assert totals["failed_calls"] == totals["successful_calls"] == 1
    assert totals["input_tokens"] == 20


@pytest.mark.parametrize("change", [
    {"case_id": "case-two"}, {"stage": "budget_7/VAR/call_2"},
    {"identity_sha": "new-run"}, {"max_output_tokens": 1200},
    {"response_model": None},
])
def test_cache_identity_includes_case_stage_protocol_and_snapshot(tmp_path, change):
    base, calls = fake_client([response(), response()])
    ask(bind(base, tmp_path))
    ask(bind(base, tmp_path, **change))
    assert len(calls) == 2


def test_stage_prefixes_do_not_merge_neighboring_arm_names_or_cases(tmp_path):
    base, _ = fake_client([response(), response(), response()])
    ask(bind(base, tmp_path))
    ask(bind(base, tmp_path, stage="budget_7/VAR_AR/call_1"))
    ask(bind(base, tmp_path, case_id="case-two"))
    assert transport.usage_for_stages(tmp_path, "case-one", ["budget_7/VAR"])["calls"] == 1
    assert transport.usage_for_stages(tmp_path, "case-one", ["budget_7"])["calls"] == 2
    assert transport.summarize_physical_usage(tmp_path)["calls"] == 3


def test_missing_usage_and_missing_original_latency_are_not_counted_as_known_zero(tmp_path):
    base, _ = fake_client([response(usage=False)])
    ask(bind(base, tmp_path))
    usage = transport.usage_for_stages(tmp_path, "case-one", ["budget_7/VAR"])
    assert usage["usage_complete"] is False and usage["calls"] == 1
    # Simulate a source-only cached-response copy with no physical accounting.
    for path in (tmp_path / "physical_traces").rglob("*.json"):
        path.unlink()
    ask(bind(base, tmp_path))
    usage = transport.usage_for_stages(tmp_path, "case-one", ["budget_7/VAR"])
    assert usage["calls"] == 1 and not usage["usage_complete"]
    assert usage["elapsed_seconds"] == 0 and usage["observed_physical_usage"]["calls"] == 0


def test_unknown_request_fields_are_rejected_before_calling(tmp_path):
    base, calls = fake_client([])
    with pytest.raises(ValueError, match="private"):
        ask(bind(base, tmp_path), extra_headers={"Authorization": "private-key"})
    assert not calls and not list(tmp_path.rglob("*.json"))


def test_tampered_accounting_trace_is_rejected(tmp_path):
    base, _ = fake_client([response()])
    ask(bind(base, tmp_path))
    path = next((tmp_path / "physical_traces").rglob("*.json"))
    value = json.loads(path.read_text())
    value["elapsed_seconds"] += 100
    assert value["record_sha256"] != content_hash(
        {k: v for k, v in value.items() if k != "record_sha256"}
    )
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="content changed"):
        transport.summarize_physical_usage(tmp_path)


def test_sdk_retries_are_rejected_to_preserve_physical_attempt_count(tmp_path):
    base, _ = fake_client([])
    base.max_retries = 2
    with pytest.raises(ValueError, match="max_retries=0"):
        bind(base, tmp_path)
