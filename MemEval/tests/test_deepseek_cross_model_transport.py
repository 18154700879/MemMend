import gzip
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash
from agents_memory.cross_model_transport import CrossModelTransportError
from agents_memory.deepseek_cross_model_transport import (
    OBSERVED_RESPONSE_MODEL,
    REQUEST_MODEL,
    ROUTED_MODEL,
    bind_request_client,
)


def completion(*, model=OBSERVED_RESPONSE_MODEL, content='{"answer":"Paris"}',
               finish="stop", **extra):
    return ChatCompletion.model_validate({
        "id": "chatcmpl-offline-deepseek-test", "object": "chat.completion", "created": 1,
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content, **extra}}],
        "usage": {"prompt_tokens": 123, "completion_tokens": 12, "total_tokens": 135},
    })


def fake_client(values):
    calls = []

    def create(**kwargs):
        calls.append(deepcopy(kwargs))
        value = values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def bind(client, directory, **overrides):
    options = dict(
        directory=directory, metadata={"question_id": "q1", "stage": "RSR"},
        identity_sha="deepseek-run-one", model=REQUEST_MODEL, routed_model=ROUTED_MODEL,
        max_output_tokens=16384,
    )
    options.update(overrides)
    return bind_request_client(client, **options)


def request(client, **overrides):
    options = dict(model=REQUEST_MODEL, messages=[{"role": "user", "content": "JSON answer?"}],
                   max_completion_tokens=500, temperature=0,
                   response_format={"type": "json_object"})
    options.update(overrides)
    return client.chat.completions.create(**options)


def records(directory):
    result = []
    for path in sorted(directory.rglob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            result.append(json.load(handle))
    return result


@pytest.mark.parametrize("returned", [
    REQUEST_MODEL, REQUEST_MODEL + "-2026-09-17",
    ROUTED_MODEL, ROUTED_MODEL + "-2026-09-17",
    OBSERVED_RESPONSE_MODEL, OBSERVED_RESPONSE_MODEL + "-2026-09-17",
])
def test_declared_and_observed_aliases_are_accepted_and_audited(tmp_path, returned):
    client, calls = fake_client([completion(model=returned)])
    assert request(bind(client, tmp_path)).model == returned
    saved, = records(tmp_path)
    assert saved["requested_model"] == REQUEST_MODEL
    assert saved["declared_routed_model"] == ROUTED_MODEL
    assert saved["returned_model"] == returned
    contract = saved["model_contract"]
    assert contract["observed_response_model"] == OBSERVED_RESPONSE_MODEL
    assert contract["backend_checkpoint_verification"] == "user_declared_route_only"
    assert contract["allowed_response_models"] == [
        REQUEST_MODEL, ROUTED_MODEL, OBSERVED_RESPONSE_MODEL,
    ]
    assert saved["model_contract_sha256"] == content_hash(contract)
    assert saved["request_sha256"] == content_hash(["deepseek-run-one", contract, calls[0]])
    assert saved["response"]["usage"]["total_tokens"] == 135


def test_sdk_wire_body_disables_thinking_and_preserves_temperature(tmp_path):
    wire = []

    def receive(req):
        wire.append(json.loads(req.content))
        return httpx.Response(200, json=completion().model_dump(mode="json"))

    with OpenAI(
        api_key="offline-test-private-key", base_url="https://offline.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(receive)),
    ) as client:
        proxy = bind(client, tmp_path)
        request(proxy)
        request(proxy)
    assert len(wire) == 1
    body, = wire
    assert body["model"] == REQUEST_MODEL
    assert body["thinking"] == {"type": "disabled"}
    assert body["max_tokens"] == 16384
    assert body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert "max_completion_tokens" not in body
    assert "reasoning_effort" not in body
    assert "extra_body" not in body
    saved, = records(tmp_path)
    effective = deepcopy(saved["request"])
    effective.update(effective.pop("extra_body"))
    assert effective == body
    assert "offline-test-private-key" not in json.dumps(saved)


@pytest.mark.parametrize("bad", [
    completion(model="deepseek-v4.1-pro"),
    completion(model="deepseek-v4.2-flash"),
    completion(model=REQUEST_MODEL + "-other"),
    completion(model=OBSERVED_RESPONSE_MODEL + "-2026-09-17-preview"),
    completion(model="gpt-5.6-sol"),
    completion(finish="length"),
    completion(finish="content_filter"),
    completion(content="", reasoning_content="Hidden reasoning is not answer content"),
    completion(content=None),
    completion(content="   "),
    SimpleNamespace(model_dump=lambda **_: {"model": OBSERVED_RESPONSE_MODEL}),
])
def test_invalid_responses_never_become_successful_cache_entries(tmp_path, bad):
    client, calls = fake_client([bad, completion()])
    proxy = bind(client, tmp_path)
    with pytest.raises(CrossModelTransportError):
        request(proxy)
    assert not list(tmp_path.glob("*.json.gz"))
    error, = records(tmp_path)
    assert error["status"] == "error"
    request(proxy)
    assert len(calls) == 2
    assert len(list(tmp_path.glob("*.json.gz"))) == 1


@pytest.mark.parametrize("change", [
    {"identity_sha": "new-run"},
    {"metadata": {"question_id": "q2", "stage": "RSR"}},
    {"metadata": {"question_id": "q1", "stage": "VAR"}},
    {"max_output_tokens": 8192},
])
def test_changed_run_question_stage_or_generation_budget_cannot_reuse_cache(tmp_path, change):
    client, calls = fake_client([completion(), completion()])
    request(bind(client, tmp_path))
    request(bind(client, tmp_path, **change))
    assert len(calls) == len(records(tmp_path)) == 2


@pytest.mark.parametrize("overrides", [
    {"extra_body": {"thinking": {"type": "enabled"}}},
    {"extra_body": {"headers": {"Authorization": "Bearer private-value"}}},
    {"extra_headers": {"Authorization": "Bearer private-value"}},
    {"reasoning_effort": "low"},
    {"tools": [{"type": "function"}]},
    {"model": ROUTED_MODEL},
])
def test_unapproved_options_and_alias_substitution_fail_before_network(tmp_path, overrides):
    client, calls = fake_client([])
    with pytest.raises(ValueError):
        request(bind(client, tmp_path), **overrides)
    assert not calls
    assert not list(tmp_path.rglob("*.json.gz"))


@pytest.mark.parametrize("options", [
    {"model": "deepseek-v4.1-flash"},
    {"routed_model": "deepseek-v4.2-flash"},
    {"observed_response_model": "deepseek-anything"},
    {"max_output_tokens": 0},
    {"max_output_tokens": 16385},
    {"max_output_tokens": True},
    {"metadata": {"question_id": "q1"}},
])
def test_unapproved_contract_is_rejected(tmp_path, options):
    client, _ = fake_client([])
    with pytest.raises(ValueError):
        bind(client, tmp_path, **options)


def test_replay_restores_original_payload_after_local_parser_mutation(tmp_path):
    client, calls = fake_client([completion()])
    first = request(bind(client, tmp_path))
    first.choices[0].message.content = "local decoder mutation"
    replay = request(bind(client, tmp_path))
    assert replay.choices[0].message.content == '{"answer":"Paris"}'
    assert len(calls) == len(records(tmp_path)) == 1


@pytest.mark.parametrize("field", ["returned_model", "model_contract", "request", "response"])
def test_tampered_audit_records_stop_without_regenerating(tmp_path, field):
    client, calls = fake_client([completion()])
    proxy = bind(client, tmp_path)
    request(proxy)
    path, = tmp_path.glob("*.json.gz")
    saved, = records(tmp_path)
    saved[field] = "changed"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(saved, handle)
    with pytest.raises(CrossModelTransportError, match="changed"):
        request(proxy)
    assert len(calls) == 1


def test_replay_revalidates_model_even_if_payload_digest_is_recomputed(tmp_path):
    client, calls = fake_client([completion()])
    proxy = bind(client, tmp_path)
    request(proxy)
    path, = tmp_path.glob("*.json.gz")
    saved, = records(tmp_path)
    saved["response"]["model"] = "deepseek-other-model"
    saved["returned_model"] = "deepseek-other-model"
    saved["response_sha256"] = content_hash(saved["response"])
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(saved, handle)
    with pytest.raises(CrossModelTransportError, match="declared DeepSeek route"):
        request(proxy)
    assert len(calls) == 1


@pytest.mark.parametrize("error_type", [RuntimeError, CrossModelTransportError])
def test_private_fields_and_error_body_not_written(tmp_path, error_type):
    reply = completion()
    reply.api_key = "private-value"
    reply.response_headers = {"Authorization": "private-value"}
    reply.provider = {"access_token": "private-value", "public": 1}
    client, _ = fake_client([error_type("Authorization: Bearer private-value"), reply])
    proxy = bind(client, tmp_path, metadata={
        "question_id": "q1", "stage": "RSR", "api_key": "private-value",
        "nested": {"Authorization": "private-value", "public": 1},
    })
    with pytest.raises(CrossModelTransportError) as caught:
        request(proxy)
    assert "private-value" not in str(caught.value)
    request(proxy)
    serialized = json.dumps(records(tmp_path))
    assert "private-value" not in serialized
    assert "api_key" not in serialized
    assert "Authorization" not in serialized
    assert "response_headers" not in serialized


def test_concurrent_bindings_make_one_physical_request(tmp_path):
    client, calls = fake_client([completion()])
    barrier = threading.Barrier(4)

    def run(_):
        proxy = bind(client, tmp_path)
        barrier.wait(timeout=5)
        return request(proxy).id

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(run, range(4)))) == 1
    assert len(calls) == len(records(tmp_path)) == 1
