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
from agents_memory.gemini_cross_model_transport import (
    OBSERVED_RESPONSE_MODEL,
    REQUEST_MODEL,
    bind_request_client,
)


def completion(*, model=OBSERVED_RESPONSE_MODEL, content='{"answer":"Paris"}', finish="stop"):
    return ChatCompletion.model_validate({
        "id": "chatcmpl-offline-gemini-test", "object": "chat.completion", "created": 1,
        "model": model, "status": 0,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content}}],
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
    options = dict(directory=directory, metadata={"question_id": "q1", "stage": "RSR"},
                   identity_sha="gemini-run-one")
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


@pytest.mark.parametrize("temperature", [0, 0.1])
def test_sdk_wire_low_reasoning_preserves_stage_temperature_and_json(tmp_path, temperature):
    wire = []

    def receive(req):
        wire.append(json.loads(req.content))
        return httpx.Response(200, json=completion().model_dump(mode="json"))

    with OpenAI(
        api_key="offline-test-private-key", base_url="https://offline.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(receive)),
    ) as client:
        proxy = bind(client, tmp_path)
        first = request(proxy, temperature=temperature)
        first.choices[0].message.content = "local parser mutation"
        replay = request(bind(client, tmp_path), temperature=temperature)
    assert len(wire) == 1
    body, = wire
    assert body["model"] == REQUEST_MODEL
    assert body["reasoning_effort"] == "low"
    assert body["max_tokens"] == 16384
    assert body["temperature"] == temperature
    assert body["response_format"] == {"type": "json_object"}
    assert "max_completion_tokens" not in body
    assert "extra_body" not in body
    assert "thinking" not in body
    assert json.loads(replay.choices[0].message.content) == {"answer": "Paris"}
    saved, = records(tmp_path)
    assert saved["request"] == body
    assert saved["request_sha256"] == content_hash([
        "gemini-run-one", saved["model_contract"], body,
    ])
    assert saved["requested_model"] == REQUEST_MODEL
    assert saved["returned_model"] == OBSERVED_RESPONSE_MODEL
    assert saved["response"]["model"] == OBSERVED_RESPONSE_MODEL
    assert saved["response"]["status"] == 0
    assert saved["response"]["usage"]["total_tokens"] == 135
    assert "offline-test-private-key" not in json.dumps(saved)


@pytest.mark.parametrize("returned", [
    REQUEST_MODEL, REQUEST_MODEL + "-2026-09-17",
    OBSERVED_RESPONSE_MODEL, OBSERVED_RESPONSE_MODEL + "-2026-09-17",
])
def test_request_and_observed_aliases_are_preserved_as_returned_model(tmp_path, returned):
    client, _ = fake_client([completion(model=returned)])
    assert request(bind(client, tmp_path)).model == returned
    saved, = records(tmp_path)
    assert saved["request"]["model"] == REQUEST_MODEL
    assert saved["returned_model"] == returned
    assert saved["response"]["model"] == returned
    contract = saved["model_contract"]
    assert contract["allowed_response_models"] == [REQUEST_MODEL, OBSERVED_RESPONSE_MODEL]
    assert contract["observed_response_model"] == OBSERVED_RESPONSE_MODEL
    assert saved["model_contract_sha256"] == content_hash(contract)


@pytest.mark.parametrize("bad", [
    completion(model="gemini-3.8-pro"),
    completion(model="gemini-3.8-flash-preview"),
    completion(model="gemini-3.8-flash-2026-09-17-preview"),
    completion(model="google/gemini-3.8-pro"),
    completion(model="google/gemini-3.8-flash-preview"),
    completion(model="google/gemini-3.8-flash-2026-09-17-preview"),
    completion(model="gpt-5.6-sol"),
    completion(content=""),
    completion(content=None),
    completion(finish="length"),
    SimpleNamespace(model_dump=lambda **_: {"model": OBSERVED_RESPONSE_MODEL}),
])
def test_mismatch_empty_or_truncated_response_is_not_successfully_cached(tmp_path, bad):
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


@pytest.mark.parametrize("options", [
    {"model": "gemini-3.8-pro"},
    {"observed_response_model": "google/gemini-3.8-pro"},
    {"reasoning_effort": None},
    {"reasoning_effort": "high"},
    {"max_output_tokens": 16385},
    {"max_output_tokens": 0},
    {"max_output_tokens": True},
    {"metadata": {"question_id": "q1"}},
    {"identity_sha": ""},
])
def test_frozen_model_and_reasoning_contract_cannot_be_changed(tmp_path, options):
    client, calls = fake_client([])
    with pytest.raises(ValueError):
        bind(client, tmp_path, **options)
    assert not calls


@pytest.mark.parametrize("options", [
    {"extra_body": {"google": {"thinking_config": {"thinking_budget": 0}}}},
    {"extra_headers": {"Authorization": "private-value"}},
    {"model": "gemini-3.8-pro"},
    {"model": OBSERVED_RESPONSE_MODEL},
])
def test_unrecorded_fields_and_model_substitution_fail_before_network(tmp_path, options):
    client, calls = fake_client([])
    with pytest.raises(ValueError):
        request(bind(client, tmp_path), **options)
    assert not calls
    assert not list(tmp_path.rglob("*.json.gz"))


@pytest.mark.parametrize("change", [
    {"identity_sha": "other-run"},
    {"metadata": {"question_id": "q2", "stage": "RSR"}},
    {"metadata": {"question_id": "q1", "stage": "PG"}},
    {"max_output_tokens": 8192},
])
def test_run_question_stage_and_budget_have_separate_cache_identity(tmp_path, change):
    client, calls = fake_client([completion(), completion()])
    request(bind(client, tmp_path))
    request(bind(client, tmp_path, **change))
    assert len(calls) == len(records(tmp_path)) == 2


def test_replay_revalidates_model_even_if_payload_digest_is_recomputed(tmp_path):
    client, calls = fake_client([completion()])
    proxy = bind(client, tmp_path)
    request(proxy)
    path, = tmp_path.glob("*.json.gz")
    saved, = records(tmp_path)
    saved["response"]["model"] = "gemini-3.8-pro"
    saved["returned_model"] = "gemini-3.8-pro"
    saved["response_sha256"] = content_hash(saved["response"])
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(saved, handle)
    with pytest.raises(CrossModelTransportError, match="declared Gemini aliases"):
        request(proxy)
    assert len(calls) == 1


@pytest.mark.parametrize("field", ["returned_model", "model_contract", "request", "response"])
def test_tampered_cache_stops_without_regenerating(tmp_path, field):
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


@pytest.mark.parametrize("error_type", [RuntimeError, CrossModelTransportError])
def test_private_metadata_payload_and_exception_body_never_written(tmp_path, error_type):
    reply = completion()
    reply.api_key = "private-value"
    reply.response_headers = {"Authorization": "private-value"}
    client, _ = fake_client([error_type("Authorization: Bearer private-value"), reply])
    proxy = bind(client, tmp_path, metadata={
        "question_id": "q1", "stage": "RSR", "api_key": "private-value",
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
