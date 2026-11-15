import gzip
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash
from agents_memory.cross_model_transport import CrossModelTransportError, bind_request_client

MODEL = "gpt-5.6-sol"


def completion(*, model=MODEL, content='{"answer":"Paris"}', finish="stop", **extra):
    return ChatCompletion.model_validate({
        "id": "chatcmpl-offline-test", "object": "chat.completion", "created": 1,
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
        identity_sha="run-one", model=MODEL, reasoning_effort="low", max_output_tokens=16384,
    )
    options.update(overrides)
    return bind_request_client(client, **options)


def request(client, **overrides):
    options = dict(model=MODEL, messages=[{"role": "user", "content": "JSON answer?"}],
                   max_completion_tokens=500, temperature=0.1,
                   response_format={"type": "json_object"})
    options.update(overrides)
    return client.chat.completions.create(**options)


def records(directory):
    result = []
    for path in sorted(directory.rglob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            result.append(json.load(handle))
    return result


def test_effective_request_and_full_usage_are_saved(tmp_path):
    client, calls = fake_client([completion(model=MODEL + "-2026-09-17")])
    result = request(bind(client, tmp_path))
    assert result.choices[0].message.content == '{"answer":"Paris"}'
    saved, = records(tmp_path)
    assert saved["request"] == calls[0]
    assert saved["request"]["reasoning_effort"] == "low"
    assert saved["request"]["max_completion_tokens"] == 16384
    assert "temperature" not in saved["request"]
    assert saved["response"]["usage"]["total_tokens"] == 135
    assert saved["request_sha256"] == content_hash(["run-one", calls[0]])
    assert saved["response_sha256"] == content_hash(saved["response"])


def test_new_binding_replays_without_calling_and_preserves_original_response(tmp_path):
    client, calls = fake_client([completion()])
    first = request(bind(client, tmp_path))
    first.choices[0].message.content = "local decoder mutation"
    replay = request(bind(client, tmp_path))
    assert replay.choices[0].message.content == '{"answer":"Paris"}'
    assert len(calls) == len(records(tmp_path)) == 1


@pytest.mark.parametrize("change", [
    {"identity_sha": "new-run"},
    {"metadata": {"question_id": "q2", "stage": "RSR"}},
    {"metadata": {"question_id": "q1", "stage": "PG"}},
])
def test_identity_question_and_stage_never_share_generation(tmp_path, change):
    client, calls = fake_client([completion(), completion()])
    request(bind(client, tmp_path))
    request(bind(client, tmp_path, **change))
    assert len(calls) == len(records(tmp_path)) == 2


@pytest.mark.parametrize("bad", [
    completion(model="gpt-4.1-mini"),
    completion(model=MODEL + "-other"),
    completion(finish="length"),
    completion(content="", reasoning_content="Do not use internal reasoning as an answer"),
    completion(content=None),
])
def test_invalid_responses_record_error_then_allow_technical_retry(tmp_path, bad):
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


def test_wrong_request_model_and_private_options_fail_before_network(tmp_path):
    client, calls = fake_client([])
    proxy = bind(client, tmp_path)
    with pytest.raises(ValueError, match="bound model"):
        request(proxy, model="gpt-4.1-mini")
    with pytest.raises(ValueError, match="private"):
        request(proxy, extra_headers={"Authorization": "Bearer private-value"})
    assert not calls
    assert not list(tmp_path.rglob("*.json.gz"))


def test_private_metadata_response_fields_and_exception_body_not_written(tmp_path):
    reply = completion()
    reply.api_key = "private-value"
    client, _ = fake_client([RuntimeError("Authorization: Bearer private-value"), reply])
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


def test_judge_none_overrides_preserve_original_512_token_request(tmp_path):
    client, calls = fake_client([completion(model="gpt-5.2-2025-12-11")])
    proxy = bind(client, tmp_path, model="gpt-5.2", reasoning_effort=None,
                 max_output_tokens=None, metadata={"question_id": "q1", "stage": "Judge"})
    request(proxy, model="gpt-5.2", max_completion_tokens=512)
    assert calls[0]["max_completion_tokens"] == 512
    assert "reasoning_effort" not in calls[0]
    assert "temperature" not in calls[0]


def test_different_threads_and_bindings_share_one_physical_call(tmp_path):
    client, calls = fake_client([completion()])
    barrier = threading.Barrier(4)

    def run(_):
        proxy = bind(client, tmp_path)
        barrier.wait(timeout=5)
        return request(proxy).id

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(run, range(4)))) == 1
    assert len(calls) == len(records(tmp_path)) == 1


def test_tampered_cache_fails_without_silently_regenerating(tmp_path):
    client, calls = fake_client([completion()])
    proxy = bind(client, tmp_path)
    request(proxy)
    path, = tmp_path.glob("*.json.gz")
    saved, = records(tmp_path)
    saved["response"]["choices"][0]["message"]["content"] = "tampered"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(saved, handle)
    with pytest.raises(CrossModelTransportError, match="changed"):
        request(proxy)
    assert len(calls) == 1


@pytest.mark.parametrize("metadata", [{"stage": "PG"}, {"question_id": "q1"},
                                      {"question_id": "", "stage": "PG"}])
def test_required_metadata_is_validated(tmp_path, metadata):
    client, _ = fake_client([])
    with pytest.raises(ValueError, match="question_id and stage"):
        bind(client, tmp_path, metadata=metadata)
