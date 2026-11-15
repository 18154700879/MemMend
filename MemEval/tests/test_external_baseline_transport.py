import gzip
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agents_memory import external_baseline_transport as transport

MESSAGES = [{"role": "user", "content": "What is the answer?"}]


def completion(content="answer", *, model="gpt-5.6-sol-2026-07-09", finish="stop"):
    return {
        "id": "chatcmpl-offline", "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                  "completion_tokens_details": {"reasoning_tokens": 5}},
    }


def embedding(count=2):
    return {"object": "list", "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": i, "embedding": [i + 0.5] * 1536}
                     for i in range(count)],
            "usage": {"prompt_tokens": 10, "total_tokens": 10}}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


@pytest.fixture
def clock(monkeypatch):
    value = Clock()
    monkeypatch.setattr(transport, "time", value)
    return value


def gateway(monkeypatch, tmp_path, clock, replies, *, protocol=None, hooked=False):
    calls = []

    def make(role, model, requests_per_minute):
        assert requests_per_minute == 100
        hooks = {"request": [lambda request: clock.sleep(0.2)]} if hooked else None

        def create(kind, **kwargs):
            if hooks is not None:
                for hook in hooks["request"]:
                    hook(None)
            calls.append({"role": role, "kind": kind, "time": clock.now,
                          "request": deepcopy(kwargs)})
            value = replies.pop(0)
            if isinstance(value, Exception):
                raise value
            return deepcopy(value)

        client = SimpleNamespace(
            max_retries=0,
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda **kwargs: create("completion", **kwargs))),
            embeddings=SimpleNamespace(create=lambda **kwargs: create("embedding", **kwargs)),
        )
        if hooks is not None:
            client._client = SimpleNamespace(event_hooks=hooks)
        return client

    monkeypatch.setattr(transport, "make_client", make)
    return transport.SharedGateway(tmp_path, protocol or {}), calls


def answer(scoped, request_id="request-one", **kwargs):
    return scoped.complete(MESSAGES, stage="answer", request_id=request_id, **kwargs)


def all_saved(directory):
    records = []
    for path in directory.rglob("*.json"):
        records.append(json.loads(path.read_text()))
    for path in directory.rglob("*.json.gz"):
        with gzip.open(path, "rt") as handle:
            records.append(json.load(handle))
    return records


def test_cache_resume_request_ids_and_quarantine(monkeypatch, tmp_path, clock):
    shared, calls = gateway(monkeypatch, tmp_path, clock, [
        completion("method-invalid"), completion("native-retry"), completion("repaired")])
    scoped = shared.scoped("mem0", "conversation")
    assert answer(scoped) == "method-invalid"
    resumed = transport.SharedGateway(tmp_path, {}).scoped("mem0", "conversation")
    assert answer(resumed) == "method-invalid"
    assert answer(scoped, "request-two") == "native-retry"
    invalidation, = scoped.invalidate(["request-one"])
    assert invalidation["old_generation"] == 0
    assert invalidation["new_generation"] == 1
    assert list(tmp_path.rglob("quarantine/generation_0000_*/*.json.gz"))
    assert answer(scoped) == "repaired"
    assert len(calls) == 3
    summary = shared.usage_summary()
    assert summary["physical"]["calls"] == 3
    assert summary["physical"]["input_tokens"] == 300
    assert summary["logical_invocations"]["calls"] == 4
    assert summary["logical_unique_successes"]["calls"] == 2
    assert summary["logical_invalidated_successes"]["calls"] == 1
    assert summary["cache_hits"] == 1
    assert shared.usage_summary(request_ids=["request-two"])["physical"]["calls"] == 1


def test_transient_retries_are_four_total_and_errors_are_sanitized(monkeypatch, tmp_path, clock):
    failures = [ConnectionError("Authorization: Bearer secret") for _ in range(4)]
    shared, calls = gateway(monkeypatch, tmp_path, clock, failures)
    with pytest.raises(transport.ExternalGatewayError) as caught:
        answer(shared.scoped("mem0", "conversation"))
    assert caught.value.retryable
    assert caught.value.request_id == "request-one"
    assert len(calls) == 4
    assert "secret" not in str(caught.value)
    assert "secret" not in json.dumps(all_saved(tmp_path))
    summary = shared.usage_summary()
    assert summary["physical"]["errors"] == 4
    assert summary["physical"]["calls_with_unknown_usage"] == 4
    assert summary["logical_invocations"]["errors"] == 1
    assert len(list(tmp_path.rglob("failed_attempts/*.json.gz"))) == 4


def test_retry_recovers_and_counts_unknown_failure_cost(monkeypatch, tmp_path, clock):
    error = RuntimeError("private body")
    error.status_code = 429
    shared, calls = gateway(monkeypatch, tmp_path, clock, [error, completion()])
    assert answer(shared.scoped("mem0", "conversation")) == "answer"
    summary = shared.usage_summary()
    assert len(calls) == 2
    assert summary["physical"]["calls"] == 2
    assert summary["physical"]["input_tokens"] == 100
    assert summary["physical"]["calls_with_unknown_usage"] == 1
    assert not summary["physical"]["usage_complete"]
    assert summary["physical"]["elapsed_seconds"] >= 0.1 - 1e-9
    assert summary["physical"]["global_pacing_seconds"] >= 0.1 - 1e-9


@pytest.mark.parametrize("bad", [
    completion(model="gpt-5.6-sol"), completion(model="gpt-5.6-sol-2026-09-17"),
    completion(finish="length"), completion(content=""), completion(content=None),
    {**completion(), "choices": []},
])
def test_bad_success_envelopes_are_not_retried_or_cached(monkeypatch, tmp_path, clock, bad):
    shared, calls = gateway(monkeypatch, tmp_path, clock, [bad, completion()])
    scoped = shared.scoped("mem0", "conversation")
    with pytest.raises(transport.ExternalGatewayError):
        answer(scoped)
    assert len(calls) == 1
    assert not list(tmp_path.rglob("generation_*/*.json.gz"))
    assert answer(scoped) == "answer"
    assert shared.usage_summary()["physical"]["calls"] == 2


@pytest.mark.parametrize("failure", [ValueError("secret"), RuntimeError("secret")])
def test_nontransport_errors_do_not_retry(monkeypatch, tmp_path, clock, failure):
    shared, calls = gateway(monkeypatch, tmp_path, clock, [failure])
    with pytest.raises(transport.ExternalGatewayError):
        answer(shared.scoped("mem0", "conversation"))
    assert len(calls) == 1


def test_embedding_index_order_and_usage(monkeypatch, tmp_path, clock):
    response = embedding()
    response["data"].reverse()
    shared, calls = gateway(monkeypatch, tmp_path, clock, [response])
    scoped = shared.scoped("mem0", "conversation")
    vectors = scoped.embed(["one", "two"], stage="ingestion", request_id="embedding")
    assert vectors[0] == [0.5] * 1536
    assert vectors[1] == [1.5] * 1536
    assert calls[0]["request"]["dimensions"] == 1536
    assert calls[0]["request"]["encoding_format"] == "float"
    assert shared.usage_summary()["physical"]["input_tokens"] == 10
    assert shared.usage_summary()["physical"]["usage_complete"]


@pytest.mark.parametrize("kind", ["short", "duplicate", "missing", "bool_index", "bool",
                                 "string", "infinite", "nan", "wrong_model"])
def test_malformed_embeddings_fail_without_cache(monkeypatch, tmp_path, clock, kind):
    response = embedding()
    if kind == "short":
        response["data"][0]["embedding"].pop()
    elif kind == "duplicate":
        response["data"][1]["index"] = 0
    elif kind == "missing":
        response["data"].pop()
    elif kind == "bool_index":
        response["data"][0]["index"] = False
    elif kind == "wrong_model":
        response["model"] = "text-embedding-3-large"
    else:
        response["data"][0]["embedding"][0] = {
            "bool": True, "string": "1", "infinite": float("inf"), "nan": float("nan"),
        }[kind]
    shared, calls = gateway(monkeypatch, tmp_path, clock, [response])
    with pytest.raises(transport.ExternalGatewayError):
        shared.scoped("mem0", "conversation").embed(
            ["one", "two"], stage="ingestion", request_id="embedding")
    assert len(calls) == 1
    assert not list(tmp_path.rglob("generation_*/*.json.gz"))


@pytest.mark.parametrize("hooked", [False, True])
def test_all_roles_embeddings_and_retries_share_pacer(monkeypatch, tmp_path, clock, hooked):
    replies = [completion(), embedding(1), ConnectionError("private"),
               completion(model="gpt-5.2-2025-12-11"), completion()]
    shared, calls = gateway(monkeypatch, tmp_path, clock, replies, hooked=hooked)
    scoped = shared.scoped("mem0", "conversation")
    answer(scoped)
    scoped.embed(["one"], stage="ingestion", request_id="embedding")
    judge = shared.bound_client("case", "judge", role="evaluator")
    judge.chat.completions.create(model="gpt-5.2", messages=MESSAGES)
    other = transport.SharedGateway(tmp_path, {}).scoped("simplemem", "conversation")
    answer(other)
    assert len(calls) == 5
    assert all(second["time"] - first["time"] >= 0.6 - 1e-9
               for first, second in zip(calls, calls[1:]))
    assert calls[2]["request"]["reasoning_effort"] == "none"
    assert calls[2]["request"]["max_completion_tokens"] == 512
    assert shared.usage_summary(case_id="case")["physical"]["calls"] == 2


def test_bound_client_freezes_parameters_and_resumes(monkeypatch, tmp_path, clock):
    shared, calls = gateway(monkeypatch, tmp_path, clock, [completion()])
    scoped = shared.scoped("mem0", "conversation")
    for _ in range(2):
        client = scoped.bound_client("case", "edit")
        result = client.chat.completions.create(
            model="gpt-5.6-sol", messages=MESSAGES, max_tokens=17,
            temperature=0.9, reasoning_effort="high")
        assert result.choices[0].message.content == "answer"
        assert client.request_ids == ["bound/case/edit/call_0001"]
        assert client.last_request_id == client.request_ids[-1]
    assert len(calls) == 1
    request = calls[0]["request"]
    assert request["max_completion_tokens"] == 2400
    assert request["reasoning_effort"] == "low"
    assert "temperature" not in request and "max_tokens" not in request
    assert shared.usage_summary(case_id="case", stage_prefix="edit")["cache_hits"] == 1
    client.invalidate([client.last_request_id])
    assert shared.usage_summary()["logical_unique_successes"]["calls"] == 0


def test_shared_request_is_called_once_across_threads(monkeypatch, tmp_path, clock):
    shared, calls = gateway(monkeypatch, tmp_path, clock, [completion()])
    barrier = threading.Barrier(4)

    def execute(_):
        barrier.wait(timeout=5)
        return answer(shared.scoped("mem0", "conversation"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(execute, range(4))) == ["answer"] * 4
    assert len(calls) == 1
    assert shared.usage_summary()["cache_hits"] == 3


def test_scope_isolation_and_unscoped_invalidation_ambiguity(monkeypatch, tmp_path, clock):
    shared, calls = gateway(monkeypatch, tmp_path, clock, [completion(), completion()])
    answer(shared.scoped("mem0", "conversation"))
    answer(shared.scoped("simplemem", "conversation"))
    assert len(calls) == 2
    with pytest.raises(transport.ExternalGatewayError, match="exactly one"):
        shared.invalidate(["request-one"])
    shared.scoped("mem0", "conversation").invalidate(["request-one"])
    assert shared.usage_summary(system="mem0")["logical_unique_successes"]["calls"] == 0
    assert shared.usage_summary(system="simplemem")["logical_unique_successes"]["calls"] == 1


def test_cache_integrity_fails_closed(monkeypatch, tmp_path, clock):
    shared, calls = gateway(monkeypatch, tmp_path, clock, [completion()])
    scoped = shared.scoped("mem0", "conversation")
    answer(scoped)
    path, = tmp_path.rglob("generation_*/*.json.gz")
    with gzip.open(path, "rt") as handle:
        cached = json.load(handle)
    cached["response"]["choices"][0]["message"]["content"] = "tampered"
    with gzip.open(path, "wt") as handle:
        json.dump(cached, handle)
    with pytest.raises(transport.ExternalGatewayError, match="integrity"):
        answer(scoped)
    assert len(calls) == 1


def test_protocol_caps_private_fields_and_unknown_usage(monkeypatch, tmp_path, clock):
    malformed_usage = completion()
    malformed_usage["usage"]["completion_tokens_details"] = "not-a-dict"
    shared, calls = gateway(monkeypatch, tmp_path, clock, [malformed_usage])
    scoped = shared.scoped("mem0", "conversation")
    for cap in (0, 1000, 8193):
        with pytest.raises(ValueError):
            answer(scoped, max_output_tokens=cap)
    with pytest.raises(ValueError, match="private"):
        scoped.bound_client("case", "answer").chat.completions.create(
            messages=MESSAGES, extra_headers={"Authorization": "secret"})
    with pytest.raises(ValueError, match="fixed"):
        transport.SharedGateway(tmp_path / "wrong", {"reasoning_effort": "high"})
    with pytest.raises(transport.ExternalGatewayError):
        answer(scoped)
    assert len(calls) == 1
    summary = shared.usage_summary()["physical"]
    assert summary["input_tokens"] == 100
    assert summary["reasoning_tokens"] == 0
    assert summary["calls_with_unknown_usage"] == 1


def test_real_sdk_http_hooks_and_private_response_sanitization(monkeypatch, tmp_path, clock):
    dispatches = []

    def handle(request):
        dispatches.append(clock.now)
        payload = completion()
        payload["api_key"] = "must-not-persist"
        return httpx.Response(200, json=payload)

    http = httpx.Client(transport=httpx.MockTransport(handle),
                        event_hooks={"request": [lambda request: clock.sleep(0.1)]})
    client = OpenAI(api_key="offline-placeholder", base_url="http://offline.invalid/v1",
                    max_retries=0, http_client=http)
    monkeypatch.setattr(transport, "make_client", lambda *args, **kwargs: client)
    shared = transport.SharedGateway(tmp_path, {})
    scoped = shared.scoped("mem0", "conversation")
    answer(scoped, "one")
    answer(scoped, "two")
    assert len(dispatches) == 2
    assert dispatches[1] - dispatches[0] >= 0.6 - 1e-9
    assert "must-not-persist" not in json.dumps(all_saved(tmp_path))
    shared.close()


def test_reported_judge_reasoning_is_preserved():
    assert transport._usage(completion(), "completion", "none")["reasoning_tokens"] == 5
