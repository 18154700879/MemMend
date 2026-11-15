from types import SimpleNamespace

import pytest

from agents_memory.gateway import (
    CredentialPool,
    chat_completion_kwargs,
    get_credential_pool,
    normalize_openai_base_url,
    redact_credentials,
    response_message_text,
)
from agents_memory.openclaw import embed_texts


def test_physical_http_attempts_are_paced_across_clients(monkeypatch):
    import httpx
    from agents_memory import gateway
    now = [0.0]
    def sleep(seconds):
        now[0] += seconds
    monkeypatch.setattr(gateway, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setenv("PACER_TEST_KEYS", "first,second")
    monkeypatch.setattr(gateway, "_PACER_REGISTRY", {})
    attempts = []
    def respond(request):
        attempts.append(now[0])
        return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0,
            "model": "test-model", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
    real_client = httpx.Client
    monkeypatch.setattr(gateway, "httpx", SimpleNamespace(Request=httpx.Request, Timeout=httpx.Timeout,
        Client=lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw)))
    config = gateway.RoleConfig("reader", "test-model", "https://example.test/v1", "PACER_TEST_KEYS", "PACER_TEST_KEY", 20, 0, 2, 90)
    clients = [gateway.create_openai_client(config) for _ in range(2)]
    try:
        for client in clients * 2:
            client.chat.completions.create(model="test-model", messages=[])
        assert attempts == pytest.approx([0, 2/3, 4/3, 2])
        now[0] = 60
        clients[0].chat.completions.create(model="test-model", messages=[])
        clients[1].chat.completions.create(model="test-model", messages=[])
        assert attempts[-2:] == pytest.approx([60, 60 + 2/3])
    finally:
        for client in clients:
            client.close()


@pytest.mark.parametrize("rpm", [-1, float("nan"), float("inf"), 0])
def test_pacer_rejects_invalid_rates(rpm):
    from agents_memory.gateway import RequestPacer
    with pytest.raises(Exception, match="finite and positive"):
        RequestPacer(rpm)


def test_credential_pool_prefers_plural_and_rotates(monkeypatch):
    monkeypatch.setenv("TEST_KEYS", "first,second")
    monkeypatch.setenv("TEST_KEY", "ignored")
    pool = CredentialPool(keys_env="TEST_KEYS", single_env="TEST_KEY")
    assert pool.size == 2
    assert [pool.next(), pool.next(), pool.next()] == ["first", "second", "first"]


def test_cached_pool_refreshes_when_environment_changes(monkeypatch):
    monkeypatch.setenv("REFRESH_KEYS", "first")
    first = get_credential_pool(keys_env="REFRESH_KEYS", single_env="REFRESH_KEY")
    monkeypatch.setenv("REFRESH_KEYS", "second")
    second = get_credential_pool(keys_env="REFRESH_KEYS", single_env="REFRESH_KEY")
    assert second is not first
    assert second.next() == "second"


def test_base_url_normalization():
    assert (
        normalize_openai_base_url("https://example.test/v1/chat/completions?x=1")
        == "https://example.test/v1"
    )
    with pytest.raises(Exception):
        normalize_openai_base_url("https://secret@example.test/v1")


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_response_message_text_falls_back_to_reasoning(field):
    message = SimpleNamespace(content="", **{field: "reader answer"})
    assert response_message_text(message) == "reader answer"


def test_response_message_text_supports_string_content():
    message = SimpleNamespace(content=" reader answer ")
    assert response_message_text(message) == "reader answer"


def test_response_message_text_supports_content_parts():
    message = SimpleNamespace(
        content=[{"text": "first"}, SimpleNamespace(text="second")]
    )
    assert response_message_text(message) == "first\nsecond"


def test_gpt5_request_shape():
    request = chat_completion_kwargs(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": "test"}],
        max_output_tokens=20,
        json_mode=True,
        temperature=0.1,
    )
    assert request["max_completion_tokens"] == 20
    assert "max_tokens" not in request
    assert "temperature" not in request
    assert request["response_format"] == {"type": "json_object"}


def test_gateway_reader_request_shape():
    request = chat_completion_kwargs(
        model="userprofile_reader_3",
        messages=[{"role": "user", "content": "test"}],
        max_output_tokens=20,
        temperature=0.1,
    )
    assert request["max_tokens"] == 20
    assert request["temperature"] == 0.1
    assert "max_completion_tokens" not in request


def test_request_shape_can_omit_output_limit():
    request = chat_completion_kwargs(
        model="gpt-5.2",
        messages=[],
        max_output_tokens=None,
        json_mode=True,
        temperature=0.1,
    )
    assert "max_completion_tokens" not in request
    assert "max_tokens" not in request
    assert request["response_format"] == {"type": "json_object"}


def test_gpt5_judge_request_shape():
    request = chat_completion_kwargs(
        model="gpt-5.2",
        messages=[],
        max_output_tokens=512,
        json_mode=True,
        temperature=0.1,
    )
    assert request["max_completion_tokens"] == 512
    assert "temperature" not in request


def test_redaction_includes_uncached_role_keys(monkeypatch):
    monkeypatch.setenv("READER_API_KEY", "uncached-reader-secret")
    assert redact_credentials("failure uncached-reader-secret") == "failure [REDACTED]"


def test_redaction_includes_cached_keys(monkeypatch):
    monkeypatch.setenv("REDACT_KEYS", "visible-secret")
    CredentialPool(keys_env="REDACT_KEYS", single_env="REDACT_KEY")
    get_credential_pool(keys_env="REDACT_KEYS", single_env="REDACT_KEY")
    assert redact_credentials("failure visible-secret") == "failure [REDACTED]"


def test_embedding_response_is_reordered_and_validated():
    response = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.0, 1.0]),
            SimpleNamespace(index=0, embedding=[1.0, 0.0]),
        ]
    )
    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **kwargs: response)
    )
    assert embed_texts(["a", "b"], client=client) == [[1.0, 0.0], [0.0, 1.0]]


def test_embedding_respects_configured_batch_size(monkeypatch):
    batch_sizes = []

    def create(**kwargs):
        batch = kwargs["input"]
        batch_sizes.append(len(batch))
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=[1.0, float(index)])
                for index in range(len(batch))
            ]
        )

    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "2")
    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    embed_texts(["a", "b", "c"], client=client)
    assert batch_sizes == [2, 1]


def test_embedding_splits_batch_after_transport_limit(monkeypatch):
    batch_sizes = []

    def create(**kwargs):
        batch = kwargs["input"]
        batch_sizes.append(len(batch))
        if len(batch) > 1:
            raise RuntimeError(
                "RESOURCE_EXHAUSTED: gRPC message exceeds maximum size 4194304"
            )
        return SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])]
        )

    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "4")
    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    assert embed_texts(["a", "b", "c", "d"], client=client) == [
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
    ]
    assert batch_sizes == [4, 2, 1, 1, 2, 1, 1]


def test_embedding_retries_empty_json_response(monkeypatch):
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])]
        )

    monkeypatch.setenv("EMBEDDING_PARSE_RETRIES", "2")
    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    assert embed_texts(["a"], client=client) == [[1.0, 0.0]]
    assert calls == 2


def test_embedding_does_not_split_unrelated_errors(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "4")
    client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("timeout"))
        )
    )
    with pytest.raises(RuntimeError, match="timeout"):
        embed_texts(["a", "b"], client=client)


def test_embedding_rejects_invalid_indices():
    response = SimpleNamespace(
        data=[SimpleNamespace(index=1, embedding=[1.0, 0.0])]
    )
    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **kwargs: response)
    )
    with pytest.raises(ValueError, match="indices"):
        embed_texts(["a"], client=client)
