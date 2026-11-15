"""Real native SimpleMem components with an offline, injected gateway."""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("simplemem", reason="Run in the pinned .venv-external environment")

from agents_memory.external_simplemem_adapter import (  # noqa: E402
    LINEAGE_SEMANTICS,
    ExternalSimpleMemAdapter,
    SimpleMemAdapterError,
    SimpleMemAdapterSettings,
    _GatewayEmbedding,
)


class OfflineGateway:
    def __init__(self):
        self.completions = []
        self.embeddings = []
        self.lock = threading.Lock()
        self.invalid_ingestion = False
        self.empty_ingestion = False
        self.failed_planning = False
        self.failed_query_embeddings = False
        self.response_overrides = {}

    def complete(self, messages, **kwargs):
        with self.lock:
            self.completions.append({"messages": messages, **kwargs})
        stage = kwargs["stage"]
        system = messages[0]["content"]
        for key, response in self.response_overrides.items():
            if key == stage or key in system:
                return response
        if stage == "simplemem/ingest":
            if self.invalid_ingestion:
                return "not JSON"
            if self.empty_ingestion:
                return "[]"
            window = kwargs["request_id"].split("/window/")[1].split("/")[0][:10]
            return json.dumps(
                [
                    {
                        "lossless_restatement": f"Alice owns a blue car ({window}).",
                        "keywords": ["Alice", "car"],
                    }
                ]
            )
        if "information requirement analyst" in system:
            if self.failed_planning:
                raise OSError("offline simulated transport failure")
            return json.dumps(
                {
                    "question_type": "factual",
                    "key_entities": ["Alice"],
                    "required_info": [{"description": "Alice's car color"}],
                    "minimal_queries_needed": 1,
                }
            )
        if "query generation specialist" in system:
            return json.dumps({"queries": ["Alice car"], "reasoning": "Find the car color"})
        if "information completeness evaluator" in system:
            return json.dumps({"assessment": "complete", "coverage_percentage": 100})
        if stage == "simplemem/answer":
            return json.dumps({"answer": "blue"})
        raise AssertionError(f"Unexpected native stage: {stage}: {system}")

    def embed(self, texts, **kwargs):
        with self.lock:
            self.embeddings.append({"texts": texts, **kwargs})
        if self.failed_query_embeddings and kwargs["stage"] == "simplemem/retrieve/embedding":
            raise OSError("offline simulated embedding failure")
        # A deterministic miniature embedding is sufficient to exercise the
        # actual LanceDB storage/search and native planner, not model quality.
        return [[1.0, hashlib.sha256(text.encode()).digest()[0] / 255, 0.2] for text in texts]


def sources(count, prefix="D"):
    return [
        {
            "source_id": f"{prefix}:{i}",
            "speaker": "Alice",
            "content": f"My blue car was parked at place {i}.",
            "timestamp": None,
            "reference_answer": "NEVER_SEND_REFERENCE",
        }
        for i in range(count)
    ]


def adapter(tmp_path, gateway, name="conversation", *, settings=None):
    return ExternalSimpleMemAdapter(
        gateway,
        conversation_id=name,
        storage_dir=tmp_path,
        cache_identity={"reader": "offline-sol", "embedding": "offline-3d"},
        embedding_dimension=3,
        settings=settings,
    )


def test_missing_fts_dependency_fails_before_native_ingestion(tmp_path, monkeypatch):
    from agents_memory import external_simplemem_adapter as module

    def missing_lance(name):
        assert name == "lance"
        raise ModuleNotFoundError("offline missing pylance")

    monkeypatch.setattr(module, "import_module", missing_lance)
    gateway = OfflineGateway()
    with pytest.raises(SimpleMemAdapterError, match="pylance"):
        adapter(tmp_path, gateway)
    assert not gateway.completions and not gateway.embeddings
    assert not list(tmp_path.iterdir())


def test_native_pipeline_persists_and_separates_synthesized_evidence(tmp_path, monkeypatch):
    from simplemem.utils.embedding import EmbeddingModel
    from simplemem.utils.llm_client import LLMClient

    def forbidden_constructor(*args, **kwargs):
        raise AssertionError("An injected component must not construct its own model/client")

    monkeypatch.setattr(EmbeddingModel, "__init__", forbidden_constructor)
    monkeypatch.setattr(LLMClient, "__init__", forbidden_constructor)
    gateway = OfflineGateway()
    value = adapter(tmp_path, gateway)
    summary = value.prepare(sources(41))
    assert (summary["window_count"], summary["entry_count"]) == (2, 2)
    packet = value.answer("What color is Alice's car?", request_id="case/1")
    assert packet["answer"] == "blue"
    assert len(packet["native_evidence"]) == 2
    assert packet["lineage_semantics"] == LINEAGE_SEMANTICS
    assert all(
        row["source_type"] == "native_synthesized_memory" for row in packet["native_evidence"]
    )
    lineages = list(packet["coarse_original_window_lineage"].values())
    assert sorted(len(row["ingestion_window_source_ids"]) for row in lineages) == [1, 40]
    second = next(row for row in lineages if len(row["ingestion_window_source_ids"]) == 1)
    assert len(second["coarse_accessible_source_ids"]) == 41
    assert second["prior_memory_context_entry_ids"]
    assert len(packet["original_window_sources"]) == 41
    assert "NEVER_SEND_REFERENCE" not in json.dumps(gateway.completions)
    assert all(row["response_format"] is None for row in gateway.completions)
    assert {
        row["max_output_tokens"]
        for row in gateway.completions
        if row["stage"] == "simplemem/ingest"
    } == {8192}
    assert {
        row["max_output_tokens"]
        for row in gateway.completions
        if row["stage"] != "simplemem/ingest"
    } == {2400}
    assert any(row["stage"] == "simplemem/retrieve" for row in gateway.completions)

    recovered_gateway = OfflineGateway()
    recovered = adapter(tmp_path, recovered_gateway)
    assert recovered.prepare(sources(41))["reused_complete_build"] is True
    assert not recovered_gateway.completions and not recovered_gateway.embeddings
    assert recovered.lineage == value.lineage
    assert recovered.answer("What color is Alice's car?")["answer"] == "blue"


def test_parallel_native_windows_have_no_invented_previous_window_context(tmp_path):
    value = adapter(tmp_path, OfflineGateway())
    result = value.prepare(sources(81))
    assert (result["window_count"], result["entry_count"]) == (3, 3)
    assert sorted(len(row["ingestion_window_source_ids"]) for row in value.lineage.values()) == [
        1,
        40,
        40,
    ]
    assert all(not row["prior_memory_context_entry_ids"] for row in value.lineage.values())


def test_failed_parallel_ingestion_is_uncommitted_and_recoverable(tmp_path):
    gateway = OfflineGateway()
    gateway.invalid_ingestion = True
    value = adapter(tmp_path, gateway)
    with pytest.raises(SimpleMemAdapterError, match="failed or unaccounted") as failed:
        value.prepare(sources(81))
    assert set(failed.value.invalid_request_ids) == {
        row["request_id"] for row in gateway.completions
    }
    assert len(failed.value.invalid_request_ids) == 9
    assert not list(tmp_path.rglob("completed_build.json"))
    with pytest.raises(SimpleMemAdapterError, match="prepare must complete"):
        value.answer("What color is Alice's car?")
    gateway.invalid_ingestion = False
    assert value.prepare(sources(81))["entry_count"] == 3
    assert len(list(tmp_path.rglob("completed_build.json"))) == 1


def test_partial_entry_schema_failure_does_not_commit_partial_memory(tmp_path):
    gateway = OfflineGateway()
    gateway.response_overrides["simplemem/ingest"] = json.dumps(
        [{"lossless_restatement": "A valid first entry"}, {"keywords": ["missing restatement"]}]
    )
    value = adapter(tmp_path, gateway)
    with pytest.raises(SimpleMemAdapterError) as failed:
        value.prepare(sources(2))
    assert len(failed.value.invalid_request_ids) == 3
    assert not list(tmp_path.rglob("completed_build.json"))
    assert not value.lineage


def test_native_retry_can_recover_from_an_invalid_cached_response(tmp_path):
    gateway = OfflineGateway()
    original_complete = gateway.complete

    def invalid_first_response(messages, **kwargs):
        response = original_complete(messages, **kwargs)
        if kwargs["stage"] == "simplemem/ingest" and kwargs["request_id"].endswith("call_001"):
            return "not JSON"
        return response

    gateway.complete = invalid_first_response
    value = adapter(tmp_path, gateway)
    assert value.prepare(sources(2))["entry_count"] == 1
    assert value.answer("What color is Alice's car?")["answer"] == "blue"


def test_valid_empty_compression_is_distinct_from_failed_compression(tmp_path):
    gateway = OfflineGateway()
    gateway.empty_ingestion = True
    value = adapter(tmp_path, gateway)
    result = value.prepare(sources(2))
    assert result["entry_count"] == 0 and result["window_count"] == 1
    packet = value.answer("What color is Alice's car?")
    assert packet["answer"] == "No relevant information found"
    assert packet["native_evidence"] == []
    assert not any(row["stage"] == "simplemem/answer" for row in gateway.completions)


@pytest.mark.parametrize("failure", ["failed_planning", "failed_query_embeddings"])
def test_native_retrieval_fallback_cannot_hide_transport_failure(tmp_path, failure):
    gateway = OfflineGateway()
    value = adapter(tmp_path, gateway)
    value.prepare(sources(2))
    setattr(gateway, failure, True)
    with pytest.raises(SimpleMemAdapterError):
        value.answer("What color is Alice's car?")
    assert not any(row["stage"] == "simplemem/answer" for row in gateway.completions)


@pytest.mark.parametrize(
    ("response_type", "response"),
    [
        ("information requirement analyst", {"required_info": None}),
        ("query generation specialist", {"queries": "Alice car"}),
        ("query generation specialist", {}),
        ("information completeness evaluator", {"assessment": "nonsense"}),
        ("simplemem/answer", {}),
        ("simplemem/answer", {"answer": None}),
        ("simplemem/answer", {"answer": ""}),
    ],
)
def test_native_json_schema_fallback_is_an_unscored_failure(tmp_path, response_type, response):
    gateway = OfflineGateway()
    value = adapter(tmp_path, gateway)
    value.prepare(sources(2))
    gateway.response_overrides[response_type] = json.dumps(response)
    with pytest.raises(SimpleMemAdapterError) as failed:
        value.answer("What color is Alice's car?", request_id="schema-case")
    assert failed.value.invalid_request_ids
    assert all(key.startswith("schema-case/") for key in failed.value.invalid_request_ids)
    if response_type != "simplemem/answer":
        assert not any(row["stage"] == "simplemem/answer" for row in gateway.completions)


def test_two_conversations_use_independent_native_stores(tmp_path):
    gateway = OfflineGateway()

    def run(name):
        value = adapter(tmp_path, gateway, name)
        value.prepare(sources(2, name))
        return value.answer("What color is Alice's car?")

    with ThreadPoolExecutor(max_workers=2) as pool:
        packets = list(pool.map(run, ["left", "right"]))
    assert {row["source_id"].split(":")[0] for row in packets[0]["original_window_sources"]} == {
        "left"
    }
    assert {row["source_id"].split(":")[0] for row in packets[1]["original_window_sources"]} == {
        "right"
    }
    assert (
        packets[0]["native_evidence"][0]["source_id"]
        != packets[1]["native_evidence"][0]["source_id"]
    )


@pytest.mark.parametrize("count", [1, 16, 33])
def test_embedding_batches_preserve_order_and_single_query_behavior(count):
    gateway = OfflineGateway()
    embedding = _GatewayEmbedding(gateway, 3)
    embedding.request_prefix = "simplemem/new-build/build"
    texts = [f"memory {index}" for index in range(count)]

    result = embedding.encode_documents(texts)

    assert [len(call["texts"]) for call in gateway.embeddings] == [
        min(16, count - start) for start in range(0, count, 16)
    ]
    assert [text for call in gateway.embeddings for text in call["texts"]] == texts
    assert result.shape == (count, 3)
    for text, vector in zip(texts, result.tolist()):
        assert vector == pytest.approx(
            [1.0, hashlib.sha256(text.encode()).digest()[0] / 255, 0.2]
        )
    assert len({call["request_id"] for call in gateway.embeddings}) == len(gateway.embeddings)
    assert all(call["stage"] == "simplemem/ingest/embedding" for call in gateway.embeddings)
    assert all(
        call["request_id"].startswith("simplemem/new-build/build/embedding/")
        for call in gateway.embeddings
    )

    query = embedding.encode_single("query", is_query=True)
    assert query.shape == (3,)
    assert gateway.embeddings[-1]["texts"] == ["query"]
    assert gateway.embeddings[-1]["stage"] == "simplemem/retrieve/embedding"


@pytest.mark.parametrize("batch_size", [0, 17, True, 1.5])
def test_embedding_batch_setting_rejects_invalid_gateway_limits(batch_size):
    with pytest.raises(ValueError):
        SimpleMemAdapterSettings(embedding_batch_size=batch_size)


@pytest.mark.parametrize("failure", ["transport", "invalid_response"])
def test_later_embedding_chunk_failure_never_returns_a_partial_array(failure):
    gateway = OfflineGateway()
    original_embed = gateway.embed

    def fail_second_chunk(texts, **kwargs):
        vectors = original_embed(texts, **kwargs)
        if len(gateway.embeddings) == 2:
            if failure == "transport":
                raise OSError("second embedding chunk failed")
            return vectors[:-1]
        return vectors

    gateway.embed = fail_second_chunk
    embedding = _GatewayEmbedding(gateway, 3)
    embedding.request_prefix = "simplemem/new-build/build"
    expected_error = OSError if failure == "transport" else SimpleMemAdapterError
    with pytest.raises(expected_error):
        embedding.encode_documents([f"memory {index}" for index in range(33)])
    assert [len(call["texts"]) for call in gateway.embeddings] == [16, 16]
    assert embedding.failures
    if failure == "invalid_response":
        assert embedding.invalid_request_ids == [gateway.embeddings[-1]["request_id"]]


def test_native_bulk_embedding_failure_cannot_promote_fallback_partial_store(tmp_path):
    gateway = OfflineGateway()
    gateway.response_overrides["simplemem/ingest"] = json.dumps(
        [{"lossless_restatement": f"Alice owns car {index}."} for index in range(33)]
    )
    original_embed = gateway.embed

    def fail_second_chunk_once(texts, **kwargs):
        vectors = original_embed(texts, **kwargs)
        if len(gateway.embeddings) == 2:
            raise OSError("second embedding chunk failed")
        return vectors

    gateway.embed = fail_second_chunk_once
    value = adapter(tmp_path, gateway)
    with pytest.raises(SimpleMemAdapterError, match="failed or unaccounted"):
        value.prepare(sources(81))
    assert [len(call["texts"]) for call in gateway.embeddings[:2]] == [16, 16]
    # Native parallel bulk failure falls back to three sequential windows.
    # Successful fallback must not erase the failed batch or commit this attempt.
    assert [len(call["texts"]) for call in gateway.embeddings[2:]] == [16, 16, 1] * 3
    assert value.build is None
    assert not list(tmp_path.rglob("completed_build.json"))
    failed_stores = set(tmp_path.glob("*/attempts/*/lancedb"))
    assert len(failed_stores) == 1
    with pytest.raises(SimpleMemAdapterError, match="prepare must complete"):
        value.answer("What does Alice own?")

    gateway.embed = original_embed
    gateway.embeddings.clear()
    summary = value.prepare(sources(81))
    assert summary["entry_count"] == 99
    assert [len(call["texts"]) for call in gateway.embeddings] == [16] * 6 + [3]
    assert len(list(tmp_path.rglob("completed_build.json"))) == 1
    promoted = tmp_path / summary["fingerprint"] / value.build["database_relative_path"]
    assert promoted not in failed_stores


def test_v2_build_and_entries_are_separate_from_legacy_ingestion_namespace(tmp_path):
    from agents_memory.checkpoint import content_hash

    gateway = OfflineGateway()
    value = adapter(tmp_path / "default", gateway)
    summary = value.prepare(sources(2))
    identity = value.build["identity"]
    assert identity["adapter_version"] == 2
    assert identity["settings"]["embedding_batch_size"] == 16
    legacy = deepcopy(identity)
    legacy["adapter_version"] = 1
    legacy["adapter_sha256"] = "2fa66c363d222b209c93ddc38c9d702ce8fab04853b03ef2c61c2552d397cc12"
    legacy["settings"].pop("embedding_batch_size")
    legacy_fingerprint = content_hash(legacy)
    reuse = summary["ingestion_response_reuse"]
    assert reuse == value.build["ingestion_response_reuse"]
    assert reuse["legacy_adapter_version"] == 1
    assert reuse["legacy_adapter_sha256"] == legacy["adapter_sha256"]
    assert reuse["legacy_build_fingerprint"] == legacy_fingerprint
    assert reuse["build_fingerprint"] == summary["fingerprint"] == content_hash(identity)
    assert summary["fingerprint"] != legacy_fingerprint
    namespace = f"simplemem/{legacy_fingerprint}/window"
    assert reuse["ingestion_request_namespace"] == namespace
    assert all(call["request_id"].startswith(namespace + "/") for call in gateway.completions)
    assert all(
        call["request_id"].startswith(f"simplemem/{summary['fingerprint']}/build/")
        for call in gateway.embeddings
    )

    smaller = adapter(
        tmp_path / "smaller", OfflineGateway(),
        settings=SimpleMemAdapterSettings(embedding_batch_size=8),
    )
    smaller_summary = smaller.prepare(sources(2))
    assert smaller_summary["fingerprint"] != summary["fingerprint"]
    assert (
        smaller_summary["ingestion_response_reuse"]["legacy_build_fingerprint"]
        == legacy_fingerprint
    )
    assert set(smaller.lineage).isdisjoint(value.lineage)
    reopened = adapter(tmp_path / "default", OfflineGateway())
    assert reopened.prepare(sources(2))["ingestion_response_reuse"] == reuse


def test_shared_gateway_reuses_exact_legacy_compression_but_not_changed_payload(
    tmp_path, monkeypatch,
):
    from agents_memory import external_baseline_transport as transport

    prototype_gateway = OfflineGateway()
    prototype = adapter(tmp_path / "prototype", prototype_gateway)
    prototype_summary = prototype.prepare(sources(2))
    old_call, = prototype_gateway.completions
    old_response = json.dumps([
        {"lossless_restatement": prototype.build["entries"][0]["lossless_restatement"]}
    ])
    wire_calls = []

    def fake_create(**request):
        wire_calls.append(deepcopy(request))
        return {
            "id": "chatcmpl-offline", "object": "chat.completion", "created": 1,
            "model": "gpt-5.6-sol-2026-07-09",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": old_response}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }

    client = SimpleNamespace(
        max_retries=0,
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
    )
    monkeypatch.setattr(transport, "make_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(transport._GlobalPacer, "wait", lambda self: None)
    transport_dir = tmp_path / "transport"
    old_shared = transport.SharedGateway(transport_dir, {})
    old_scoped = old_shared.scoped("simplemem", "conversation")
    assert old_scoped.complete(**old_call) == old_response
    assert len(wire_calls) == 1

    # Reopen the real persisted transport cache and rebuild with v2 IDs. Only
    # embeddings use the small offline fixture; compression traverses SharedGateway.
    shared = transport.SharedGateway(transport_dir, {})
    scoped = shared.scoped("simplemem", "conversation")
    embedding_gateway = OfflineGateway()
    injected = SimpleNamespace(complete=scoped.complete, embed=embedding_gateway.embed)
    value = adapter(tmp_path / "rebuilt", injected)
    summary = value.prepare(sources(2))
    assert summary["fingerprint"] == prototype_summary["fingerprint"]
    assert summary["ingestion_response_reuse"] == prototype_summary["ingestion_response_reuse"]
    assert summary["entry_count"] == 1
    assert len(wire_calls) == 1
    assert shared.usage_summary()["cache_hits"] == 1

    changed_messages = deepcopy(old_call["messages"])
    changed_messages[-1]["content"] += "\nA different original observation."
    with value.llm.scope(
        "simplemem/ingest", old_call["request_id"].rsplit("/call_", 1)[0], 8192,
    ):
        assert value.llm.chat_completion(changed_messages) == old_response
    assert len(wire_calls) == 2
    assert wire_calls[-1]["messages"] == changed_messages
    totals = shared.usage_summary()
    assert totals["physical"]["calls"] == 2
    assert totals["logical_invocations"]["calls"] == 3
    assert totals["cache_hits"] == 1
