"""Offline integration checks using real Mem0/Qdrant and no network gateway."""

import copy
import json

import pytest

from agents_memory.external_mem0_adapter import (
    LINEAGE_KIND,
    MEM0_VERSION,
    Mem0Adapter,
    Mem0AdapterError,
    Mem0Config,
    dependency_manifest,
)


class FakeGateway:
    def __init__(self, responses):
        self.responses = list(responses)
        self.completions = []
        self.embeddings = []

    def complete(
        self, messages, *, stage, request_id, response_format=None, max_output_tokens=None
    ):
        self.completions.append(
            {
                "messages": copy.deepcopy(messages),
                "stage": stage,
                "request_id": request_id,
                "response_format": response_format,
                "max_output_tokens": max_output_tokens,
            }
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response)

    def embed(self, texts, *, stage, request_id):
        self.embeddings.append({"texts": texts, "stage": stage, "request_id": request_id})
        # Collinear vectors guarantee that the first stored memory is considered
        # for consolidation; similarity quality is not the subject of this test.
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


RECORDS = [
    {
        "source_id": "s1:t1",
        "speaker": "Alice",
        "timestamp": "2025-01-01",
        "text": "I like tea. RAW_AUDIT_ONLY_FIRST.",
    },
    {
        "source_id": "s2:t1",
        "speaker": "Alice",
        "timestamp": "2025-01-02",
        "text": "I also like coffee. RAW_AUDIT_ONLY_SECOND.",
    },
]


def first_batch():
    return [
        {"facts": ["Alice likes tea"]},
        {"memory": [{"id": "0", "text": "Alice likes tea", "event": "ADD"}]},
    ]


def second_batch():
    return [
        {"facts": ["Alice likes coffee"]},
        {
            "memory": [
                {
                    "id": "0",
                    "text": "Alice likes tea and coffee",
                    "event": "UPDATE",
                    "old_memory": "Alice likes tea",
                }
            ]
        },
    ]


@pytest.fixture
def make_adapter(tmp_path):
    if dependency_manifest()["mem0ai"] != MEM0_VERSION:
        pytest.skip(f"Offline real-engine tests require mem0ai=={MEM0_VERSION}")

    def make(responses, name="state"):
        gateway = FakeGateway(responses)
        adapter = Mem0Adapter(
            tmp_path / name, gateway, Mem0Config(batch_size=1, embedding_dimensions=4)
        )
        return adapter, gateway

    return make


def test_ingestion_retrieval_native_answer_and_coarse_lineage(make_adapter):
    adapter, gateway = make_adapter(first_batch() + second_batch() + ["Tea and coffee."])
    state = adapter.ingest("conversation", RECORDS)
    assert state["status"] == "complete"
    assert state["next_record"] == 2
    assert [batch["result"]["results"][0]["event"] for batch in state["batches"]] == [
        "ADD",
        "UPDATE",
    ]
    packet = adapter.retrieve("conversation", "q1", "What does Alice like?")
    assert len(packet["native_results"]) == 1
    assert packet["native_evidence_text"] == "Alice likes tea and coffee"
    assert packet["provenance_audit"][0]["origin_source_ids"] == ["s1:t1", "s2:t1"]
    assert packet["provenance_audit"][0]["lineage_kind"] == LINEAGE_KIND
    assert "RAW_AUDIT_ONLY_FIRST" in packet["raw_origin_catalog_audit_only"]["s1:t1"]["text"]
    answer = adapter.answer("conversation", "q1", "What does Alice like?")
    assert answer["answer"] == "Tea and coffee."
    assert "RAW_AUDIT_ONLY" not in json.dumps(gateway.completions[-1]["messages"])
    assert gateway.completions[-1]["max_output_tokens"] == 2400
    assert {c["max_output_tokens"] for c in gateway.completions[:-1]} == {8192}
    count = (len(gateway.completions), len(gateway.embeddings))
    assert adapter.ingest("conversation", RECORDS) == state
    assert adapter.retrieve("conversation", "q1", "What does Alice like?") == packet
    assert adapter.answer("conversation", "q1", "What does Alice like?") == answer
    assert (len(gateway.completions), len(gateway.embeddings)) == count
    directory = adapter._directory("conversation")
    assert len(list(directory.glob("store_*"))) == 1
    assert not list(directory.glob("pending_*"))
    assert all(call["request_id"] for batch in state["batches"] for call in batch["calls"])


def test_swallowed_update_transport_failure_cannot_commit_and_resumes(make_adapter):
    adapter, gateway = make_adapter(
        first_batch() + [second_batch()[0], RuntimeError("offline failure")]
    )
    with pytest.raises(Mem0AdapterError, match="incomplete"):
        adapter.ingest("conversation", RECORDS)
    directory = adapter._directory("conversation")
    partial = json.loads((directory / "ingestion.json").read_text())
    assert partial["next_record"] == 1
    assert partial["status"] == "ingesting"
    assert not list(directory.glob("pending_*"))
    assert len(list((directory / "failures").glob("*.json"))) == 1
    gateway.responses.extend(second_batch())
    state = adapter.ingest("conversation", RECORDS)
    assert state["status"] == "complete"
    assert len(gateway.completions) == 6  # First committed batch was not regenerated.
    packet = adapter.retrieve("conversation", "q1", "What does Alice like?")
    assert [r["memory"] for r in packet["native_results"]] == ["Alice likes tea and coffee"]


def test_swallowed_storage_failure_discards_partial_vector_mutation(make_adapter, monkeypatch):
    from agents_memory import external_mem0_adapter as module

    adapter, gateway = make_adapter(first_batch())
    original = module._memory

    def failing_storage(directory, operation):
        engine = original(directory, operation)

        def failure(*args, **kwargs):
            raise OSError("offline history failure after vector insertion")

        engine.db.add_history = failure
        return engine

    monkeypatch.setattr(module, "_memory", failing_storage)
    with pytest.raises(Mem0AdapterError, match="incomplete"):
        adapter.ingest("conversation", RECORDS[:1])
    directory = adapter._directory("conversation")
    state = json.loads((directory / "ingestion.json").read_text())
    assert state["next_record"] == 0 and state["active_store"] is None
    assert not list(directory.glob("pending_*"))
    monkeypatch.setattr(module, "_memory", original)
    gateway.responses.extend(first_batch())
    adapter.ingest("conversation", RECORDS[:1])
    packet = adapter.retrieve("conversation", "q", "Tea?")
    assert len(packet["native_results"]) == 1


@pytest.mark.parametrize(
    "responses",
    [
        ["not a JSON response"],
        [{"facts": None}],
        [
            {"facts": ["Alice likes tea"]},
            {"memory": [{"id": "99", "text": "Wrong update target", "event": "UPDATE"}]},
        ],
        [{"facts": ["Alice likes tea"]}, {"memory": [{"id": "0", "text": "", "event": "ADD"}]}],
    ],
)
def test_malformed_extraction_or_action_remains_incomplete(make_adapter, responses):
    adapter, _ = make_adapter(responses)
    with pytest.raises(Mem0AdapterError) as failure:
        adapter.ingest("conversation", RECORDS[:1])
    assert len(failure.value.invalid_request_ids) == 1
    state = json.loads((adapter._directory("conversation") / "ingestion.json").read_text())
    assert state["status"] == "ingesting"
    assert state["next_record"] == 0


def test_valid_no_facts_is_empty_retrieval_without_answer_call(make_adapter):
    adapter, gateway = make_adapter([{"facts": []}])
    state = adapter.ingest("conversation", RECORDS[:1])
    assert state["status"] == "complete"
    answer = adapter.answer("conversation", "q1", "What is known?")
    assert answer["answer"] == "None"
    assert answer["empty_retrieval"] is True
    assert len(gateway.completions) == 1


def test_labels_rejected_and_checkpoint_identity_bound(make_adapter):
    adapter, gateway = make_adapter(first_batch())
    poisoned = [dict(RECORDS[0], answer="EVALUATION_LABEL")]
    with pytest.raises(ValueError, match="only source"):
        adapter.ingest("conversation", poisoned)
    assert not gateway.completions and not gateway.embeddings
    adapter.ingest("conversation", RECORDS[:1])
    with pytest.raises(Mem0AdapterError, match="sources/config changed"):
        adapter.ingest("conversation", [dict(RECORDS[0], text="changed")])
    adapter.retrieve("conversation", "q1", "Original question?")
    with pytest.raises(Mem0AdapterError, match="Question/config changed"):
        adapter.retrieve("conversation", "q1", "Changed question?")


def test_reader_protocol_rejects_old_short_cap():
    with pytest.raises(ValueError, match="2400"):
        Mem0Config(max_output_tokens=50)


def test_invalid_native_answer_has_cache_invalidation_id_and_no_success_checkpoint(make_adapter):
    adapter, gateway = make_adapter(first_batch() + [""])
    adapter.ingest("conversation", RECORDS[:1])
    with pytest.raises(Mem0AdapterError) as failure:
        adapter.answer("conversation", "q1", "What does Alice like?")
    assert len(failure.value.invalid_request_ids) == 1
    assert not list((adapter._directory("conversation") / "answers").glob("*.json"))
    embedding_count = len(gateway.embeddings)
    gateway.responses.append("Tea.")
    assert adapter.answer("conversation", "q1", "What does Alice like?")["answer"] == "Tea."
    assert len(gateway.embeddings) == embedding_count
