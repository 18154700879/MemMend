"""Offline checks against the actual audited PropMem snapshot; no model calls."""

import copy
import json
from dataclasses import replace

import pytest

from agents_memory.external_propmem_adapter import (
    CHUNK_LINEAGE,
    EXTRACTION_LABEL,
    PROPOSITION_LINEAGE,
    ROOT,
    PropMemAdapter,
    PropMemAdapterError,
    _CaptureClient,
    _hash,
)


class FakeGateway:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.completions = []
        self.embeddings = []

    def complete(self, messages, *, stage, request_id, response_format=None, max_output_tokens=None):
        self.completions.append({
            "messages": copy.deepcopy(messages), "stage": stage, "request_id": request_id,
            "response_format": response_format, "max_output_tokens": max_output_tokens,
        })
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response)

    def embed(self, texts, *, stage, request_id):
        self.embeddings.append(texts)
        raise AssertionError("Known PropMem queries must not request embeddings")


@pytest.fixture(scope="module")
def frozen_context(tmp_path_factory):
    raw = next(x for x in json.loads((ROOT / "data/locomo10.json").read_text()) if x["sample_id"] == "conv-26")
    records = []
    conversation = raw["conversation"]
    sessions = sorted((k for k, v in conversation.items() if k.startswith("session_") and isinstance(v, list)), key=lambda k: int(k.split("_")[1]))
    for session in sessions:
        for index, turn in enumerate(conversation[session]):
            records.append({
                "source_id": f"{session}:{index + 1}", "speaker": turn["speaker"],
                "text": turn["text"], "timestamp": conversation[session + "_date_time"],
                "session_id": session, "turn_id": turn["dia_id"],
            })
    prototype = PropMemAdapter(tmp_path_factory.mktemp("propmem-prototype"), FakeGateway())
    prototype._context("conv-26")
    return prototype._contexts, records, raw["qa"][0]["question"]


@pytest.fixture
def make_adapter(tmp_path, frozen_context):
    contexts, records, question = frozen_context

    def make(responses=()):
        gateway = FakeGateway(responses)
        adapter = PropMemAdapter(tmp_path / "adapter", gateway)
        adapter._contexts = contexts
        return adapter, gateway, copy.deepcopy(records), question

    return make


def test_actual_snapshot_restore_native_retrieval_prompt_and_lineage(make_adapter):
    adapter, gateway, records, question = make_adapter([{"answer": "Answer: 8 May, 2023"}])
    state = adapter.ingest("conv-26", records)
    assert state["status"] == "complete"
    assert state["restored_query_vectors"] == 199
    assert state["calls"] == []
    assert state["identity"]["extraction_label"] == EXTRACTION_LABEL
    context = adapter._contexts["conv-26"]
    engine = context["engine"]
    assert len(engine.propositions) == 741
    assert len(engine.chunks) == 70
    before_vectors = _hash(engine._embedding_cache)

    packet = adapter.retrieve("conv-26", "q0", question)
    assert packet["native_retrieval_summary"]["num_propositions"] == 30
    assert packet["native_retrieval_summary"]["num_chunks"] <= 3
    assert packet["calls"] == []
    assert packet["query_vector_source"] == "audited_frozen_exact_question_cache"
    assert packet["source_catalog"] == {r["source_id"]: r["text"] for r in packet["visible_evidence"]}
    assert {a["lineage_kind"] for a in packet["provenance_audit"]} == {PROPOSITION_LINEAGE, CHUNK_LINEAGE}
    originals = {r["source_id"]: r for r in records}
    for row, audit in zip(packet["native_results"], packet["provenance_audit"]):
        assert audit["origin_source_ids"]
        assert all(s in originals for s in audit["origin_source_ids"])
        if row["kind"] == "proposition":
            assert audit["origin_source_ids"] == [r["source_id"] for r in records if r["session_id"] == row["session_id"]]

    # Independent unmodified native instance must make the exact same Reader request.
    native = context["native"].PropMemSystem()
    for attr in ("entity_names", "propositions", "proposition_embeddings", "chunks", "chunk_embeddings", "_embedding_cache", "_cluster_centroids", "_cluster_to_indices"):
        setattr(native, attr, getattr(engine, attr))
    capture = _CaptureClient()
    original_result = native.answer_question(question, capture, "gpt-5.6-sol")
    assert capture.requests[0]["messages"] == packet["native_reader_messages"]
    assert {k: v for k, v in original_result.items() if k != "answer"} == packet["native_retrieval_summary"]

    result = adapter.answer("conv-26", "q0", question)
    assert result["answer"] == "8 May, 2023"
    assert result["retrieval_packet"] == packet
    assert gateway.completions[0]["messages"] == capture.requests[0]["messages"]
    assert gateway.completions[0]["response_format"] == {"type": "json_object"}
    assert gateway.completions[0]["max_output_tokens"] == 2400
    assert gateway.embeddings == []
    assert _hash(engine._embedding_cache) == before_vectors
    assert adapter.ingest("conv-26", records) == state
    assert adapter.retrieve("conv-26", "q0", question) == packet
    assert adapter.answer("conv-26", "q0", question) == result
    assert len(gateway.completions) == 1


def test_sources_config_question_and_annotation_mismatch_rejected(make_adapter):
    adapter, gateway, records, question = make_adapter()
    altered = copy.deepcopy(records)
    altered[0]["text"] += " changed"
    with pytest.raises(PropMemAdapterError, match="Supplied sources differ"):
        adapter.ingest("conv-26", altered)
    contaminated = copy.deepcopy(records)
    contaminated[0]["answer"] = "MUST_NOT_INGEST"
    with pytest.raises(ValueError, match="only source coordinates"):
        adapter.ingest("conv-26", contaminated)
    adapter.ingest("conv-26", records)
    adapter.retrieve("conv-26", "q0", question)
    with pytest.raises(PropMemAdapterError, match="Question/evidence changed"):
        adapter.retrieve("conv-26", "q0", "Another question")
    with pytest.raises(PropMemAdapterError, match="no audited frozen query vector"):
        adapter.retrieve("conv-26", "unseen", "Unknown question outside audited corpus")
    adapter.config = replace(adapter.config, dataset_path="/nonexistent/locomo10.json")
    with pytest.raises(PropMemAdapterError, match="config changed"):
        adapter.retrieve("conv-26", "q0", question)
    assert gateway.completions == gateway.embeddings == []


@pytest.mark.parametrize("bad", [{}, {"answer": ""}, {"answer": 12}, {"answer": "Answer:"}, "malformed", RuntimeError("offline gateway failure")])
def test_invalid_native_answer_never_commits_and_can_resume(make_adapter, bad):
    adapter, gateway, records, question = make_adapter([bad, {"answer": "None"}])
    adapter.ingest("conv-26", records)
    with pytest.raises(PropMemAdapterError, match="operation incomplete") as error:
        adapter.answer("conv-26", "q0", question)
    directory = adapter._directory("conv-26")
    assert not list((directory / "answers").glob("*.json"))
    assert len(list((directory / "failures").glob("*.json"))) == 1
    assert bool(error.value.invalid_request_ids) == (not isinstance(bad, Exception))
    assert adapter.answer("conv-26", "q0", question)["answer"] == "None"
    assert len(gateway.completions) == 2
    assert gateway.embeddings == []


def test_cold_restart_validates_actual_snapshot_and_reuses_answer(make_adapter):
    adapter, gateway, records, question = make_adapter([{"answer": "None"}])
    adapter.ingest("conv-26", records)
    first = adapter.answer("conv-26", "q0", question)
    restarted = PropMemAdapter(adapter.workdir, FakeGateway())
    restarted.ingest("conv-26", records)
    assert restarted.answer("conv-26", "q0", question) == first
    assert len(gateway.completions) == 1
