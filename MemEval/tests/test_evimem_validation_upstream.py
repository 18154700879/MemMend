"""Offline source-selection and fresh-root integration checks."""

import copy
import json
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory import evimem_validation_upstream as upstream
from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_profiles import CompletionBehavior

BEHAVIOR = CompletionBehavior(500, True, None, require_json_answer=True)


def conversation(count=8):
    value = {"speaker_a": "Alice", "speaker_b": "Bob"}
    for index in range(1, count + 1):
        value[f"session_{index}"] = [{
            "speaker": "Alice", "text": f"Session {index}: ordinary walk.",
            "dia_id": f"D{index}:1", "has_answer": True,
        }]
        value[f"session_{index}_date_time"] = f"{index} January, 2024"
    value["session_4"][0]["text"] = "I wrote the books Kiwi and Apricot."
    return value


def factory(values):
    queue, calls = list(values), []

    def bind(stage):
        def create(**kwargs):
            calls.append((stage, copy.deepcopy(kwargs)))
            if not queue:
                pytest.fail("Unexpected Reader request")
            value = queue.pop(0)
            if isinstance(value, Exception):
                raise value
            return ChatCompletion.model_validate({
                "id": "offline", "object": "chat.completion", "created": 1,
                "model": kwargs["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": json.dumps(value)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, calls


def run(system, client, **kwargs):
    return upstream.generate_upstream(
        system, kwargs.pop("question", "Where is Kiwi?"), client, "gpt-5.6-sol", BEHAVIOR,
        retrieval_config=kwargs.pop("retrieval_config", {
            "seed_sessions": 1, "neighbor_radius": 1, "max_evidence_characters": 240000,
        }), **kwargs,
    )


def test_build_is_raw_only_preserves_sources_and_ignores_labels(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Ingestion must never be called")

    monkeypatch.setattr(PropMemSystem, "ingest_conversation", forbidden)
    source = conversation()
    snapshot = copy.deepcopy(source)
    system = upstream.build_system(source, BEHAVIOR)
    assert source == snapshot
    assert not system.propositions and not system.chunks and not system.proposition_embeddings
    assert system.embedding_client is None
    assert not system.use_propositions and not system.use_chunks and not system.use_clustering
    assert system.raw_sessions["session_4"].turns[0].text == "I wrote the books Kiwi and Apricot."
    assert "has_answer" not in system._serialize_raw_sessions(list(system.raw_sessions.values()))


def test_bm25_seed_and_adjacent_sessions_are_deterministic():
    system = upstream.build_system(conversation(), BEHAVIOR)
    client, calls = factory([{"answer": "None"}])
    value = run(system, client)
    assert value["diagnostics"]["seed_session_ids"] == ["session_4"]
    assert value["diagnostics"]["initial_session_ids"] == ["session_3", "session_4", "session_5"]
    assert value["SC"] == value["PG"] == "None" and len(calls) == 1
    assert value["diagnostics"]["historical_retrieval_equivalence"] is False
    assert value["diagnostics"]["logical_calls"] == 1
    assert set(value["stages"]) == {"RSR", "LR", "SC", "PG"}


def test_full_list_path_generates_shared_sc_pg_and_tracks_all_requests():
    system = upstream.build_system(conversation(), BEHAVIOR)
    client, calls = factory([
        {"answer": "Kiwi"},
        {"answer": "Kiwi", "decision": "keep", "changes": [], "reason": "Keep."},
        {"answer": "Kiwi, Apricot", "decision": "update", "support": [
            {"item": "Kiwi, Apricot", "source_ids": ["D4:1"]}], "reason": "Both books."},
        {"decision": "KEEP", "status": "INSUFFICIENT", "reason": "Retain documented answer."},
    ])
    value = run(system, client, question="Which books has Alice written?")
    assert value["SC"] == value["PG"] == "Kiwi, Apricot"
    assert len(calls) == value["diagnostics"]["logical_calls"] == 4
    assert [name for name, _ in calls] == [
        "UPSTREAM_RSR/call_1", "UPSTREAM_LR/call_1",
        "UPSTREAM_SC/call_1", "UPSTREAM_PG/call_1",
    ]
    assert value["stages"]["PG"]["diagnostics"]["request_records"][0]["usage"]["total_tokens"] == 15


def test_whole_session_cap_preserves_seed_without_truncating():
    system = upstream.build_system(conversation(), BEHAVIOR)
    target = system.raw_sessions["session_4"]
    limit = len(system._serialize_raw_session(target))
    client, calls = factory([{"answer": "None"}])
    value = run(system, client, retrieval_config={
        "seed_sessions": 1, "neighbor_radius": 1, "max_evidence_characters": limit,
    })
    assert value["selected_session_ids"] == value["review_session_ids"] == ["session_4"]
    assert value["diagnostics"]["review_pool"]["evidence_characters"] == limit
    assert "I wrote the books Kiwi and Apricot." in calls[0][1]["messages"][0]["content"]


def test_pg_lookup_and_downstream_pool_cannot_exceed_shared_character_cap(monkeypatch):
    system = upstream.build_system(conversation(), BEHAVIOR)
    initial = [system.raw_sessions[sid] for sid in ("session_3", "session_4", "session_5")]
    limit = len(system._serialize_raw_sessions(initial))
    observed = []

    def inspect_pool(view, question, candidate, sessions, *args, **kwargs):
        observed.append(view)
        assert set(s.session_id for s in sessions) <= set(view.raw_sessions)
        assert len(view._serialize_raw_sessions(list(view.raw_sessions.values()))) <= limit
        return candidate, {"review_status": "kept", "added_session_ids": []}

    monkeypatch.setattr(upstream.premise, "review_answer", inspect_pool)
    client, _ = factory([{"answer": "Kiwi"}])
    value = run(system, client, retrieval_config={
        "seed_sessions": 1, "neighbor_radius": 1, "max_evidence_characters": limit,
    })
    assert len(observed) == 1 and len(system.raw_sessions) == 8
    recreated, diag = upstream.select_review_system(
        system, "Where is Kiwi?", {"max_evidence_characters": limit},
        value["selected_session_ids"],
    )
    assert list(recreated.raw_sessions) == value["review_session_ids"]
    assert diag["evidence_characters"] <= limit


@pytest.mark.parametrize("failure_stage", ["RSR", "LR", "SC", "PG"])
def test_network_failure_never_becomes_a_successful_keep(failure_stage):
    system = upstream.build_system(conversation(), BEHAVIOR)
    responses = [
        {"answer": "Kiwi"},
        {"answer": "Kiwi", "decision": "keep", "changes": []},
        {"answer": "Kiwi", "decision": "keep", "support": []},
        {"decision": "KEEP", "status": "INSUFFICIENT", "reason": "Keep."},
    ]
    index = ("RSR", "LR", "SC", "PG").index(failure_stage)
    responses[index] = TimeoutError("offline transport unavailable")
    client, calls = factory(responses[:index + 1])
    with pytest.raises((RuntimeError, TimeoutError)):
        run(system, client, question="Which books has Alice written?")
    assert len(calls) == index + 1


def test_checkpoint_replay_makes_no_new_calls_and_binds_evidence():
    system = upstream.build_system(conversation(), BEHAVIOR)
    client, calls = factory([{"answer": "None"}])
    cache = {}

    def store(name, identity, work):
        assert name.startswith("UPSTREAM_")
        key = content_hash(identity)
        if key not in cache:
            cache[key] = work()
        return copy.deepcopy(cache[key])

    first = run(system, client, stage_store=store)
    assert run(system, client, stage_store=store) == first
    assert len(calls) == 1

    def corrupt(name, identity, work):
        value = work()
        value["diagnostics"]["input_identity_sha256"] = "different-sources"
        return value

    client, _ = factory([{"answer": "None"}])
    with pytest.raises(ValueError, match="checkpoint"):
        run(system, client, stage_store=corrupt)


def test_duplicate_sources_and_impossible_cap_fail_before_requests():
    source = conversation()
    source["session_2"][0]["dia_id"] = "D1:1"
    with pytest.raises(ValueError, match="duplicate"):
        upstream.build_system(source, BEHAVIOR)
    system = upstream.build_system(conversation(), BEHAVIOR)
    client, calls = factory([])
    with pytest.raises(ValueError, match="fits"):
        run(system, client, retrieval_config={"max_evidence_characters": 1})
    assert not calls
