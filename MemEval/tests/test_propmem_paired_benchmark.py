import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from agents_memory.propmem import PropMemSystem, Proposition, RawSession, RawTurn
from agents_memory.propmem_retrieval import A3_RAW_SESSIONS_ADJACENT_RETRIEVAL


@pytest.fixture(scope="module")
def paired():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location("paired_benchmark", scripts / "run_propmem_paired_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def test_subset_keeps_full_source_identity_and_rejects_changed_memory(paired):
    source = [{"sample_id": "c1", "conversation": {"session_1": [{"text": "original"}]},
               "qa": [{"question": "first", "answer": "a", "category": 1},
                      {"question": "second", "answer": "b", "category": 2}]}]
    subset = [{**source[0], "qa": [source[0]["qa"][1]]}]
    full = paired.select_questions(source, source)
    selected = paired.select_questions(source, subset)
    assert selected[0]["qa"][0]["question_id"] == full[0]["qa"][1]["question_id"]
    assert "question_id" not in source[0]["qa"][1]
    subset[0] = {**subset[0], "conversation": {"session_1": [{"text": "changed"}]}}
    with pytest.raises(ValueError, match="Source conversation changed"):
        paired.select_questions(source, subset)


def test_full_selection_keeps_duplicate_occurrences_and_explicit_subset_ids(paired):
    question = {"question": "Same text?", "answer": "a", "category": 1}
    source = [{"sample_id": "c1", "conversation": {}, "qa": [question, dict(question)]}]
    selected = paired.select_questions(source, source)
    ids = [qa["question_id"] for qa in selected[0]["qa"]]
    assert len(set(ids)) == 2
    assert [qid.split(":")[1] for qid in ids] == ["0", "1"]
    subset = [{**source[0], "qa": [selected[0]["qa"][1]]}]
    assert paired.select_questions(source, subset)[0]["qa"][0]["question_id"] == ids[1]
    assert "question_id" not in question
    with pytest.raises(ValueError, match="Ambiguous duplicate"):
        paired.select_questions(source, [{**source[0], "qa": [question]}])
    with pytest.raises(ValueError, match="Duplicate question"):
        paired.select_questions(source, [{**source[0], "qa": [selected[0]["qa"][0]] * 2}])


def test_full_locomo_selection_matches_every_frozen_replay_id(paired):
    import json
    root = Path(__file__).resolve().parents[1]
    replay_path = root / "data/a3_improvement_20260910/verified_navigation_replay.json"
    if not replay_path.exists():
        pytest.skip("Local navigation replay is not distributed with tests")
    source = json.loads((root / "data/locomo10.json").read_text())
    replay = json.loads(replay_path.read_text())
    rows = [qa for conv in paired.select_questions(source, source) for qa in conv["qa"]]
    assert len(rows) == len({qa["question_id"] for qa in rows}) == 1986
    assert {qa["question_id"] for qa in rows} == set(replay["questions"])
    assert all(replay["questions"][qa["question_id"]]["question"] == qa["question"] for qa in rows)


def test_snapshot_restores_source_selection_and_has_no_runtime_clients(paired, tmp_path):
    system = PropMemSystem(retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL)
    system.entity_names = ["Alice", "Bob"]
    system.propositions = [Proposition("Alice chose blue", "Alice", "date", "session_2")]
    system.proposition_embeddings = [[1.0, 0.0]]
    system.raw_sessions = {
        f"session_{i}": RawSession(f"session_{i}", i, "date", (RawTurn(0, "Alice", str(i), f"D{i}"),))
        for i in range(3)
    }
    system._cluster_centroids = np.asarray([[1.0, 0.0]])
    system._cluster_to_indices = {0: [0]}
    system._embedding_cache["question not to persist"] = [1.0, 0.0]
    state = paired.export_memory(system)
    path = tmp_path / "memory.json.gz"
    paired.write_gzip(path, state)
    restored = PropMemSystem(retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL)
    paired.import_memory(restored, paired.read_gzip(path))
    assert paired.export_memory(restored) == state
    assert restored._embedding_cache == {}
    assert restored.embedding_client is None
    left = system._select_raw_sessions([(system.propositions[0], 1.0)])
    right = restored._select_raw_sessions([(restored.propositions[0], 1.0)])
    assert left == right
    assert [s.session_id for s in right] == ["session_1", "session_2"]
    state["proposition_embeddings"] = []
    with pytest.raises(ValueError, match="count mismatch"):
        paired.import_memory(restored, state)


def test_failure_zero_macro_does_not_reward_missing_adversarial_answer(paired):
    expected = [{"question_id": "a", "sample_id": "short", "category": 1},
                {"question_id": "b", "sample_id": "long", "category": 1},
                {"question_id": "c", "sample_id": "long", "category": 5},
                {"question_id": "d", "sample_id": "long", "category": 1}]
    rows = [{"question_id": "a", "answer_status": "ok", "f1": 1.0},
            {"question_id": "b", "answer_status": "ok", "f1": 1.0},
            {"question_id": "c", "answer_status": "error", "predicted": None, "f1": None},
            {"question_id": "d", "answer_status": "ok", "f1": 0.0}]
    result = paired.summarize(rows, expected)
    assert result["failure_zero_conversation_macro_f1"] == pytest.approx(2 / 3)
    assert result["failure_zero_question_micro_f1"] == pytest.approx(0.5)
    assert result["by_category"]["5"]["f1"] == 0
    assert result["n_answered"] == 3


def test_a18_always_consumes_a_completed_a16_stage(paired):
    from agents_memory.propmem_targeted import A16_NAME, A18_NAME
    names = paired.experiment_names(A18_NAME)
    assert names == [paired.BASELINE, A16_NAME, A18_NAME]
    assert paired.experiment_names(f"{A18_NAME},{A16_NAME},{A18_NAME}").count(A16_NAME) == 1
    for seed in range(20):
        order = paired.experiment_order(names, seed, has_targeted=True)
        assert order.index(paired.BASELINE) < order.index(A16_NAME) < order.index(A18_NAME)


def test_a7_changes_only_answer_rule_and_preserves_request_and_sources():
    from types import SimpleNamespace
    from agents_memory.propmem_reader_experiments import (
        CONCISE_COMPLETE_RULE, ORIGINAL_ANSWER_RULE, concise_reader_client,
    )
    calls = []
    response = object()
    def create(**kwargs):
        calls.append(kwargs)
        return response
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    wrapped = concise_reader_client(client)
    prompt = "Exact source:\nAlice: the red room\nRules:\n" + ORIGINAL_ANSWER_RULE + "\n5. Keep dates."
    request = {"messages": [{"role": "user", "content": prompt}], "model": "gpt-4.1-mini",
               "max_tokens": 500, "temperature": 0.1, "response_format": {"type": "json_object"}}
    assert wrapped.chat.completions.create(**request) is response
    assert calls[0] == {**request, "messages": [{"role": "user", "content": prompt.replace(ORIGINAL_ANSWER_RULE, CONCISE_COMPLETE_RULE)}]}
    assert request["messages"][0]["content"] == prompt
    with pytest.raises(ValueError, match="unambiguous"):
        wrapped.chat.completions.create(messages=[{"role": "user", "content": "another template"}])
    with pytest.raises(ValueError, match="unambiguous"):
        wrapped.chat.completions.create(messages=[{"role": "user", "content": ORIGINAL_ANSWER_RULE * 2}])
    assert len(calls) == 1
