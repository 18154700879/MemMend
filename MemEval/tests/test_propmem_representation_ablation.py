import gzip
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, Proposition, RawSession, RawTurn
from agents_memory.propmem_profiles import resolve_propmem_profile
from agents_memory.propmem_representation_ablation import (
    ARMS,
    evidence_for_arm,
    prepare_reader,
    source_ids,
)


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(
        "representation_runner", scripts / "run_propmem_representation_ablation.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


@pytest.fixture
def source():
    system = PropMemSystem()
    system.entity_names = ["Alice", "Bob"]
    system.raw_sessions = {
        f"session_{i}": RawSession(
            f"session_{i}",
            i - 1,
            f"day {i}",
            (RawTurn(0, "Alice", f"original detail {i}", f"D{i}:1"),),
        )
        for i in range(1, 8)
    }
    navigation = {
        "seed_session_ids": ["session_6", "session_2"],
        "selected_session_ids": [f"session_{i}" for i in (1, 2, 3, 5, 6, 7)],
    }
    propositions = [
        Proposition(f"extracted detail {i}", "Alice", f"day {i}", f"session_{i}")
        for i in range(1, 8)
    ]
    return system, navigation, propositions


def response(answer="a fact", malformed=False):
    return ChatCompletion.model_validate(
        {
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4.1-mini-2025-04-14",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "bad JSON" if malformed else json.dumps({"answer": answer}),
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
    )


def client_with(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def grade(status="ok"):
    return {
        "judge_relevant": 1,
        "judge_complete": 1,
        "judge_accurate": 1,
        "judge_status": status,
        "judge_explanation": "same frozen rubric",
    }


def anchor():
    return {
        "question_id": "conv:0:hash",
        "sample_id": "conv",
        "question": "What did Alice say?",
        "ground_truth": "a fact",
        "predicted": "old fact",
        "f1": 0.5,
        "category": 1,
        "category_name": "Factual",
        "answer_status": "ok",
        **grade(),
    }


def test_four_arms_hold_source_coverage_constant_within_neighborhood(source):
    system, navigation, propositions = source
    selected = {}
    for arm in ARMS:
        evidence, diagnostics = evidence_for_arm(system, navigation, arm, propositions)
        selected[arm] = diagnostics["source_session_ids"]
        assert "detail 4" not in evidence
        if arm.startswith("raw"):
            assert "original detail" in evidence and "extracted detail" not in evidence
        else:
            assert "extracted detail" in evidence and "original detail" not in evidence
            assert "entity=Alice" in evidence and "timestamp=day" in evidence
    assert selected["raw_seed"] == selected["proposition_seed"] == ["session_2", "session_6"]
    assert selected["raw_adjacent"] == selected["proposition_adjacent"]


def test_missing_neighbor_is_rejected(source):
    system, navigation, _ = source
    navigation["selected_session_ids"].remove("session_1")
    with pytest.raises(ValueError, match="radius-one"):
        source_ids(system, navigation, "raw_seed")


@pytest.mark.parametrize(
    "field,value", [("date", "wrong day"), ("session_id", "session_100"), ("entity", "")]
)
def test_proposition_provenance_is_not_guessed(source, field, value):
    system, navigation, propositions = source
    setattr(propositions[0], field, value)
    with pytest.raises(ValueError):
        evidence_for_arm(system, navigation, "proposition_adjacent", propositions)


def test_raw_adjacent_uses_exact_existing_a3_request(source):
    system, navigation, propositions = source
    profile = resolve_propmem_profile("published_concurrent")
    request, _ = prepare_reader(
        system, "What did Alice say?", navigation, "raw_adjacent", propositions, profile
    )
    captured = []
    client = client_with(lambda **kw: (captured.append(kw), response())[1])
    system._generate_answer_from_raw_sessions(
        "What did Alice say?",
        [system.raw_sessions[sid] for sid in navigation["selected_session_ids"]],
        system._identify_entity("What did Alice say?"),
        client,
        profile.reader_model,
        is_inferential=system._is_inferential("What did Alice say?"),
        behavior=profile.answer,
    )
    assert captured == [request]
    assert set(request) == {"model", "messages", "temperature", "max_tokens", "response_format"}


def test_legacy_cache_validates_recipe_source_and_integrity(runner, source, tmp_path):
    system, _, propositions = source
    conversation = {"sample_id": "conv", "conversation": {"original": "data"}}
    memory = {
        "entity_names": system.entity_names,
        "raw_sessions": json.loads(json.dumps([asdict(s) for s in system.raw_sessions.values()])),
        "propositions": [asdict(p) for p in propositions],
        "proposition_embeddings": [[] for _ in propositions],
    }
    cache = {
        "identity": {"source": content_hash(conversation["conversation"]), "recipe": "known"},
        "memory": memory,
        "memory_sha256": content_hash(memory),
    }
    path = tmp_path / "snapshot.json.gz"
    with gzip.open(path, "wt") as handle:
        json.dump(cache, handle)
    loaded, provenance = runner.load_legacy_caches(
        tmp_path, [conversation], {"conv": system}, "known"
    )
    assert loaded["conv"] == propositions and provenance["conv"]["file_sha256"]
    with pytest.raises(ValueError, match="recipe/integrity"):
        runner.load_legacy_caches(tmp_path, [conversation], {"conv": system}, "different")
    cache["memory"]["propositions"][0]["text"] = "tampered"
    with gzip.open(path, "wt") as handle:
        json.dump(cache, handle)
    with pytest.raises(ValueError, match="recipe/integrity"):
        runner.load_legacy_caches(tmp_path, [conversation], {"conv": system}, "known")


def test_stage_replays_durable_response_without_second_api_call(runner, tmp_path):
    calls = []
    client = client_with(lambda **kw: (calls.append(kw), response())[1])
    stage = runner.StageClient(client, tmp_path, "identity", "reader", "qid")
    first = stage.chat.completions.create(model="gpt-4.1-mini", messages=[])
    second = stage.chat.completions.create(model="gpt-4.1-mini", messages=[])
    assert first == second and len(calls) == 1
    assert len(list((tmp_path / "call_traces").glob("*.json"))) == 1


def test_failed_transport_is_retried_and_success_preserved(runner, tmp_path):
    calls = []

    def create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            raise ConnectionError("temporary")
        return response()

    stage = runner.StageClient(client_with(create), tmp_path, "identity", "reader", "qid")
    with pytest.raises(ConnectionError):
        stage.chat.completions.create(model="gpt-4.1-mini", messages=[])
    stage.chat.completions.create(model="gpt-4.1-mini", messages=[])
    stage.chat.completions.create(model="gpt-4.1-mini", messages=[])
    assert len(calls) == 2


def test_invalid_reader_response_does_not_poison_retry(runner, source, tmp_path):
    system, navigation, propositions = source
    profile = resolve_propmem_profile("published_concurrent")
    request, _ = prepare_reader(
        system, "What did Alice say?", navigation, "raw_seed", propositions, profile
    )
    calls = []

    def create(**kw):
        calls.append(kw)
        return response(malformed=len(calls) == 1)

    stage = runner.StageClient(
        client_with(create),
        tmp_path,
        "identity",
        "reader",
        "qid",
        validator=lambda value, req: runner.decode_response(value, req, profile),
    )
    with pytest.raises(RuntimeError):
        stage.chat.completions.create(**request)
    assert (
        runner.decode_response(stage.chat.completions.create(**request), request, profile)["answer"]
        == "a fact"
    )
    assert len(calls) == 2


def test_judge_failure_resumes_without_regenerating_answer(runner, source, tmp_path):
    system, navigation, propositions = source
    profile = resolve_propmem_profile("published_concurrent")
    calls = []
    client = client_with(lambda **kw: (calls.append(kw), response())[1])

    class Grades:
        count = 0

        def get(self, *args):
            self.count += 1
            return grade("error" if self.count == 1 else "ok"), "new_judge"

    grades = Grades()
    arguments = (
        anchor(),
        anchor(),
        system,
        navigation,
        propositions,
        "raw_seed",
        profile,
        client,
        tmp_path,
        "identity",
        grades,
        {},
    )
    first = runner.run_question(*arguments)
    assert first["answer_status"] == "ok" and first["judge_status"] == "error"
    second = runner.run_question(*arguments)
    assert second["judge_status"] == "ok" and second["f1"] == 1
    assert len(calls) == 1 and grades.count == 2
    assert runner.run_question(*arguments) == second
    assert grades.count == 2


def test_historical_reuse_rejects_prompt_mismatch(runner, source, tmp_path):
    system, navigation, propositions = source
    profile = resolve_propmem_profile("published_concurrent")
    reused = {anchor()["question_id"]: {"answer": "a fact", "request_sha256": "wrong"}}
    client = client_with(lambda **kw: pytest.fail("Unexpected model call"))
    result = runner.run_question(
        anchor(),
        anchor(),
        system,
        navigation,
        propositions,
        "raw_adjacent",
        profile,
        client,
        tmp_path,
        "identity",
        None,
        reused,
    )
    assert result["answer_status"] == "error" and "prompt hash" in result["error"]


def test_equal_answer_reuses_grade_even_when_score_is_zero(runner, source, tmp_path):
    system, navigation, propositions = source
    profile = resolve_propmem_profile("published_concurrent")
    baseline = {
        **anchor(),
        "predicted": "a fact",
        "judge_relevant": 0,
        "judge_complete": 0,
        "judge_accurate": 0,
    }
    client = client_with(lambda **kw: response())
    result = runner.run_question(
        baseline,
        anchor(),
        system,
        navigation,
        propositions,
        "raw_seed",
        profile,
        client,
        tmp_path,
        "identity",
        None,
        {},
    )
    assert result["judge_reuse_source"] == "a19" and result["judge_complete"] == 0


def test_shared_extraction_resumes_each_session_once(runner, source, tmp_path, monkeypatch):
    system, _, _ = source
    profile = resolve_propmem_profile("published_concurrent")
    calls = []

    def extract(turns, date, sid, *args):
        calls.append(sid)
        return [Proposition("a fact", "Alice", date, sid)]

    monkeypatch.setattr(system, "_extract_propositions", extract)
    conversation = {sid: [] for sid in system.raw_sessions}
    first = runner.extract_shared(
        "conv", system, conversation, profile, object(), tmp_path, "identity"
    )
    second = runner.extract_shared(
        "conv", system, conversation, profile, object(), tmp_path, "identity"
    )
    assert first == second and len(calls) == len(system.raw_sessions)
