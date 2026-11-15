import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_neighbor_budget_ablation import (
    ARMS,
    TurnUnit,
    build_pair,
    pack_prefix,
    rank_units,
    request_for_arm,
    serialize_units,
    units_for_sessions,
)
from agents_memory.propmem_profiles import resolve_propmem_profile
from agents_memory.propmem_representation_ablation import prepare_reader


class CharacterEncoding:
    def encode(self, text, **kwargs):
        return list(text)


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(
        "neighbor_budget_runner", scripts / "run_propmem_neighbor_budget_ablation.py"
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
        f"session_{number}": RawSession(
            f"session_{number}",
            number - 1,
            f"day {number}",
            tuple(
                RawTurn(
                    index,
                    "Alice",
                    f"complete original fact {number}-{index} " + "word " * (index + 1),
                    f"D{number}:{index + 1}",
                )
                for index in range(3)
            ),
        )
        for number in range(1, 13)
    }
    navigation = {
        "seed_session_ids": [f"session_{number}" for number in range(1, 6)],
        "selected_session_ids": [f"session_{number}" for number in range(1, 7)],
    }
    return system, navigation


def anchor():
    return {
        "sample_id": "conv",
        "question_id": "conv:0:id",
        "question": "What fact did Alice say?",
        "ground_truth": "a fact",
        "predicted": "old answer",
        "category": 1,
        "category_name": "Factual",
        "f1": 0.0,
    }


def response():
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
                        "content": json.dumps({"answer": "a fact"}),
                    },
                }
            ],
        }
    )


def test_pools_are_disjoint_and_every_seed_turn_is_protected(source):
    system, navigation = source
    pair = build_pair(system, "What fact did Alice say?", navigation, CharacterEncoding())
    left, right = (pair[arm]["diagnostics"] for arm in ARMS)
    assert left["pool_session_ids"] == ["session_6"]
    assert set(right["pool_session_ids"]) == {f"session_{number}" for number in range(7, 13)}
    assert set(left["pool_session_ids"]).isdisjoint(right["pool_session_ids"])
    for value in pair.values():
        assert value["diagnostics"]["comparable"]
        by_id = {session.session_id: session for session in value["sessions"]}
        for seed in navigation["seed_session_ids"]:
            assert by_id[seed] == system.raw_sessions[seed]


def test_common_cap_is_available_minimum_and_never_exceeded(source):
    system, navigation = source
    pair = build_pair(system, "Alice original fact", navigation, CharacterEncoding())
    diagnostics = [pair[arm]["diagnostics"] for arm in ARMS]
    cap = min(2048, *(item["available_supplement_tokens"] for item in diagnostics))
    assert {item["shared_supplement_token_cap"] for item in diagnostics} == {cap}
    for arm in ARMS:
        item = pair[arm]["diagnostics"]
        assert item["supplement_tokens"] <= cap
        units = [
            TurnUnit(entry["session_id"], entry["turn_index"], "unused")
            for entry in item["extra_turn_ids"]
        ]
        assert len(serialize_units(system, units)) == item["supplement_tokens"]


def test_complete_turn_coordinates_and_original_text_are_preserved(source):
    system, navigation = source
    pair = build_pair(system, "original fact", navigation, CharacterEncoding())
    for value in pair.values():
        indices = [session.session_index for session in value["sessions"]]
        assert indices == sorted(indices)
        for session in value["sessions"]:
            original = system.raw_sessions[session.session_id]
            assert session.timestamp == original.timestamp
            for turn in session.turns:
                assert turn == next(t for t in original.turns if t.turn_index == turn.turn_index)
                assert turn.text in value["evidence"]


def test_empty_nonadjacent_pool_marks_both_arms_and_reuses_seed_input(source):
    system, navigation = source
    system.raw_sessions = {
        sid: value
        for sid, value in system.raw_sessions.items()
        if sid in navigation["selected_session_ids"]
    }
    pair = build_pair(system, "fact", navigation, CharacterEncoding())
    assert pair[ARMS[0]]["evidence"] == pair[ARMS[1]]["evidence"]
    for value in pair.values():
        diag = value["diagnostics"]
        assert not diag["comparable"] and "empty_pool" in diag["comparison_status"]
        assert diag["extra_turn_count"] == diag["supplement_tokens"] == 0
        assert len(value["sessions"]) == 5
    profile = resolve_propmem_profile("published_concurrent")
    request = request_for_arm(system, "fact", pair[ARMS[0]], profile)
    original, _ = prepare_reader(system, "fact", navigation, "raw_seed", [], profile)
    assert request == original


def test_oversized_top_turn_marks_no_comparison_instead_of_truncating(source):
    system, navigation = source
    pair = build_pair(system, "fact", navigation, CharacterEncoding(), max_supplement_tokens=1)
    for value in pair.values():
        diag = value["diagnostics"]
        assert not diag["comparable"]
        assert "top_complete_turn_exceeds_shared_cap" in diag["comparison_status"]
        assert diag["extra_turn_count"] == 0
    assert pair[ARMS[0]]["evidence"] == pair[ARMS[1]]["evidence"]


def test_prefix_packing_stops_before_overflow_without_skipping(source):
    system, _ = source
    session = system.raw_sessions["session_6"]
    system.raw_sessions[session.session_id] = replace(
        session,
        turns=(
            replace(session.turns[0], text="tiny"),
            replace(session.turns[1], text="very long " * 1000),
            replace(session.turns[2], text="also tiny"),
        ),
    )
    units = units_for_sessions(system, {"session_6"})
    cap = len(serialize_units(system, [units[0], units[2]]))
    chosen, used, stop = pack_prefix(system, units, cap, len)
    assert chosen == [units[0]] and used <= cap
    assert stop["turn_index"] == 1


def test_global_bm25_ranks_matches_then_stable_unmatched():
    units = [
        TurnUnit("session_1", 0, "ordinary"),
        TurnUnit("session_2", 0, "rare needle"),
        TurnUnit("session_3", 0, "different ordinary"),
    ]
    assert rank_units("What needle?", units) == [units[1], units[0], units[2]]
    assert rank_units("what is the", units) == units


def test_budget_cannot_silently_exceed_protocol(source):
    with pytest.raises(ValueError, match="2048"):
        build_pair(*source[:1], "question", source[1], CharacterEncoding(), 2049)


def test_empty_text_is_excluded_in_both_pools(source):
    system, _ = source
    for sid in ("session_6", "session_7"):
        original = system.raw_sessions[sid]
        system.raw_sessions[sid] = replace(original, turns=(replace(original.turns[0], text=""),))
    assert units_for_sessions(system, {"session_6", "session_7"}) == []


def test_parallel_identical_requests_share_one_completed_answer(runner, source, tmp_path):
    system, navigation = source
    pair = build_pair(system, "fact", navigation, CharacterEncoding())
    profile = resolve_propmem_profile("published_concurrent")
    request = request_for_arm(system, "fact", pair[ARMS[0]], profile)
    calls = []
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: (calls.append(kw), response())[1])
        )
    )
    cache = runner.AnswerCache(tmp_path, "identity", client, profile, {})
    with ThreadPoolExecutor(max_workers=2) as executor:
        values = list(executor.map(lambda _: cache.get("qid", request), range(2)))
    assert values[0] == values[1] and len(calls) == 1
    assert cache.get("qid", request) == values[0] and len(calls) == 1


def test_judge_retry_keeps_answer_and_every_row(runner, source, tmp_path):
    system, navigation = source
    profile = resolve_propmem_profile("published_concurrent")
    pair = build_pair(system, anchor()["question"], navigation, CharacterEncoding())
    value = pair[ARMS[0]]
    value["request"] = request_for_arm(system, anchor()["question"], value, profile)
    calls = []
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: (calls.append(kw), response())[1])
        )
    )
    answers = runner.AnswerCache(tmp_path, "identity", client, profile, {})

    class Grades:
        count = 0

        def get(self, *args):
            self.count += 1
            return {
                "judge_status": "error" if self.count == 1 else "ok",
                "judge_relevant": 1,
                "judge_complete": 1,
                "judge_accurate": 1,
                "judge_explanation": "retained",
            }, "test"

    grades = Grades()
    first = runner.run_question(anchor(), ARMS[0], value, answers, grades, tmp_path, "identity")
    second = runner.run_question(anchor(), ARMS[0], value, answers, grades, tmp_path, "identity")
    assert first["answer_status"] == "ok" and first["judge_status"] == "error"
    assert second["judge_status"] == "ok" and second["f1"] == 1
    assert first["question_id"] == second["question_id"] and len(calls) == 1


def test_token_summary_keeps_no_comparison_rows(runner, source):
    system, navigation = source
    normal = build_pair(system, "fact", navigation, CharacterEncoding())
    unavailable = build_pair(system, "fact", navigation, CharacterEncoding(), 1)
    summary = runner.token_summary({"first": normal, "second": unavailable})
    assert summary["all_questions"] == 2
    assert summary["comparable_questions"] == summary["no_comparison_questions"] == 1
    assert "not an exact token count" in summary["limitation"]
