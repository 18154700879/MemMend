import copy
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_neighbor_budget_ablation import ARMS, build_pair, request_for_arm
from agents_memory.propmem_profiles import resolve_propmem_profile


@pytest.fixture(scope="module")
def auditor():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(
        "neighbor_budget_audit", scripts / "audit_propmem_neighbor_budget_ablation.py"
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
        f"session_{index}": RawSession(
            f"session_{index}",
            index - 1,
            f"day {index}",
            (
                RawTurn(0, "Alice", f"a complete fact {index}", f"D{index}:1"),
                RawTurn(1, "Bob", f"another complete fact {index}", f"D{index}:2"),
            ),
        )
        for index in range(1, 9)
    }
    navigation = {
        "seed_session_ids": [f"session_{index}" for index in range(1, 6)],
        "selected_session_ids": [f"session_{index}" for index in range(1, 7)],
    }
    encoding = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    pair = build_pair(system, "What fact did Alice say?", navigation, encoding)
    profile = resolve_propmem_profile("published_concurrent")
    for value in pair.values():
        request = request_for_arm(system, "What fact did Alice say?", value, profile)
        value["request"] = request
        value["diagnostics"]["request_sha256"] = content_hash(request)
    return system, navigation, pair, profile


def base_row():
    return {
        "question_id": "conv:0:id",
        "sample_id": "conv",
        "question": "What fact did Alice say?",
        "ground_truth": "a fact",
        "predicted": "old answer",
        "category": 1,
        "category_name": "Factual",
        "answer_status": "ok",
        "judge_status": "ok",
        "f1": 0.0,
        "judge_relevant": 0,
        "judge_complete": 0,
        "judge_accurate": 0,
        "judge_explanation": "old grade",
        "judge_reuse_source": "exact_frozen_answer",
    }


def response(judge=False):
    content = (
        {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "matches"}
        if judge
        else {"answer": "a fact"}
    )
    return ChatCompletion.model_validate(
        {
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-5.2-2025-12-11" if judge else "gpt-4.1-mini-2025-04-14",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(content),
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
    )


def client_with(value):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: value))
    )


@pytest.fixture
def recorded(auditor, source, tmp_path):
    runner = auditor.runner
    _, _, pair, profile = source
    client = client_with(response())
    answers = runner.AnswerCache(tmp_path, "identity", client, profile, {})

    def grade(qid, question, expected, answer):
        captured = runner.representation.StageClient(
            client_with(response(judge=True)),
            tmp_path,
            "identity",
            "neighbor_judge",
            content_hash([qid, answer]),
        )
        return runner.a20.fixed_judge(question, expected, answer, captured, profile.judge_model)

    grades = runner.ExactGrades(tmp_path, "identity", grade, [base_row()], [], {})
    row = runner.run_question(
        base_row(), ARMS[0], pair[ARMS[0]], answers, grades, tmp_path, "identity"
    )
    return row, pair[ARMS[0]], profile, tmp_path


def test_rebuilt_pair_preserves_five_full_seeds_and_complete_turns(auditor, source):
    system, navigation, pair, _ = source
    auditor.verify_source_pair(system, navigation, pair)


def test_truncated_seed_is_rejected(auditor, source):
    system, navigation, pair, _ = source
    first = pair[ARMS[0]]["sessions"][0]
    pair[ARMS[0]]["sessions"][0] = replace(first, turns=first.turns[:1])
    with pytest.raises(ValueError, match="protected seed was truncated"):
        auditor.verify_source_pair(system, navigation, pair)


def test_cross_pool_and_over_budget_are_rejected(auditor, source):
    system, navigation, pair, _ = source
    bad = copy.deepcopy(pair)
    bad[ARMS[0]]["diagnostics"]["pool_session_ids"].append("session_7")
    with pytest.raises(ValueError, match="pool differs"):
        auditor.verify_source_pair(system, navigation, bad)
    bad = copy.deepcopy(pair)
    bad[ARMS[0]]["diagnostics"]["supplement_tokens"] = 99999
    with pytest.raises(ValueError, match="exceeds"):
        auditor.verify_source_pair(system, navigation, bad)


def test_changed_coordinates_are_rejected(auditor, source):
    system, navigation, pair, _ = source
    pair[ARMS[0]]["diagnostics"]["extra_turn_ids"][0]["turn_index"] = 99
    with pytest.raises(ValueError, match="coordinates"):
        auditor.verify_source_pair(system, navigation, pair)


@pytest.mark.parametrize("corruption", ["duplicate", "missing", "reference", "nan", "status"])
def test_output_inventory_rejects_invalid_results(auditor, corruption):
    anchor = base_row()
    rows = [copy.deepcopy(anchor)]
    if corruption == "duplicate":
        rows *= 2
    elif corruption == "missing":
        rows = []
    elif corruption == "reference":
        rows[0]["ground_truth"] = "edited reference"
    elif corruption == "nan":
        rows[0]["f1"] = float("nan")
    else:
        rows[0]["judge_status"] = "error"
    with pytest.raises(ValueError):
        auditor.row_inventory(rows, [anchor])


def test_actual_response_and_scores_replay_without_network(auditor, recorded):
    row, prepared, profile, output = recorded
    auditor.row_inventory([row], [base_row()])
    _, reader_key, reader_call = auditor.verify_answer(
        output, "identity", row, prepared, profile, {}
    )
    _, judge_key, judge_call = auditor.verify_grade(output, "identity", row, profile, {})
    report = auditor.audit_trace_inventory(
        output, "identity", {reader_key: reader_call, judge_key: judge_call}
    )
    assert report["unique_consumed_calls"] == 2
    assert report["recorded_completion_calls"] == {"neighbor_reader:ok": 1, "neighbor_judge:ok": 1}


def test_answer_cannot_differ_from_saved_response(auditor, recorded):
    row, prepared, profile, output = recorded
    row["predicted"] = "invented answer"
    with pytest.raises(ValueError, match="Answer checkpoint differs"):
        auditor.verify_answer(output, "identity", row, prepared, profile, {})


def test_grade_cannot_differ_from_successful_judge_cache(auditor, recorded):
    row, _, profile, output = recorded
    row["judge_complete"] = 0
    with pytest.raises(ValueError, match="Final Judge score differs"):
        auditor.verify_grade(output, "identity", row, profile, {})


def test_exact_frozen_grade_reuse_requires_identical_answer(auditor, tmp_path):
    row = base_row()
    profile = resolve_propmem_profile("published_concurrent")
    bank = auditor.frozen_grade_bank([row], [], {})
    _, key, call = auditor.verify_grade(tmp_path, "identity", row, profile, bank)
    assert key is None and call is None
    row = {**row, "predicted": "a different answer"}
    with pytest.raises(ValueError, match="Unknown Judge origin"):
        auditor.verify_grade(tmp_path, "identity", row, profile, bank)


def test_correct_refusal_uses_no_judge_response(auditor, tmp_path):
    profile = resolve_propmem_profile("published_concurrent")
    row = {
        **base_row(),
        "ground_truth": "",
        "predicted": "None",
        "judge_reuse_source": "automatic_refusal",
    }
    grade = auditor.replay_judge(row, profile)
    row.update(grade)
    key = content_hash([row["question_id"], row["question"], row["ground_truth"], row["predicted"]])
    auditor.runner.a20.a19.checkpoint(
        tmp_path / "judge_cache" / f"{key}.json", "identity", key, grade
    )
    assert auditor.verify_grade(tmp_path, "identity", row, profile, {})[1:] == (None, None)
    row["judge_reuse_source"] = "new_judge"
    with pytest.raises(ValueError, match="incorrectly claims a new Judge"):
        auditor.verify_grade(tmp_path, "identity", row, profile, {})


def test_unbound_trace_is_rejected(auditor, recorded):
    row, prepared, profile, output = recorded
    _, reader_key, reader_call = auditor.verify_answer(
        output, "identity", row, prepared, profile, {}
    )
    _, judge_key, judge_call = auditor.verify_grade(output, "identity", row, profile, {})
    extra = copy.deepcopy(reader_call)
    extra["metadata"]["question_id"] = "different question"
    atomic_write_json(output / "call_traces" / "unbound.json", extra)
    with pytest.raises(ValueError, match="expected final request"):
        auditor.audit_trace_inventory(
            output, "identity", {reader_key: reader_call, judge_key: judge_call}
        )


def test_partial_run_cannot_be_marked_verified(auditor, tmp_path):
    atomic_write_json(tmp_path / "manifest.json", {"status": "running"})
    with pytest.raises(ValueError, match="not complete"):
        auditor.audit(tmp_path, tmp_path / "data.json", tmp_path / "navigation.json")
    assert not (tmp_path / "neighbor_budget_verification.json").exists()


def test_summary_roundoff_is_tolerated_but_missing_fields_are_not(auditor):
    auditor.equivalent({"score": 0.3}, {"score": 0.1 + 0.2}, "summary")
    with pytest.raises(ValueError, match="inventory"):
        auditor.equivalent({"score": 0.3}, {"score": 0.3, "count": 1}, "summary")
