import threading
import time

import pytest

from agents_memory.systems import _helpers


def _conversation(count=6):
    return {
        "sample_id": "conv-test",
        "qa": [
            {
                "question": f"q{i}",
                "answer": f"a{i}",
                "category": 1,
                "question_id": f"id-{i}",
            }
            for i in range(count)
        ],
    }


@pytest.mark.parametrize("concurrency", [1, 3])
@pytest.mark.parametrize("async_answer", [False, True])
def test_duplicate_text_uses_its_own_question_id(concurrency, async_answer):
    conv = _conversation(3)
    for qa in conv["qa"]:
        qa["question"] = "same repeated question"
    sources = {"id-0": "a0", "id-1": "a1", "id-2": "a2"}
    def answer(question, *, question_id):
        assert question == "same repeated question"
        # Only text and ID reach the answer callback, never gold or category.
        return sources[question_id]
    async def answer_async(question, *, question_id):
        return answer(question, question_id=question_id)
    rows = _helpers._qa_results(
        conv, answer_async if async_answer else answer, False,
        answer_concurrency=concurrency, answer_with_question_id=True,
    )
    assert [r["question_id"] for r in rows] == list(sources)
    assert [r["predicted"] for r in rows] == list(sources.values())
    assert all(r["f1"] == 1.0 for r in rows)


def test_serial_answers_do_not_overlap():
    active = 0
    max_active = 0

    def answer(question):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        time.sleep(0.001)
        active -= 1
        return f"a{question[1:]}"

    results = _helpers._qa_results(
        _conversation(), answer, False, answer_concurrency=1
    )

    assert max_active == 1
    assert [row["question"] for row in results] == [f"q{i}" for i in range(6)]


def test_parallel_answers_are_bounded_and_source_ordered(monkeypatch):
    active = 0
    max_active = 0
    lock = threading.Lock()

    def answer(question):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.01 * (6 - int(question[1:])))
        with lock:
            active -= 1
        return f"a{question[1:]}"

    results = _helpers._qa_results(
        _conversation(), answer, False, answer_concurrency=3
    )

    assert 1 < max_active <= 3
    assert [row["question"] for row in results] == [f"q{i}" for i in range(6)]
    assert all(row["f1"] == 1.0 for row in results)


def test_structured_answer_preserves_diagnostics_but_judges_only_answer(monkeypatch):
    judged = []

    def judge(question, expected, predicted):
        judged.append((question, expected, predicted))
        return {"judge_status": "ok"}

    monkeypatch.setattr(_helpers, "evaluate_with_judge", judge)
    results = _helpers._qa_results(
        _conversation(1),
        lambda _question: {
            "answer": "a0",
            "answer_diagnostics": {"seed_session_ids": ["session_1"]},
        },
        True,
    )

    assert results[0]["predicted"] == "a0"
    assert results[0]["answer_diagnostics"] == {
        "seed_session_ids": ["session_1"]
    }
    assert judged == [("q0", "a0", "a0")]


def test_parallel_answers_keep_judges_serial_and_ordered(monkeypatch):
    judge_questions = []
    judge_active = 0
    max_judge_active = 0

    def judge(question, expected, predicted):
        nonlocal judge_active, max_judge_active
        judge_active += 1
        max_judge_active = max(max_judge_active, judge_active)
        judge_questions.append(question)
        judge_active -= 1
        return {"judge_status": "ok"}

    monkeypatch.setattr(_helpers, "evaluate_with_judge", judge)
    results = _helpers._qa_results(
        _conversation(),
        lambda question: f"a{question[1:]}",
        True,
        answer_concurrency=3,
    )

    assert judge_questions == [f"q{i}" for i in range(6)]
    assert max_judge_active == 1
    assert all(row["judge_status"] == "ok" for row in results)


def test_parallel_reader_failures_are_not_judged(monkeypatch):
    judged = []
    callbacks = []

    def answer(question):
        if question == "q2":
            raise RuntimeError("reader failed")
        return f"a{question[1:]}"

    def judge(question, _expected, _predicted):
        judged.append(question)
        return {"judge_status": "ok"}

    monkeypatch.setattr(_helpers, "evaluate_with_judge", judge)
    results = _helpers._qa_results(
        _conversation(4),
        answer,
        True,
        answer_concurrency=2,
        judge_concurrency=2,
        on_result=lambda row: callbacks.append(row["question_id"]),
    )
    assert "q2" not in judged
    assert results[2]["answer_status"] == "error"
    assert set(callbacks) == {"id-0", "id-1", "id-2", "id-3"}


def test_parallel_judges_are_bounded_and_results_source_ordered(monkeypatch):
    active = 0
    max_active = 0
    lock = threading.Lock()

    def judge(question, _expected, _predicted):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.01 * (6 - int(question[1:])))
        with lock:
            active -= 1
        return {"judge_status": "ok"}

    monkeypatch.setattr(_helpers, "evaluate_with_judge", judge)
    results = _helpers._qa_results(
        _conversation(),
        lambda question: f"a{question[1:]}",
        True,
        answer_concurrency=3,
        judge_concurrency=3,
    )
    assert 1 < max_active <= 3
    assert [row["question"] for row in results] == [f"q{i}" for i in range(6)]


def test_parallel_answer_failure_keeps_source_position():
    def answer(question):
        if question == "q2":
            raise RuntimeError("reader failed")
        return f"a{question[1:]}"

    results = _helpers._qa_results(
        _conversation(), answer, False, answer_concurrency=3
    )

    assert results[2]["question"] == "q2"
    assert results[2]["answer_status"] == "error"
    assert results[2]["f1"] is None
    assert results[3]["answer_status"] == "ok"


def test_result_callback_receives_ordered_rows_with_question_ids(monkeypatch):
    callbacks = []
    monkeypatch.setattr(
        _helpers,
        "evaluate_with_judge",
        lambda *_args: {"judge_status": "ok"},
    )
    results = _helpers._qa_results(
        _conversation(3),
        lambda question: f"a{question[1:]}",
        True,
        answer_concurrency=2,
        on_result=lambda row: callbacks.append(dict(row)),
    )
    assert [row["question_id"] for row in callbacks] == ["id-0", "id-1", "id-2"]
    assert callbacks == results
    assert all(row["judge_status"] == "ok" for row in callbacks)


def test_result_callback_receives_answer_error():
    callbacks = []

    def answer(_question):
        raise RuntimeError("failed")

    results = _helpers._qa_results(
        _conversation(1), answer, False, on_result=callbacks.append
    )
    assert callbacks == results
    assert callbacks[0]["question_id"] == "id-0"
    assert callbacks[0]["answer_status"] == "error"


def test_judge_concurrency_must_be_positive():
    try:
        _helpers._qa_results(
            _conversation(), lambda question: question, False, judge_concurrency=0
        )
    except ValueError as err:
        assert str(err) == "judge_concurrency must be a positive integer"
    else:
        raise AssertionError("Expected invalid concurrency to fail")


def test_answer_concurrency_must_be_positive():
    try:
        _helpers._qa_results(
            _conversation(), lambda question: question, False, answer_concurrency=0
        )
    except ValueError as err:
        assert str(err) == "answer_concurrency must be a positive integer"
    else:
        raise AssertionError("Expected invalid concurrency to fail")
