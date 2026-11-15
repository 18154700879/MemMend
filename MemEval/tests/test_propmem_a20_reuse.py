import copy
import importlib.util
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory.propmem_quality import COMBINED, COMPLETENESS, POLICIES, PREMISE


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location("a20_reuse", scripts / "run_propmem_a20_reuse.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def grade(status="ok", passes=(1, 1, 1)):
    return {
        "judge_status": status,
        "judge_explanation": "Saved grade.",
        **dict(zip(("judge_relevant", "judge_complete", "judge_accurate"), passes, strict=True)),
    }


@pytest.fixture
def anchor():
    return {
        "question_id": "conv:1:abc",
        "sample_id": "conv",
        "question": "Where is the bone?",
        "ground_truth": "In Melanie's slipper",
        "predicted": "in my slipper",
        "category": 4,
        "f1": 4 / 7,
        "answer_status": "ok",
        **grade(passes=(1, 0, 0)),
        "answer_diagnostics": {"premise_guard": {"review_status": "kept"}},
    }


def diagnostics(status="accepted"):
    return {
        "status": status,
        "decision": "EDIT",
        "calls": [],
        "proposal": {"issue": "speaker_reference"},
    }


def test_same_a19_answer_reuses_even_a_failing_grade(runner, anchor):
    row = runner.score_result(anchor, anchor, anchor["predicted"], diagnostics(), None)
    assert row["judge_reuse_source"] == "a19" and row["judge_reused"]
    assert all(row[key] == anchor[key] for key in runner.SCORE_FIELDS)
    assert (
        row["answer_diagnostics"]["premise_guard"] == anchor["answer_diagnostics"]["premise_guard"]
    )
    assert "quality_review" not in anchor["answer_diagnostics"]
    assert not runner.needs_retry(row)


def test_exact_a18_restore_reuses_its_original_grade(runner, anchor):
    previous = {**anchor, "predicted": "in Melanie's slipper", "f1": 1.0, **grade()}
    row = runner.score_result(anchor, previous, previous["predicted"], diagnostics(), None)
    assert row["judge_reuse_source"] == "a18"
    assert all(row[key] == previous[key] for key in runner.SCORE_FIELDS)


def test_a19_score_has_priority_when_both_ancestor_answers_match(runner, anchor):
    previous = {**anchor, **grade()}
    row = runner.score_result(anchor, previous, anchor["predicted"], diagnostics(), None)
    assert row["judge_complete"] == 0 and row["judge_reuse_source"] == "a19"


def test_parallel_variants_share_one_successful_judge_call(runner, tmp_path):
    calls = []

    def judge(*args):
        calls.append(args)
        return grade(passes=(0, 0, 0))

    cache = runner.GradeCache(tmp_path, "identity", judge)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(lambda _: cache.get("qid", "question", "gold", "answer"), range(8))
        )
    assert len(calls) == 1
    assert sum(origin == "new_judge" for _, origin in results) == 1
    assert all(result["judge_complete"] == 0 for result, _ in results)
    restarted = runner.GradeCache(tmp_path, "identity", lambda *args: pytest.fail("rejudged"))
    assert restarted.get("qid", "question", "gold", "answer")[1] == "a20_shared"


def test_grade_cache_binds_question_reference_answer_and_identity(runner, tmp_path):
    calls = []

    def judge(*args):
        calls.append(args)
        return grade()

    cache = runner.GradeCache(tmp_path, "first", judge)
    for values in [
        ("qid", "q", "g", "a"),
        ("qid", "q2", "g", "a"),
        ("qid", "q", "g2", "a"),
        ("qid", "q", "g", "a2"),
    ]:
        cache.get(*values)
    assert len(calls) == 4
    changed_identity = runner.GradeCache(tmp_path, "second", judge)
    with pytest.raises(ValueError, match="identity mismatch"):
        changed_identity.get("qid", "q", "g", "a")
    path = next((tmp_path / "judge_cache").glob("*.json"))
    saved = json.loads(path.read_text())
    saved["value"]["judge_complete"] = 0
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="modified"):
        runner.a19.checked_checkpoint(path, "first", saved["question_id"])


def test_only_failed_grades_retry(runner, tmp_path):
    responses = [grade("error", (None, None, None)), grade(passes=(0, 0, 0))]
    cache = runner.GradeCache(tmp_path, "identity", lambda *args: responses.pop(0))
    assert cache.get("qid", "question", "gold", "answer")[0]["judge_status"] == "error"
    assert not list((tmp_path / "judge_cache").glob("*.json"))
    assert cache.get("qid", "question", "gold", "answer")[0]["judge_status"] == "ok"
    assert cache.get("qid", "question", "gold", "answer")[1] == "a20_shared"
    assert not responses


def test_successful_reader_is_reused_when_judge_fails(runner, anchor, tmp_path, monkeypatch):
    review_calls = []

    def review(*args, **kwargs):
        review_calls.append(args)
        return "in Melanie's slipper", diagnostics()

    monkeypatch.setattr(runner, "review_quality", review)
    monkeypatch.setattr(runner.a19.paired, "capture_reader_client", lambda client, *args: client)
    responses = [grade("error", (None, None, None)), grade()]
    cache = runner.GradeCache(tmp_path, "identity", lambda *args: responses.pop(0))
    profile = SimpleNamespace(reader_model="reader", answer=object())
    kwargs = dict(
        anchor=anchor,
        previous=anchor,
        system=object(),
        client=object(),
        profile=profile,
        policy=POLICIES[COMPLETENESS],
        output=tmp_path / "variant",
        identity_sha="identity",
        grades=cache,
    )
    first = runner.run_question(**kwargs)
    assert runner.needs_retry(first)
    second = runner.run_question(**kwargs)
    assert not runner.needs_retry(second)
    assert runner.run_question(**kwargs) == second
    assert len(review_calls) == 1 and not responses
    assert anchor["ground_truth"] not in [arg for arg in review_calls[0] if isinstance(arg, str)]


def test_failed_review_is_retried_even_if_fallback_grade_is_ok(
    runner, anchor, tmp_path, monkeypatch
):
    states = [
        (anchor["predicted"], diagnostics("request_error")),
        (anchor["predicted"], diagnostics("kept")),
    ]
    monkeypatch.setattr(runner, "review_quality", lambda *args, **kwargs: states.pop(0))
    monkeypatch.setattr(runner.a19.paired, "capture_reader_client", lambda client, *args: client)
    kwargs = dict(
        anchor=anchor,
        previous=anchor,
        system=object(),
        client=object(),
        profile=SimpleNamespace(reader_model="reader", answer=object()),
        policy=POLICIES[COMPLETENESS],
        output=tmp_path,
        identity_sha="id",
        grades=None,
    )
    assert runner.needs_retry(runner.run_question(**kwargs))
    assert not list((tmp_path / "answer_checkpoints").glob("*.json"))
    assert not runner.needs_retry(runner.run_question(**kwargs))
    assert not states


def api_response(value, finish="stop"):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(value)),
                    finish_reason=finish,
                )
            ]
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_judge_prompt_and_request_are_fixed_despite_profile_env(runner, monkeypatch):
    monkeypatch.setenv("PROPMEM_PROFILE", "published_concurrent")
    client, calls = api_response(
        {"relevant": 1, "complete": 0, "accurate": 1, "explanation": "Gap."}
    )
    result = runner.fixed_judge("q", "expected", "predicted", client, "gpt-5.2")
    assert result["judge_status"] == "ok"
    request = calls[0]
    assert request["model"] == "gpt-5.2" and request["max_completion_tokens"] == 512
    assert "temperature" not in request and request["response_format"] == {"type": "json_object"}
    assert request["messages"] == [
        {
            "role": "user",
            "content": runner.evaluation.JUDGE_PROMPT.format(
                query="q",
                expected="expected",
                retrieved="predicted",
            ),
        }
    ]


def test_empty_gold_refusal_uses_original_automatic_rule(runner):
    result = runner.fixed_judge("q", "", "None", object(), "gpt-5.2")
    assert result["judge_status"] == "ok"
    assert all(result[key] == 1 for key in runner.a19.paired.JUDGE_KEYS)


@pytest.mark.parametrize(
    "result,finish",
    [
        ({"relevant": 1, "complete": 1}, "stop"),
        ({"relevant": 1, "complete": True, "accurate": 1, "explanation": "x"}, "stop"),
        ({"relevant": 1, "complete": 1, "accurate": 1, "explanation": "x"}, "length"),
        ([1, 1, 1], "stop"),
    ],
)
def test_invalid_or_truncated_judge_is_error_not_successful_zero(runner, result, finish):
    client, _ = api_response(result, finish)
    result = runner.fixed_judge("q", "expected", "predicted", client, "gpt-5.2")
    assert result["judge_status"] == "error"
    assert all(result[key] is None for key in runner.a19.paired.JUDGE_KEYS)


def report(runner, f1, judge, tokens=0):
    return {
        "n_selected": 10,
        "n_recorded": 10,
        "retryable_rows": 0,
        "candidate": {runner.F1: f1, runner.JUDGE: judge, "n_judged": 10},
        "review_usage_diagnostic_only": {"total_tokens": tokens},
    }


def test_selection_keeps_f1_floor_and_ignores_token_cost(runner):
    baseline = {runner.F1: 0.626, runner.JUDGE: 0.8095}
    reports = {
        "expensive": report(runner, 0.64, 0.825, 10**12),
        "cheap": report(runner, 0.63, 0.83, 1),
        "f1_regression": report(runner, 0.62, 0.85),
        "judge_regression": report(runner, 0.68, 0.80),
    }
    selected = runner.select_variant(baseline, reports)
    assert selected["preferred_on_this_selection"] == "expensive"
    assert selected["eligible_variants"] == ["expensive", "cheap"]
    assert not selected["tokens_in_selection"] and not selected["full_benchmark_target_met"]
    assert runner.select_variant(baseline, reports, full_benchmark=True)[
        "full_benchmark_target_met"
    ]


def test_incomplete_runs_cannot_be_selected_and_no_metric_sum_is_used(runner):
    baseline = {runner.F1: 0.626, runner.JUDGE: 0.8095}
    partial = report(runner, 0.8, 0.9)
    partial["n_recorded"] = 9
    failed = copy.deepcopy(partial)
    failed["n_recorded"] = 10
    failed["retryable_rows"] = 1
    selected = runner.select_variant(baseline, {"partial": partial, "failed": failed})
    assert selected["preferred_on_this_selection"] == runner.a19.A19_NAME
    assert not selected["eligible_variants"]
    assert selected["f1_plus_judge_is_not_an_official_total"]


def test_no_observed_gain_retains_baseline(runner):
    baseline = {runner.F1: 0.626, runner.JUDGE: 0.8095}
    selected = runner.select_variant(baseline, {"same": report(runner, 0.626, 0.8095)})
    assert selected["preferred_on_this_selection"] == runner.a19.A19_NAME
    assert not selected["improving_variants"]


def test_parallel_ablation_reuses_each_component_answer_and_grade(
    runner, anchor, tmp_path, monkeypatch
):
    calls = []

    def review(system, question, candidate, previous, client, model, behavior, policy, **kwargs):
        calls.append(policy.name)
        if policy.name == PREMISE:
            return candidate, {"status": "kept", "decision": "KEEP", "calls": []}
        assert policy.name == COMPLETENESS
        return "in Melanie's slipper", diagnostics()

    monkeypatch.setattr(runner, "review_quality", review)
    monkeypatch.setattr(runner.a19.paired, "capture_reader_client", lambda client, *args: client)
    judge_calls = []

    def judge(*args):
        judge_calls.append(args)
        return grade()

    cache = runner.GradeCache(tmp_path, "id", judge)
    locks = {(name, anchor["question_id"]): threading.Lock() for name in POLICIES}

    def run(name):
        return runner.run_question(
            anchor,
            anchor,
            object(),
            object(),
            SimpleNamespace(reader_model="reader", answer=object()),
            POLICIES[name],
            tmp_path / name,
            "id",
            cache,
            locks,
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {name: executor.submit(run, name) for name in (COMBINED, COMPLETENESS, PREMISE)}
        rows = {name: future.result() for name, future in futures.items()}
    assert sorted(calls) == sorted([PREMISE, COMPLETENESS])
    assert len(judge_calls) == 1
    assert rows[COMBINED]["predicted"] == rows[COMPLETENESS]["predicted"]
    assert rows[COMBINED]["judge_complete"] == rows[COMPLETENESS]["judge_complete"]
    assert (
        rows[COMBINED]["answer_diagnostics"]["quality_review"]["selected_component"] == COMPLETENESS
    )


def test_combined_stops_after_a_validated_premise_restore(runner, anchor, tmp_path, monkeypatch):
    previous = {**anchor, "predicted": "in Melanie's slipper", "f1": 1.0, **grade()}
    anchor = {**anchor, "predicted": "None", "f1": 0.0}
    calls = []

    def review(*args, **kwargs):
        calls.append(args[-1].name)
        return previous["predicted"], {"status": "accepted", "decision": "RESTORE", "calls": []}

    monkeypatch.setattr(runner, "review_quality", review)
    monkeypatch.setattr(runner.a19.paired, "capture_reader_client", lambda client, *args: client)
    row = runner.run_question(
        anchor,
        previous,
        object(),
        object(),
        SimpleNamespace(reader_model="reader", answer=object()),
        POLICIES[COMBINED],
        tmp_path / COMBINED,
        "id",
        None,
    )
    assert calls == [PREMISE]
    assert row["predicted"] == previous["predicted"]
    assert row["judge_reuse_source"] == "a18"
