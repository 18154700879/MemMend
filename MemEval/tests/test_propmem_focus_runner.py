import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope='module')
def runner():
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    spec = importlib.util.spec_from_file_location('focus_runner',
                                                scripts / 'run_propmem_focus_mechanisms.py')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def anchor():
    return {
        'question_id': 'conv:1:hash', 'sample_id': 'conv', 'question': 'Who owns this?',
        'ground_truth': 'Caroline', 'predicted': 'Caroline', 'category': 4,
        'f1': 1., 'answer_status': 'ok', 'judge_status': 'ok',
        'judge_relevant': 1, 'judge_complete': 1, 'judge_accurate': 1,
        'judge_explanation': 'Original grade', 'answer_diagnostics': {},
    }


def score(ok):
    return {
        'judge_status': 'ok' if ok else 'error', 'judge_explanation': 'grade',
        'judge_relevant': 0 if ok else None, 'judge_complete': 0 if ok else None,
        'judge_accurate': 0 if ok else None,
    }


def invoke(runner, tmp_path, grades):
    row = anchor()
    return runner.run_question(
        row, copy.deepcopy(row), object(), object(),
        SimpleNamespace(reader_model='gpt-4.1-mini', answer=SimpleNamespace(temperature=.1)),
        'random_focus', {}, tmp_path, 'identity', grades,
    )


def test_judge_retry_and_completed_resume_never_regenerate_answer(runner, monkeypatch, tmp_path):
    reviews, judgements = [], []

    def review(*args, **kwargs):
        reviews.append(1)
        return 'None', {'status': 'accepted', 'calls': [], 'decision': 'ABSTAIN'}

    def judge(*args):
        judgements.append(1)
        return score(len(judgements) > 1)

    monkeypatch.setattr(runner, 'review_mechanism', review)
    cache = runner.ExactGrades(tmp_path, 'identity', judge, [])
    first = invoke(runner, tmp_path, cache)
    assert first['judge_status'] == 'error'
    second = invoke(runner, tmp_path, cache)
    assert second['judge_status'] == 'ok'
    assert second['predicted'] == 'None'
    third = invoke(runner, tmp_path, cache)
    assert third == second
    assert len(reviews) == 1 and len(judgements) == 2


def test_request_retry_resumes_only_completed_calls(runner, monkeypatch, tmp_path):
    histories = []

    def review(*args, prior_calls=(), on_call=None, **kwargs):
        histories.append(copy.deepcopy(prior_calls))
        if not prior_calls:
            on_call({'stage': 'proposal_1', 'prompt_sha256': 'frozen'})
            return args[2], {'status': 'request_error', 'calls': []}
        assert prior_calls == [{'stage': 'proposal_1', 'prompt_sha256': 'frozen'}]
        return args[2], {'status': 'kept', 'calls': prior_calls}

    monkeypatch.setattr(runner, 'review_mechanism', review)
    cache = runner.ExactGrades(tmp_path, 'identity',
                              lambda *args: pytest.fail('unchanged answer rejudged'), [])
    first = invoke(runner, tmp_path, cache)
    assert runner.a20.needs_retry(first)
    assert not list((tmp_path / 'answer_checkpoints').glob('*.json'))
    second = invoke(runner, tmp_path, cache)
    assert not runner.a20.needs_retry(second)
    assert len(histories) == 2 and histories[0] == []
    assert second['judge_reuse_source'] == 'a19'
