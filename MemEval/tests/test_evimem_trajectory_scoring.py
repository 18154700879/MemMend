from types import SimpleNamespace

import pytest

from agents_memory import evimem_trajectory_scoring as scoring


def reply(text, finish='stop'):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,
        message=SimpleNamespace(content=text, refusal=None))])


def factory(responses, requests):
    def build(attempt):
        def create(**request):
            requests.append((attempt, request))
            value = responses[attempt - 1]
            if isinstance(value, Exception):
                raise value
            return value
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return build


@pytest.mark.parametrize('spec,answer,reference', [
    ('mc_choice_match', 'B', 'B'),
    ('mc_choice_set_match', 'B and A', 'A,B'),
    ('norm_phrase_set_match', 'The form has alpha and beta.', 'beta;alpha'),
    ('norm_phrase_set_match_ordered', 'beta alpha', 'alpha;beta'),
    ('norm_phrase_set_match|separators=,;', 'red blue', 'red;blue'),
])
def test_rule_parity_without_judge(spec, answer, reference):
    native = scoring.native_module()
    expected = native.score_to_bool(native.eval_from_spec(spec, answer, reference))
    result = scoring.score_answer('Question', answer, reference, spec)
    assert result['correct'] == expected
    assert result['judge_attempts'] == 0


@pytest.mark.parametrize('name,builder', [
    ('llm_abstention_checker', '_build_abstention_judge_messages'),
    ('llm_gotchas_checker', '_build_gotchas_judge_messages'),
])
def test_exact_native_rubric_and_final_answer_parity(name, builder):
    requests = []
    result = scoring.score_answer('Question?', 'Final answer', 'Reference', name,
        factory([reply('{"label":0,"reason":"wrong"}')], requests))
    assert result['correct'] is False and len(requests) == 1
    request = requests[0][1]
    expected = getattr(scoring.native_module(), builder)(question_text='Question?',
        reference_answer='Reference', model_full_response='\\boxed{Final answer}',
        model_final_answer='Final answer')
    assert request['messages'] == expected
    assert request['reasoning_effort'] == 'medium'
    assert request['max_completion_tokens'] == 2048
    assert 'temperature' not in request and 'top_p' not in request


@pytest.mark.parametrize('invalid', ['unparseable', '{"label":[]}', '{"label":{}}'])
def test_retry_only_invalid_and_retain_identical_prompt(invalid):
    requests = []
    result = scoring.score_answer('Q', 'A', 'R', 'llm_gotchas_checker', factory([
        reply(invalid), reply('{"label":1,"reason":"ok"}')], requests))
    assert result['correct'] is True and result['judge_attempts'] == 2
    assert requests[0][1] == requests[1][1]


def test_transport_failure_never_becomes_zero_or_hidden_retry():
    requests = []
    with pytest.raises(ConnectionError):
        scoring.score_answer('Q', 'A', 'R', 'llm_gotchas_checker',
            factory([ConnectionError('synthetic')], requests))
    assert len(requests) == 1


def test_unknown_is_incorrect_even_if_native_llm_label_is_one():
    requests = []
    result = scoring.score_answer('Q', 'UNKNOWN', 'R', 'llm_abstention_checker',
        factory([reply('{"label":1,"reason":"yes"}')], requests))
    assert result['is_unknown'] and not result['correct'] and len(requests) == 1


def test_truncation_is_pending_after_declared_attempts():
    requests = []
    with pytest.raises(scoring.ScoreResponseError):
        scoring.score_answer('Q', 'A', 'R', 'llm_gotchas_checker', factory([
            reply('{"label":1}', 'length'), reply('', 'length')], requests))
    assert len(requests) == 2


def test_missing_answer_is_not_scored():
    with pytest.raises(ValueError, match='missing_answer'):
        scoring.score_answer('Q', '', 'R', 'mc_choice_match')
