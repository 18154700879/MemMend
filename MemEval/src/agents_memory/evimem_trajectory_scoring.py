"""Native LongMemEval-V2 grading with caller-owned, recorded model transport.

Inference never imports this module. Native rubric, eval-spec parsing and label
parsing are kept unchanged in an isolated module per grading call; only client
creation is replaced. This removes hidden SDK retries without changing grading.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

NATIVE_ROOT = Path('/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway')
NATIVE_FILE = NATIVE_ROOT / 'evaluation/qa_eval_metrics.py'
NATIVE_SHA256 = '41a9e09c741578117459a2bbdf23be69cd493ceffd98931a3d4efafb9cfb475c'
LLM_NAMES = {'llm_abstention_checker', 'llm_gotchas_checker'}
RULE_NAMES = {'norm_phrase_set_match', 'norm_phrase_set_match_ordered',
              'mc_choice_match', 'mc_choice_set_match'}


class ScoreResponseError(ValueError):
    """A complete, parseable judge response has not yet been obtained."""


def native_module():
    if hashlib.sha256(NATIVE_FILE.read_bytes()).hexdigest() != NATIVE_SHA256:
        raise ValueError('native_lmev2_grader_changed')
    root = str(NATIVE_ROOT)
    if root not in sys.path:
        sys.path.append(root)
    spec = importlib.util.spec_from_file_location('_isolated_evimem_lmev2_grader', NATIVE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_answer(question, answer, reference, eval_spec, client_factory=None, *,
                 model='gpt-5.2', reasoning_effort='medium', max_output_tokens=2048):
    """Return native binary correctness and which recorded attempts were used.

    ``client_factory(attempt)`` supplies an instrumented client for attempt 1/2.
    It is never called for deterministic metrics. Reattempt only a truncated,
    refused or unparseable judgment, with identical prompts and settings; network
    and integrity errors propagate as pending work, never incorrect answers.
    """
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError('cannot_score_missing_answer')
    native = native_module()
    name = native.eval_name(eval_spec)
    if name not in LLM_NAMES | RULE_NAMES:
        raise ValueError('unregistered_native_eval_function')
    parsed = answer.strip()
    canonical = '\\boxed{' + parsed + '}'
    base = {'native_grader_sha256': NATIVE_SHA256, 'eval_function': eval_spec,
            'eval_name': name, 'is_unknown': native.is_unknown(parsed),
            'answer': parsed, 'canonical_response': canonical}
    if name in RULE_NAMES:
        value = native.score_to_bool(native.eval_from_spec(eval_spec, parsed, reference))
        return {**base, 'correct': bool(value and not base['is_unknown']),
                'judge_called': False, 'judge_attempts': 0}
    if client_factory is None:
        raise ValueError('instrumented_judge_client_required')

    original_parse = native._parse_llm_binary_judgement
    def checked_parse(text):
        try:
            return original_parse(text)
        except (ValueError, TypeError) as exc:
            raise ScoreResponseError('unparseable_native_binary_judgment') from exc
    native._parse_llm_binary_judgement = checked_parse

    errors = []
    for attempt in (1, 2):
        client = client_factory(attempt)
        def create(**kwargs):
            response = client.chat.completions.create(**kwargs)
            choices = getattr(response, 'choices', None)
            if (not choices or len(choices) != 1
                    or getattr(choices[0], 'finish_reason', None) != 'stop'
                    or getattr(choices[0].message, 'refusal', None)
                    or not isinstance(getattr(choices[0].message, 'content', None), str)
                    or not choices[0].message.content.strip()):
                raise ScoreResponseError('incomplete_native_judgment')
            return response
        proxy = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)), close=lambda: None)
        native._create_openai_client = lambda **_kwargs: proxy
        try:
            value = native.eval_from_spec(
                eval_spec, canonical, reference,
                question_item={'question': question}, parsed_prediction=parsed,
                model_response=canonical, evaluator_model=model,
                evaluator_base_url='instrumented-transport',
                evaluator_reasoning_effort=reasoning_effort,
                evaluator_max_completion_tokens=max_output_tokens,
                evaluator_temperature=None, evaluator_top_p=None,
                evaluator_timeout_seconds=43200.0,
            )
        except ScoreResponseError as exc:
            errors.append(str(exc))
            continue
        return {**base, 'correct': bool(native.score_to_bool(value) and not base['is_unknown']),
                'judge_called': True, 'judge_attempts': attempt,
                'prior_response_errors': errors}
    raise ScoreResponseError('native_judge_attempts_exhausted')
