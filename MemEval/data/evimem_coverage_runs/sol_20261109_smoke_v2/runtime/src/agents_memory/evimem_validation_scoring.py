"""Strict, label-side scoring for a frozen EviMem validation run.

Only the caller-supplied Judge client can make a request. References, native
IDs, and benchmark categories enter this module after Reader inference.
Failures remain failures: no transport or malformed Judge response becomes a
zero score.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import textwrap
from functools import lru_cache
from typing import Any

from agents_memory import evaluation
from agents_memory.gateway import chat_completion_kwargs

DEFAULT_JUDGE_MODEL = "gpt-5.2"
NATIVE_RUBRICS = (
    "abstention",
    "temporal-reasoning",
    "knowledge-update",
    "single-session-preference",
    "general-qa",
)
LOCOMO_DIMENSIONS = ("relevant", "complete", "accurate")


class JudgeResponseError(ValueError):
    """The Judge did not return a complete response in the frozen format."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _legacy_native_templates() -> tuple[str, ...]:
    """Read the five literal rubrics from the existing native evaluator.

    This keeps all prompt whitespace in evaluation.evaluate_longmemeval exact,
    without calling that function's GPT-4o client or changing its code.
    """
    source = textwrap.dedent(inspect.getsource(evaluation.evaluate_longmemeval))
    function = ast.parse(source).body[0]
    if not isinstance(function, ast.FunctionDef):
        raise RuntimeError("Cannot locate the native LongMemEval rubric source")
    assignments = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "template"
    ]
    if len(assignments) != len(NATIVE_RUBRICS):
        raise RuntimeError("The native LongMemEval rubric layout changed")
    try:
        templates = tuple(ast.literal_eval(node.value) for node in assignments)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise RuntimeError("Native LongMemEval rubrics are no longer literal strings") from exc
    if any(not isinstance(template, str) or not template for template in templates):
        raise RuntimeError("The native LongMemEval rubrics must be nonempty strings")
    return templates


def _native_rubric(category: str, native_id: str) -> tuple[int, str]:
    # Preserve evaluation.evaluate_longmemeval's branch precedence. The
    # private native ID, not the opaque Reader case ID, determines abstention.
    if "_abs" in native_id:
        return 0, NATIVE_RUBRICS[0]
    if category == "temporal-reasoning":
        return 1, NATIVE_RUBRICS[1]
    if category == "knowledge-update":
        return 2, NATIVE_RUBRICS[2]
    if category == "single-session-preference":
        return 3, NATIVE_RUBRICS[3]
    return 4, NATIVE_RUBRICS[4]


def _native_reference_text(reference: str | int | float) -> str:
    """Match the native LongMemEval loader's scalar answer-to-text rule."""
    if isinstance(reference, str):
        return reference
    if type(reference) is int or (type(reference) is float and math.isfinite(reference)):
        return str(reference)
    raise ValueError("LongMemEval reference must be a string or finite numeric scalar")


def _response_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise JudgeResponseError("Judge response has no choice")
    choice = choices[0]
    if getattr(choice, "finish_reason", None) != "stop":
        raise JudgeResponseError("Judge response was truncated or did not finish normally")
    content = getattr(getattr(choice, "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        raise JudgeResponseError("Judge response has no text")
    return content


def _strict_json_dimensions(text: str) -> dict[str, Any]:
    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise JudgeResponseError("Judge JSON contains a duplicate key")
            value[key] = item
        return value

    try:
        value = json.loads(text, object_pairs_hook=no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise JudgeResponseError("Judge response is not valid JSON") from exc
    if not isinstance(value, dict) or set(value) != {*LOCOMO_DIMENSIONS, "explanation"}:
        raise JudgeResponseError("Judge JSON must contain exactly three dimensions and explanation")
    if any(type(value[name]) is not int or value[name] not in (0, 1) for name in LOCOMO_DIMENSIONS):
        raise JudgeResponseError("Judge dimensions must be integer 0 or 1")
    if not isinstance(value["explanation"], str):
        raise JudgeResponseError("Judge explanation must be a string")
    return value


def _request_judge(
    client: Any,
    *,
    model: str,
    prompt: str,
    max_output_tokens: int,
    json_mode: bool,
) -> str:
    request = chat_completion_kwargs(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_output_tokens=max_output_tokens,
        json_mode=json_mode,
        reasoning_effort="none",
    )
    return _response_text(client.chat.completions.create(**request))


def score_answer(
    question: str,
    reference: str | int | float,
    answer: str,
    *,
    benchmark: str,
    category: int | str | None,
    native_id: str,
    client: Any,
    model: str = DEFAULT_JUDGE_MODEL,
    max_output_tokens: int = 512,
) -> dict[str, Any]:
    """Score one completed answer against private targets.

    LoCoMo preserves evaluation.compute_f1 and its empty-reference refusal
    shortcut. External conversations use that same shared rubric as a custom
    memory-QA score, not as an official LoCoMo score. LongMemEval preserves the
    native five prompt rubrics, but defaults to GPT-5.2 instead of the historical
    GPT-4o default and accepts only an exact yes/no response. GPT-5 Judge
    requests use reasoning_effort="none".
    """
    if benchmark not in {"locomo", "longmemeval", "external-conversations"}:
        raise ValueError("benchmark must be locomo, longmemeval, or external-conversations")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    if not isinstance(answer, str):
        raise ValueError("answer must be a string")
    if not isinstance(native_id, str):
        raise ValueError("native_id must be a string")
    if not isinstance(model, str) or not model.casefold().startswith("gpt-5"):
        raise ValueError("validation Judge must use a GPT-5 model")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("max_output_tokens must be a positive integer")

    if benchmark in {"locomo", "external-conversations"}:
        if not isinstance(reference, str):
            raise ValueError("LoCoMo/shared-rubric reference must be a string")
        prompt_template = evaluation.JUDGE_PROMPT
        reference_abstains = not reference.strip()
        auto_refusal = reference_abstains and evaluation._is_refusal(answer)
        prompt = (
            None
            if auto_refusal
            else prompt_template.format(query=question, expected=reference, retrieved=answer)
        )
        protocol = {
            "benchmark": benchmark,
            "rubric": "custom_memory_qa_shared_rubric"
            if benchmark == "external-conversations"
            else "locomo_three_dimensional",
            "f1_definition": "evaluation.compute_f1 word-set F1",
            "prompt_source": "evaluation.JUDGE_PROMPT",
            "prompt_template_sha256": _sha256(prompt_template),
            "prompt_sha256": _sha256(prompt) if prompt is not None else None,
            "judge_model": model,
            "reasoning_effort": "none",
            "max_output_tokens": max_output_tokens,
            "judge_called": not auto_refusal,
            "output_rule": "strict JSON with three binary dimensions",
            "empty_reference_rule": "evaluation._is_refusal shortcut",
        }
        if auto_refusal:
            dimensions = dict.fromkeys(LOCOMO_DIMENSIONS, 1)
            explanation = "Correctly refused to answer unanswerable question"
        else:
            assert prompt is not None
            response = _request_judge(
                client,
                model=model,
                prompt=prompt,
                max_output_tokens=max_output_tokens,
                json_mode=True,
            )
            parsed = _strict_json_dimensions(response)
            dimensions = {name: parsed[name] for name in LOCOMO_DIMENSIONS}
            explanation = parsed["explanation"]
        return {
            "metrics": {
                "f1": evaluation.compute_f1(answer, reference),
                "judge_accuracy": dimensions["accurate"],
                "judge_relevance": dimensions["relevant"],
                "judge_completeness": dimensions["complete"],
            },
            "reference_abstains": reference_abstains,
            "explanation": explanation,
            "protocol": protocol,
        }

    if not isinstance(category, str):
        raise ValueError("LongMemEval category must be a string")
    reference_text = _native_reference_text(reference)
    index, rubric = _native_rubric(category, native_id)
    prompt_template = _legacy_native_templates()[index]
    prompt = prompt_template.format(q=question, a=reference_text, r=answer)
    response = _request_judge(
        client,
        model=model,
        prompt=prompt,
        max_output_tokens=max_output_tokens,
        json_mode=False,
    )
    decision = response.strip().casefold()
    if decision not in {"yes", "no"}:
        raise JudgeResponseError("Native Judge response must be exactly yes or no")
    return {
        "metrics": {"native_accuracy": int(decision == "yes")},
        "reference_abstains": "_abs" in native_id,
        "explanation": "",
        "protocol": {
            "benchmark": "longmemeval",
            "rubric": rubric,
            "prompt_source": "evaluation.evaluate_longmemeval",
            "prompt_template_sha256": _sha256(prompt_template),
            "prompt_sha256": _sha256(prompt),
            "judge_model": model,
            "legacy_default_judge_model": "gpt-4o",
            "reasoning_effort": "none",
            "max_output_tokens": max_output_tokens,
            "judge_called": True,
            "output_rule": "exact yes or no",
            "reference_normalization": "python_str_numeric_scalar"
            if not isinstance(reference, str)
            else "none",
        },
    }
