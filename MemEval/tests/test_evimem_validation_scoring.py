"""Offline checks for frozen LoCoMo and LongMemEval Judge protocols."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from agents_memory import evaluation
from agents_memory.evimem_validation_scoring import JudgeResponseError, score_answer

QUESTION = "What did Alice buy?"
REFERENCE = "A blue bicycle"
ANSWER = "Alice bought a blue bicycle"


class FakeClient:
    def __init__(
        self,
        content: str | None,
        *,
        finish_reason: str = "stop",
        error: Exception | None = None,
    ) -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.error = error
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=self.finish_reason,
                    message=SimpleNamespace(content=self.content),
                )
            ]
        )


def locomo(
    client: FakeClient, *, reference: str = REFERENCE, answer: str = ANSWER
) -> dict[str, Any]:
    return score_answer(
        QUESTION,
        reference,
        answer,
        benchmark="locomo",
        category=1,
        native_id="locomo:1",
        client=client,
    )


def longmemeval(
    client: FakeClient,
    *,
    reference: str | int | float = REFERENCE,
    category: str = "multi-session",
    native_id: str = "native_1",
) -> dict[str, Any]:
    return score_answer(
        QUESTION,
        reference,
        ANSWER,
        benchmark="longmemeval",
        category=category,
        native_id=native_id,
        client=client,
    )


def test_locomo_reuses_f1_and_exact_three_dimension_prompt() -> None:
    client = FakeClient(
        json.dumps(
            {"relevant": 1, "complete": 0, "accurate": 1, "explanation": "One detail omitted"}
        )
    )
    scored = locomo(client)
    assert scored["metrics"] == {
        "f1": evaluation.compute_f1(ANSWER, REFERENCE),
        "judge_accuracy": 1,
        "judge_relevance": 1,
        "judge_completeness": 0,
    }
    assert scored["reference_abstains"] is False
    assert scored["explanation"] == "One detail omitted"
    assert scored["protocol"]["prompt_source"] == "evaluation.JUDGE_PROMPT"
    assert client.requests == [
        {
            "model": "gpt-5.2",
            "messages": [
                {
                    "role": "user",
                    "content": evaluation.JUDGE_PROMPT.format(
                        query=QUESTION, expected=REFERENCE, retrieved=ANSWER
                    ),
                }
            ],
            "max_completion_tokens": 512,
            "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
        }
    ]


def test_locomo_correct_empty_reference_refusal_keeps_legacy_shortcut() -> None:
    client = FakeClient(None, error=AssertionError("Judge must not be called"))
    scored = locomo(client, reference="", answer="No information available")
    assert scored["metrics"] == {
        "f1": 1.0,
        "judge_accuracy": 1,
        "judge_relevance": 1,
        "judge_completeness": 1,
    }
    assert scored["reference_abstains"] is True
    assert scored["protocol"]["judge_called"] is False
    assert scored["explanation"] == "Correctly refused to answer unanswerable question"
    assert client.requests == []


def test_locomo_empty_reference_without_refusal_still_calls_judge() -> None:
    client = FakeClient(
        '{"relevant":0,"complete":0,"accurate":0,"explanation":"Unsupported answer"}'
    )
    scored = locomo(client, reference="", answer="Paris")
    assert scored["metrics"]["f1"] == 0.0
    assert scored["reference_abstains"] is True
    assert scored["protocol"]["judge_called"] is True
    assert len(client.requests) == 1


def test_external_conversations_use_custom_shared_memory_qa_rubric() -> None:
    client = FakeClient(
        '{"relevant":1,"complete":1,"accurate":0,"explanation":"Some detail is wrong"}'
    )
    scored = score_answer(
        QUESTION,
        REFERENCE,
        ANSWER,
        benchmark="external-conversations",
        category="external",
        native_id="new_question_1",
        client=client,
    )
    assert scored["metrics"] == {
        "f1": evaluation.compute_f1(ANSWER, REFERENCE),
        "judge_accuracy": 0,
        "judge_relevance": 1,
        "judge_completeness": 1,
    }
    assert scored["protocol"]["benchmark"] == "external-conversations"
    assert scored["protocol"]["rubric"] == "custom_memory_qa_shared_rubric"
    assert scored["protocol"]["f1_definition"] == "evaluation.compute_f1 word-set F1"
    assert "official" not in json.dumps(scored["protocol"])
    assert client.requests[0]["messages"][0]["content"] == evaluation.JUDGE_PROMPT.format(
        query=QUESTION, expected=REFERENCE, retrieved=ANSWER
    )


def test_external_empty_reference_refusal_uses_same_shortcut() -> None:
    client = FakeClient(None, error=AssertionError("Judge must not be called"))
    scored = score_answer(
        QUESTION,
        "",
        "No information available",
        benchmark="external-conversations",
        category="external",
        native_id="new_question_abs",
        client=client,
    )
    assert scored["metrics"] == {
        "f1": 1.0,
        "judge_accuracy": 1,
        "judge_relevance": 1,
        "judge_completeness": 1,
    }
    assert scored["reference_abstains"] is True
    assert scored["protocol"]["judge_called"] is False
    assert client.requests == []


@pytest.mark.parametrize(
    "content",
    [
        "not JSON",
        '{"relevant":true,"complete":0,"accurate":1,"explanation":"x"}',
        '{"relevant":1.0,"complete":0,"accurate":1,"explanation":"x"}',
        '{"relevant":1,"complete":0,"accurate":1}',
        '{"relevant":1,"complete":0,"accurate":1,"explanation":null}',
        '{"relevant":1,"complete":0,"accurate":1,"explanation":"x","extra":0}',
        '{"relevant":0,"relevant":1,"complete":0,"accurate":1,"explanation":"x"}',
    ],
)
def test_locomo_invalid_judge_json_raises_instead_of_scoring_zero(content: str) -> None:
    with pytest.raises(JudgeResponseError):
        locomo(FakeClient(content))


@pytest.mark.parametrize(
    ("category", "native_id", "rubric"),
    [
        ("temporal-reasoning", "native_abs", "abstention"),
        ("temporal-reasoning", "native_1", "temporal-reasoning"),
        ("knowledge-update", "native_2", "knowledge-update"),
        ("single-session-preference", "native_3", "single-session-preference"),
        ("multi-session", "native_4", "general-qa"),
    ],
)
def test_longmemeval_five_rubrics_match_legacy_prompt_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch, category: str, native_id: str, rubric: str
) -> None:
    current = FakeClient(" yes \n")
    scored = longmemeval(current, category=category, native_id=native_id)
    legacy = FakeClient("yes")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.delenv("LONGMEMEVAL_JUDGE_MODEL", raising=False)
    monkeypatch.setattr(evaluation, "OpenAI", lambda **_kwargs: legacy)
    evaluation.evaluate_longmemeval(
        QUESTION, REFERENCE, ANSWER, category=category, question_id=native_id
    )
    assert (
        current.requests[0]["messages"][0]["content"]
        == legacy.requests[0]["messages"][0]["content"]
    )
    assert legacy.requests[0]["model"] == "gpt-4o"
    assert current.requests[0]["model"] == "gpt-5.2"
    assert current.requests[0]["reasoning_effort"] == "none"
    assert current.requests[0]["max_completion_tokens"] == 512
    assert "max_tokens" not in current.requests[0]
    assert scored["metrics"] == {"native_accuracy": 1}
    assert scored["reference_abstains"] is ("_abs" in native_id)
    assert scored["explanation"] == ""
    assert scored["protocol"]["rubric"] == rubric
    assert scored["protocol"]["legacy_default_judge_model"] == "gpt-4o"


@pytest.mark.parametrize("reference", [0, 5, -3, 1.5])
def test_longmemeval_numeric_reference_uses_the_exact_legacy_prompt(
    monkeypatch: pytest.MonkeyPatch, reference: Any
) -> None:
    current = FakeClient("yes")
    scored = longmemeval(current, reference=reference)
    legacy = FakeClient("yes")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setattr(evaluation, "OpenAI", lambda **_kwargs: legacy)
    evaluation.evaluate_longmemeval(
        QUESTION, reference, ANSWER, category="multi-session", question_id="native_1"
    )
    assert (
        current.requests[0]["messages"][0]["content"]
        == legacy.requests[0]["messages"][0]["content"]
    )
    assert scored["protocol"]["reference_normalization"] == "python_str_numeric_scalar"
    assert scored["metrics"] == {"native_accuracy": 1}


@pytest.mark.parametrize(
    "reference", [True, False, float("nan"), float("inf"), float("-inf"), None, []]
)
def test_longmemeval_rejects_non_scalar_or_non_finite_reference_before_request(
    reference: Any,
) -> None:
    client = FakeClient("yes", error=AssertionError("Judge must not be called"))
    with pytest.raises(ValueError, match="finite numeric scalar"):
        longmemeval(client, reference=reference)
    assert client.requests == []


def test_locomo_does_not_inherit_native_numeric_reference_rule() -> None:
    client = FakeClient("yes", error=AssertionError("Judge must not be called"))
    with pytest.raises(ValueError, match="reference must be a string"):
        score_answer(
            QUESTION,
            5,
            ANSWER,
            benchmark="locomo",
            category=1,
            native_id="locomo:1",
            client=client,
        )
    assert client.requests == []


def test_longmemeval_reference_abstention_uses_private_native_id() -> None:
    scored = longmemeval(FakeClient("no"), reference="", native_id="opaque_case_id")
    assert scored["reference_abstains"] is False
    assert scored["metrics"] == {"native_accuracy": 0}


@pytest.mark.parametrize("content", ["yesterday", "not yes", "yes indeed", "no, because", "{}"])
def test_longmemeval_substrings_are_not_yes_or_no(content: str) -> None:
    with pytest.raises(JudgeResponseError, match="exactly yes or no"):
        longmemeval(FakeClient(content))


@pytest.mark.parametrize("benchmark", ["locomo", "longmemeval"])
def test_judge_transport_error_and_truncation_never_turn_into_zero(benchmark: str) -> None:
    score = locomo if benchmark == "locomo" else longmemeval
    with pytest.raises(TimeoutError):
        score(FakeClient(None, error=TimeoutError("offline failure")))
    with pytest.raises(JudgeResponseError, match="truncated"):
        score(FakeClient("no", finish_reason="length"))
    with pytest.raises(JudgeResponseError, match="no text"):
        score(FakeClient(None))


def test_gpt4_cannot_be_selected_for_validation_judge() -> None:
    client = FakeClient("yes")
    with pytest.raises(ValueError, match="GPT-5"):
        score_answer(
            QUESTION,
            REFERENCE,
            ANSWER,
            benchmark="longmemeval",
            category="multi-session",
            native_id="native_1",
            client=client,
            model="gpt-4o",
        )
    assert client.requests == []
