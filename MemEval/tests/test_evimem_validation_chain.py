"""Offline checks of inference boundaries, shared stages, and hard call caps."""

import copy
import inspect
import json
import re
from types import SimpleNamespace

import pytest

from agents_memory import evimem_validation_chain as chain
from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_profiles import CompletionBehavior

QUESTION = "Which books has Alice written?"
BEHAVIOR = CompletionBehavior(500, True, None, require_json_answer=True)


@pytest.fixture
def system():
    value = PropMemSystem()
    value.entity_names = ["Alice", "Bob"]
    source = RawSession(
        "session_1", 0, "1 January, 2024",
        (RawTurn(0, "Alice", "I wrote Alpha and Beta.", "D1:1"),
         RawTurn(1, "Bob", "I have never written a book.", "D1:2")),
    )
    value.raw_sessions = {source.session_id: source}
    return value


def factory(values):
    queue, requests = list(values), []

    def bind(stage):
        def create(**kwargs):
            requests.append((stage, copy.deepcopy(kwargs)))
            if not queue:
                pytest.fail("Unexpected Reader request")
            value = queue.pop(0)
            if isinstance(value, Exception):
                raise value
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(value)), finish_reason="stop",
                )],
                model=kwargs["model"],
                usage={"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14,
                       "completion_tokens_details": {"reasoning_tokens": 1}},
            )
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, requests


def approved():
    return {
        "verdict": "ACCEPT", "premise": "SUPPORTED", "reason": "Alice wrote both books.",
        "evidence_ids": ["D1:1"],
        "checks": dict.fromkeys((
            "evidence_supports_answer", "answers_required_information",
            "preserves_supported_information", "no_unnecessary_additions", "substantive_repair",
        ), True),
        "comparison": {
            "original_already_answers": False,
            "question_requires": "The books Alice wrote.",
            "missing_or_wrong_in_original": "A source-listed book is missing.",
            "revision_repairs": "Supply both books.",
        },
    }


def edit(old="Alpha", issue="incomplete_set"):
    return {
        "decision": "EDIT", "issue": issue, "reason": "Add the source-supported book.",
        "evidence_ids": ["D1:1"], "edits": [{"old": old, "new": "Alpha, Beta"}],
    }


def run(system, client, **kwargs):
    return chain.run_arms(
        system, QUESTION, kwargs.pop("sc", "Alpha"), kwargs.pop("pg", "None"),
        client, kwargs.pop("model", "gpt-5.6-sol"), BEHAVIOR, **kwargs,
    )


def test_shared_ar_and_separate_vcr_inputs_preserve_exact_sc(system):
    client, calls = factory([
        approved(), edit("None", "unsupported_abstention"), approved(), edit(), approved(),
    ])
    result = run(system, client, arms=("SC", "PG", "VAR", "VAR_AR", "VAR_VCR", "VAR_AR_VCR"))
    assert {name: value["answer"] for name, value in result.items()} == {
        "SC": "Alpha", "PG": "None", "VAR": "None", "VAR_AR": "Alpha",
        "VAR_VCR": "Alpha, Beta", "VAR_AR_VCR": "Alpha, Beta",
    }
    assert len(calls) == 5
    assert result["VAR_AR"]["diagnostics"]["logical_calls"] == 1
    assert result["VAR_AR_VCR"]["diagnostics"]["logical_calls"] == 3
    assert result["VAR_VCR"]["diagnostics"]["logical_calls"] == 2
    assert result["VAR_AR_VCR"]["stages"] == ["VAR", "AR_AFTER_VAR", "VCR_AFTER_AR"]
    assert result["VAR_VCR"]["stages"] == ["VAR", "VCR_AFTER_VAR"]
    assert sum(name.startswith("AR_AFTER_VAR/") for name, _ in calls) == 1
    prompts = [request["messages"][0]["content"] for _, request in calls]
    assert '"proposed_answer": "Alpha"' in prompts[0]
    assert '"candidate": "None"' in prompts[1]
    assert '"candidate": "Alpha"' in prompts[3]


def test_budget_does_not_accept_unverified_vcr_proposal(system):
    client, calls = factory([edit("None", "unsupported_abstention")])
    result = run(system, client, arms=("VAR_VCR",), max_calls_per_arm=1)["VAR_VCR"]
    assert result["answer"] == "None" and len(calls) == 1
    assert result["diagnostics"]["status"] == "budget_exhausted"
    assert result["diagnostics"]["logical_calls"] == 1
    assert result["diagnostics"]["stage_diagnostics"]["VCR_AFTER_VAR"]["decision"] == "KEEP"


def test_budget_does_not_accept_unverified_abstention(system):
    client, calls = factory([{
        "decision": "ABSTAIN", "issue": "false_premise", "reason": "Wrong person.",
        "evidence_ids": ["D1:2"],
    }])
    result = run(
        system, client, pg="Alpha", arms=("VAR_AR_VCR",), max_calls_per_arm=1,
    )["VAR_AR_VCR"]
    assert result["answer"] == "Alpha" and len(calls) == 1
    assert result["diagnostics"]["status"] == "budget_exhausted"
    assert result["stages"] == ["VAR"]


def test_last_completed_ar_is_kept_when_vcr_has_no_budget(system):
    client, calls = factory([approved()])
    result = run(system, client, arms=("VAR_AR_VCR",), max_calls_per_arm=1)["VAR_AR_VCR"]
    assert result["answer"] == "Alpha" and len(calls) == 1
    assert result["diagnostics"]["budget_exhausted"] is True
    assert result["diagnostics"]["logical_calls"] == 1


def test_network_failure_is_not_reported_as_budget_limited_success(system):
    client, calls = factory([TimeoutError("private request detail")])
    result = run(system, client, arms=("VAR_AR_VCR",))["VAR_AR_VCR"]
    assert result["diagnostics"]["status"] == "request_error" and len(calls) == 1
    assert not result["diagnostics"]["budget_exhausted"]
    assert "private request detail" not in json.dumps(
        result["diagnostics"]["stage_diagnostics"]["AR_AFTER_VAR"]["request_records"]
    )
    assert result["stages"] == ["VAR", "AR_AFTER_VAR"]


@pytest.mark.parametrize(
    "model,token_key", [("gpt-5.6-sol", "max_completion_tokens"), ("gpt-4o", "max_tokens")],
)
def test_identical_declared_output_cap_reaches_method_and_baseline(system, model, token_key):
    client, calls = factory([approved(), {"answer": "Alpha, Beta", "reason": "Both books."}])
    result = run(system, client, arms=("VAR_AR", "GENERIC_REVISION"),
                 model=model, max_calls_per_arm=1, max_output_tokens=1234)
    assert len(calls) == 2
    assert all(request[token_key] == 1234 for _, request in calls)
    assert all("max_tokens" not in request if token_key == "max_completion_tokens"
               else "max_completion_tokens" not in request for _, request in calls)
    for value in result.values():
        assert value["diagnostics"]["usage"]["total_tokens"] == 14
        assert value["diagnostics"]["usage"]["reasoning_tokens"] == 1


@pytest.mark.parametrize("budget", [1, 3, 7])
def test_baselines_receive_same_frozen_answers_and_raw_sources(system, budget):
    values = []
    for arm in ("GENERIC_REVISION", "CRITIQUE_REWRITE"):
        for index in range(budget):
            critique = arm == "CRITIQUE_REWRITE" and index % 2 == 0 and budget - index > 1
            values.append(
                {"critique": "Add Beta."} if critique
                else {"answer": "Alpha, Beta", "reason": "Both books."}
            )
    client, calls = factory(values)
    result = run(
        system, client, arms=("GENERIC_REVISION", "CRITIQUE_REWRITE"), max_calls_per_arm=budget,
    )
    assert len(calls) == 2 * budget
    assert len(set(stage for stage, _ in calls)) == 2 * budget
    for _, request in calls:
        payload = json.loads(request["messages"][0]["content"].split("\n\nINPUT\n")[1])
        assert payload["previous_SC_answer"] == "Alpha"
        assert payload["frozen_PG_answer"] == "None"
        assert "I wrote Alpha and Beta." in payload["original_records"]
        assert "I have never written a book." in payload["original_records"]
        assert not set(payload) & {"reference", "ground_truth", "category", "question_id", "score"}
    for value in result.values():
        assert value["answer"] == "Alpha, Beta"
        assert value["diagnostics"]["logical_calls"] == budget
        assert value["diagnostics"]["status"] == "complete"


def test_stage_cache_replay_keeps_logical_cost_and_binds_budget(system):
    cache, identities = {}, []

    def store(name, identity, work):
        identities.append(identity)
        key = content_hash(identity)
        if key not in cache:
            cache[key] = work()
        return copy.deepcopy(cache[key])

    client, calls = factory([approved()])
    first = run(system, client, arms=("VAR_AR",), stage_store=store)
    assert run(system, client, arms=("VAR_AR",), stage_store=store) == first
    assert len(calls) == 1 and first["VAR_AR"]["diagnostics"]["logical_calls"] == 1
    identity = next(value for value in identities if value["stage"] == "AR_AFTER_VAR")
    assert identity["SC_sha256"] == content_hash("Alpha")
    assert identity["PG_sha256"] == content_hash("None")
    assert identity["max_calls_per_arm"] == 7 and identity["max_output_tokens"] == 2400
    assert identity["policy_sha256"] == content_hash(chain.policy_manifest())


def test_corrupt_stage_checkpoint_is_rejected(system):
    def corrupt(name, identity, work):
        value = work()
        value["diagnostics"]["input_identity_sha256"] = "wrong-input"
        return value

    client, _ = factory([])
    with pytest.raises(ValueError, match="Stage cache"):
        run(system, client, arms=("VAR",), stage_store=corrupt)


def test_method_api_has_no_evaluation_fields():
    assert not set(inspect.signature(chain.run_arms).parameters) & {
        "reference", "ground_truth", "category", "question_id", "qid", "f1", "judge", "score",
    }


def test_manifest_has_no_historical_sol_model_or_budget_binding():
    repair_policy = chain.policy_manifest()["repair"]
    text = json.dumps(repair_policy).casefold()
    assert not re.search(r"\bsol\b", text) and "16k" not in text and "low reasoning" not in text
    assert repair_policy["AR"]["maximum_calls"] == 1
    assert repair_policy["VCR"]["maximum_calls"] == 3
    assert "same reader" in repair_policy["AR"]["previous"].casefold()


@pytest.mark.parametrize("kwargs", [{"max_calls_per_arm": 0}, {"max_calls_per_arm": True},
                                    {"max_output_tokens": 0}, {"arms": ("VAR", "VAR")},
                                    {"arms": ("UNKNOWN",)}])
def test_invalid_experiment_configuration_fails_before_calls(system, kwargs):
    client, calls = factory([])
    with pytest.raises(ValueError):
        run(system, client, **kwargs)
    assert not calls
