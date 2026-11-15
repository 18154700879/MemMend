"""Selected revision runs real inference stages with matched comparator caps."""

from __future__ import annotations

import copy
import inspect
import json
from types import SimpleNamespace

import pytest

from agents_memory import evimem_mechanism_controls as controls
from agents_memory import evimem_selected_revision as selected
from agents_memory import evimem_validation_chain as chain
from agents_memory import propmem_quality as quality
from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_profiles import CompletionBehavior

QUESTION = "Which books has Alice written?"
MODEL = "gpt-5.6-sol"
BEHAVIOR = CompletionBehavior(2400, True, None, require_json_answer=True)


@pytest.fixture
def system():
    value = PropMemSystem()
    value.entity_names = ["Alice", "Bob"]
    source = RawSession("session_1", 0, "1 January, 2024", (
        RawTurn(0, "Alice", "I wrote Alpha and Beta.", "D1:1"),
        RawTurn(1, "Bob", "I have never written a book.", "D1:2"),
    ))
    value.raw_sessions = {source.session_id: source}
    return value


def edit(*, source="D1:1", old="Alpha", new="Alpha, Beta", issue="incomplete_set"):
    return {
        "decision": "EDIT", "reason": "Add the missing book.", "issue": issue,
        "evidence_ids": [source], "edits": [{"old": old, "new": new}],
    }


def accept():
    return {
        "verdict": "ACCEPT", "premise": "SUPPORTED", "reason": "Alice states both books.",
        "evidence_ids": ["D1:1"],
        "checks": dict.fromkeys((
            "evidence_supports_answer", "answers_required_information",
            "preserves_supported_information", "no_unnecessary_additions", "substantive_repair",
        ), True),
        "comparison": {
            "original_already_answers": False,
            "question_requires": "Alice's books", "missing_or_wrong_in_original": "Beta",
            "revision_repairs": "Both books",
        },
    }


def factory(values=None, *, usage=True):
    requests = []
    queue = list(values) if values is not None else None

    def bind(stage):
        def create(**request):
            requests.append((stage, copy.deepcopy(request)))
            prompt = request["messages"][0]["content"]
            if queue is not None:
                if not queue:
                    pytest.fail("Unexpected inference request")
                value = queue.pop(0)
            elif chain.CRITIQUE_INSTRUCTIONS in prompt:
                value = {"critique": "The answer should contain both books."}
            elif stage.startswith(("GENERIC_REVISION/", "CRITIQUE_REWRITE/")):
                value = {"answer": "Alpha, Beta", "reason": "Both books are in the source."}
            elif quality.RESTORE_VERIFY in prompt or quality.VERIFY in prompt:
                value = accept()
            else:
                value = edit()
            if isinstance(value, Exception):
                raise value
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value)),
                                         finish_reason="stop")],
                model=request["model"],
                usage={"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14,
                       "completion_tokens_details": {"reasoning_tokens": 1}} if usage else None,
            )
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, requests


def run(system, client, *, dispatch=False, sc="Alpha", pg="None", **kwargs):
    method = selected.run_selected_arms if dispatch else selected.run_selected_revision
    return method(system, QUESTION, sc, pg, client, MODEL, BEHAVIOR, **kwargs)


def test_selected_runs_new_ar_and_edit_requests_without_historical_inputs(system, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Selected inference tried to use historical replay")

    monkeypatch.setattr(controls, "_HistoricalReplay", forbidden)
    monkeypatch.setattr(controls, "extract_fixed_vcr", forbidden)
    client, requests = factory([accept(), edit()])
    result = run(system, client)
    assert result["answer"] == "Alpha, Beta"
    assert result["diagnostics"]["status"] == "complete"
    assert result["diagnostics"]["max_calls_per_arm"] == 3
    assert result["diagnostics"]["max_output_tokens_per_call"] == 2400
    assert [name for name, _ in requests] == [
        "NO_VAR_DIRECT/AR_AFTER_PG_NO_VAR/call_1",
        "NO_VAR_DIRECT/VCR_AFTER_AR_NO_VAR/call_1",
    ]
    stages = result["diagnostics"]["stage_diagnostics"]
    assert stages[result["stages"][0]]["calls"][0]["stage"] == "semantic_verification"
    assert stages[result["stages"][1]]["status"] == "accepted_direct"
    assert stages[result["stages"][1]]["proposal_validation"]["valid"]
    assert "verification" not in stages[result["stages"][1]]
    prompts = [r["messages"][0]["content"] for _, r in requests]
    assert quality.RESTORE_VERIFY in prompts[0]
    assert '"proposed_answer": "Alpha"' in prompts[0]
    assert '"candidate": "Alpha"' in prompts[1]
    assert quality.VERIFY not in prompts[1]


def test_dispatch_preserves_common_inputs_and_measured_stage_cost(system):
    client, requests = factory()
    before = copy.deepcopy(system.raw_sessions)
    results = run(system, client, dispatch=True, max_output_tokens=777)
    assert tuple(results) == selected.DEFAULT_ARMS
    assert system.raw_sessions == before
    assert [results[arm]["answer"] for arm in selected.DEFAULT_ARMS] == [
        "Alpha", "None", "Alpha, Beta", "Alpha, Beta", "Alpha, Beta", "Alpha, Beta",
    ]
    expected_calls = dict(zip(selected.DEFAULT_ARMS, [0, 0, 2, 3, 3, 3]))
    assert len(requests) == sum(expected_calls.values())
    assert len({name for name, _ in requests}) == len(requests)
    evidence_sha = results["PG"]["diagnostics"]["input_identity"]["evidence_sha256"]
    request_lookup = dict(requests)
    for arm, result in results.items():
        diag = result["diagnostics"]
        identity = diag["input_identity"]
        assert identity["SC_sha256"] == content_hash("Alpha")
        assert identity["PG_sha256"] == content_hash("None")
        assert identity["evidence_sha256"] == evidence_sha
        assert diag["logical_calls"] == expected_calls[arm]
        assert diag["usage"]["total_tokens"] == 14 * expected_calls[arm]
        assert diag["usage"]["reasoning_tokens"] == expected_calls[arm]
        assert diag["usage"]["calls_without_usage"] == 0
        stages = diag["stage_diagnostics"]
        assert list(stages) == result["stages"]
        records = [record for stage in stages.values() for record in stage["request_records"]]
        assert len(records) == expected_calls[arm]
        assert sum(stage["logical_calls"] for stage in stages.values()) == expected_calls[arm]
        for record in records:
            assert record["request_sha256"] == content_hash(request_lookup[record["stage"]])
            assert record["requested_max_output_tokens"] == 777
            assert record["requested_model"] == MODEL
    for stage, request in requests:
        assert request["max_completion_tokens"] == 777 and "max_tokens" not in request
        prompt = request["messages"][0]["content"]
        assert "I wrote Alpha and Beta." in prompt
        assert "I have never written a book." in prompt
        if stage.startswith(("GENERIC_REVISION/", "CRITIQUE_REWRITE/")):
            payload = json.loads(prompt.split("\n\nINPUT\n")[1])
            assert payload["previous_SC_answer"] == "Alpha"
            assert payload["frozen_PG_answer"] == "None"
            assert not set(payload) & {"reference", "category", "question_id", "score"}


@pytest.mark.parametrize("budget,expected_calls,answer", [(1, 1, "Alpha"),
                                                         (2, 2, "Alpha, Beta"),
                                                         (3, 2, "Alpha, Beta")])
def test_total_cap_includes_verified_restoration_and_direct_edit(
    system, budget, expected_calls, answer,
):
    client, requests = factory()
    result = run(system, client, max_calls_per_arm=budget)
    assert result["answer"] == answer
    assert result["diagnostics"]["logical_calls"] == len(requests) == expected_calls
    assert result["diagnostics"]["budget_exhausted"] is (budget == 1)


@pytest.mark.parametrize("proposal", [
    edit(source="unknown_source"), edit(old="absent"), edit(new="None"),
    edit(issue="invalid_issue"), edit(new="Alpha one two three four five six seven eight",
                                     issue="missing_qualifier"),
])
def test_selected_keeps_proposal_source_format_and_edit_guards(system, proposal):
    client, requests = factory([proposal, proposal])
    result = run(system, client, pg="Alpha")
    assert result["answer"] == "Alpha" and len(requests) == 2
    diag = result["diagnostics"]["stage_diagnostics"][result["stages"][-1]]
    assert diag["status"] == "invalid_proposal"
    assert not diag["proposal_validation"]["valid"]


def test_valid_retry_is_accepted_but_invalid_edit_cannot_bypass_one_call_cap(system):
    client, requests = factory([edit(source="unknown"), edit()])
    result = run(system, client, pg="Alpha", max_calls_per_arm=2)
    assert result["answer"] == "Alpha, Beta" and len(requests) == 2
    client, requests = factory([edit(source="unknown")])
    result = run(system, client, pg="Alpha", max_calls_per_arm=1)
    assert result["answer"] == "Alpha" and len(requests) == 1
    assert result["diagnostics"]["status"] == "budget_exhausted"


def test_ar_rejection_does_not_restore_and_edit_still_receives_original_pg(system):
    client, requests = factory([
        {"verdict": "REJECT", "reason": "The restoration is not supported."},
        {"decision": "KEEP", "reason": "No answer available."},
    ])
    result = run(system, client)
    assert result["answer"] == "None" and len(requests) == 2
    prompt = requests[-1][1]["messages"][0]["content"]
    assert '"candidate": "None"' in prompt


def test_request_failure_is_incomplete_and_does_not_leak_error_text(system):
    client, requests = factory([TimeoutError("private transport detail")])
    result = run(system, client)
    assert result["answer"] == "None" and len(requests) == 1
    assert result["diagnostics"]["status"] == "request_error"
    assert not result["diagnostics"]["budget_exhausted"]
    assert "private transport detail" not in json.dumps(result)


def test_unknown_usage_is_explicit_and_never_counts_as_known_zero(system):
    client, requests = factory(usage=False)
    result = run(system, client)
    assert result["diagnostics"]["logical_calls"] == len(requests) == 2
    assert result["diagnostics"]["usage"]["calls_without_usage"] == 2
    assert result["diagnostics"]["usage"]["calls_with_usage"] == 0


def checkpoint_store():
    cache = {}

    def store(name, identity, work):
        if name in cache:
            old_identity, value = cache[name]
            if old_identity != identity:
                raise ValueError("Stage checkpoint identity changed")
            return copy.deepcopy(value)
        value = work()
        if value["diagnostics"].get("status") != "request_error":
            cache[name] = (copy.deepcopy(identity), copy.deepcopy(value))
        return value

    return store, cache


def test_namespace_separates_historical_chain_and_cache_retains_logical_cost(system):
    store, cache = checkpoint_store()
    client, requests = factory()
    old = controls.run_without_var(
        system, QUESTION, "Alpha", "None", client, MODEL, BEHAVIOR, stage_store=store,
    )
    fresh = run(system, client, stage_store=store)
    assert len(requests) == 5 and fresh["diagnostics"]["logical_calls"] == 2
    assert run(system, client, stage_store=store) == fresh
    assert len(requests) == 5
    assert set(old["stages"]).isdisjoint(fresh["stages"])
    assert len(cache) == 4
    for name in fresh["stages"]:
        identity, value = cache[name]
        assert identity["stage"] == name and value["stages"] == [name]
        assert identity["verify_vcr_edit"] is False
        assert identity["policy_sha256"] == content_hash(selected.policy_manifest())
        assert value["diagnostics"]["input_identity_sha256"] == content_hash(identity)
        assert all(record["stage"].startswith(name + "/")
                   for record in value["diagnostics"]["request_records"])
        assert value["diagnostics"] == fresh["diagnostics"]["stage_diagnostics"][name]
    for kwargs in ({"pg": "Alpha"}, {"max_calls_per_arm": 2}, {"max_output_tokens": 800}):
        with pytest.raises(ValueError, match="identity changed"):
            run(system, client, stage_store=store, **kwargs)
    assert len(requests) == 5


@pytest.mark.parametrize("field", ["identity", "stage", "request_namespace"])
def test_corrupt_selected_stage_is_rejected(system, field):
    def store(name, identity, work):
        value = work()
        if field == "identity":
            value["diagnostics"]["input_identity_sha256"] = "wrong"
        elif field == "stage":
            value["stages"] = ["AR_AFTER_PG_NO_VAR"]
        else:
            value["diagnostics"]["request_records"][0]["stage"] = "OTHER/call_1"
        return value

    client, _ = factory([accept()])
    with pytest.raises(ValueError, match="Selected stage checkpoint"):
        run(system, client, stage_store=store)


def test_request_failure_checkpoint_resumes_with_new_request(system):
    store, cache = checkpoint_store()
    client, requests = factory([TimeoutError("request failed"), accept(), edit()])
    failed = run(system, client, stage_store=store)
    assert failed["diagnostics"]["status"] == "request_error" and not cache
    completed = run(system, client, stage_store=store)
    assert completed["answer"] == "Alpha, Beta" and len(requests) == 3
    assert completed["diagnostics"]["logical_calls"] == 2 and len(cache) == 2


def test_legacy_comparators_are_exactly_unchanged(system):
    legacy = tuple(arm for arm in selected.DEFAULT_ARMS if arm != selected.SELECTED_ARM)
    client_a, calls_a = factory()
    client_b, calls_b = factory()
    expected = chain.run_arms(
        system, QUESTION, "Alpha", "None", client_a, MODEL, BEHAVIOR,
        arms=legacy, max_calls_per_arm=3,
    )
    observed = run(system, client_b, dispatch=True, arms=legacy)
    assert observed == expected and calls_a == calls_b
    assert selected.SELECTED_ARM not in chain.ARMS


def test_dispatch_handles_only_selected_and_retains_requested_order(system):
    client, _ = factory()
    results = run(system, client, dispatch=True, arms=(selected.SELECTED_ARM, "PG", "SC"))
    assert tuple(results) == (selected.SELECTED_ARM, "PG", "SC")
    client, _ = factory()
    assert run(system, client, dispatch=True, arms=(selected.SELECTED_ARM,)) == {
        selected.SELECTED_ARM: results[selected.SELECTED_ARM],
    }


def test_public_api_has_no_evaluation_or_historical_replay_inputs():
    forbidden = {
        "reference", "ground_truth", "category", "question_id", "qid", "f1", "judge", "score",
        "prior_calls", "historical_answer", "vcr_diagnostics", "verify_vcr_edit", "verify_edit",
    }
    for method in (selected.run_selected_revision, selected.run_selected_arms):
        signature = inspect.signature(method)
        assert not set(signature.parameters) & forbidden
        assert signature.parameters["max_calls_per_arm"].default == 3
        assert signature.parameters["max_output_tokens"].default == 2400
    manifest = selected.policy_manifest()
    assert manifest["AR"]["maximum_calls"] == 1
    assert manifest["AR"]["verification_prompt"] == quality.RESTORE_VERIFY
    assert manifest["VCR"]["verify_edit"] is False
    assert manifest["VCR"]["maximum_calls"] == 2
    assert manifest["comparator_policy"] == chain.policy_manifest()


@pytest.mark.parametrize("kwargs", [
    {"max_calls_per_arm": 0}, {"max_calls_per_arm": True}, {"max_output_tokens": 0},
    {"arms": ()}, {"arms": ("NO_VAR_DIRECT", "NO_VAR_DIRECT")}, {"arms": ("VAR",)},
    {"arms": ("UNKNOWN",)}, {"sc": ""}, {"pg": ""},
])
def test_invalid_settings_fail_before_requests(system, kwargs):
    client, requests = factory([])
    with pytest.raises(ValueError):
        run(system, client, dispatch=True, **kwargs)
    assert not requests
