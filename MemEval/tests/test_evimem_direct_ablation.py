"""Offline equivalence, deletion specificity, shared responses and fixed costs."""

from __future__ import annotations

import copy
import inspect
import json
from types import SimpleNamespace

import pytest

from agents_memory import evimem_direct_ablation as direct
from agents_memory import evimem_selected_revision as selected
from agents_memory import evimem_validation_chain as chain
from agents_memory import propmem_quality as quality
from agents_memory import sol_improvement as repair
from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_premise import source_catalog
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


def edit(*, old="Alpha", new="Alpha, Beta", source="D1:1", issue="incomplete_set"):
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
            "original_already_answers": False, "question_requires": "Alice's books",
            "missing_or_wrong_in_original": "Beta", "revision_repairs": "Both books",
        },
    }


KEEP = {"decision": "KEEP", "reason": "No repair needed."}
REJECT = {"verdict": "REJECT", "reason": "Insufficient evidence for restoration."}


def factory(values=None, *, responder=None, usage=True):
    queue = list(values) if values is not None else None
    requests = []

    def bind(stage):
        def create(**request):
            requests.append((stage, copy.deepcopy(request)))
            prompt = request["messages"][0]["content"]
            if queue is not None:
                if not queue:
                    pytest.fail("Unexpected model request")
                value = queue.pop(0)
            elif responder is not None:
                value = responder(stage, request)
            elif quality.RESTORE_VERIFY in prompt or quality.VERIFY in prompt:
                value = accept()
            elif chain.CRITIQUE_INSTRUCTIONS in prompt:
                value = {"critique": "Retain the supported answer."}
            elif stage.startswith(("GENERIC_REVISION/", "CRITIQUE_REWRITE/")):
                value = {"answer": "Alpha", "reason": "Supported answer."}
            else:
                value = KEEP
            if isinstance(value, Exception):
                raise value
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(value)), finish_reason="stop",
                )],
                model=request["model"],
                usage={"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14,
                       "completion_tokens_details": {"reasoning_tokens": 1}} if usage else None,
            )
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, requests


def run(system, client, *, arms=(direct.FINAL_ARM,), question=QUESTION, sc="Alpha", pg="Alpha",
        **kwargs):
    return direct.run_direct_ablation_arms(
        system, question, sc, pg, client, MODEL, BEHAVIOR, arms=arms, **kwargs,
    )


def edit_stage(result):
    return next((name, diag) for name, diag in result["diagnostics"]["stage_diagnostics"].items()
                if diag.get("component") == "EDIT")


@pytest.mark.parametrize("question,sc,pg,responses", [
    (QUESTION, "Alpha", "Alpha", [edit()]),
    (QUESTION, "Alpha", "None", [accept(), edit()]),
    (QUESTION, "Alpha", "None", [REJECT, KEEP]),
    (QUESTION, "Alpha", "Alpha", [edit(source="missing"), edit()]),
    (QUESTION, "Alpha", "Alpha", [edit(source="missing"), edit(source="missing")]),
    (QUESTION, "Alpha", "None", [accept(), edit(source="missing"), edit()]),
    (QUESTION, "Alpha", "Alpha", [KEEP]),
    ("Who wrote Alpha?", "Alice", "Alice", []),
    (QUESTION, "No.", "No.", []),
    ("Which book would Alice prefer?", "Alpha", "Alpha", [KEEP]),
])
def test_main_matches_selected_requests_answers_status_and_cost(
    system, question, sc, pg, responses,
):
    old_client, old_requests = factory(responses)
    original = selected.run_selected_revision(
        system, question, sc, pg, old_client, MODEL, BEHAVIOR, max_output_tokens=777,
    )
    new_client, new_requests = factory(responses)
    current = run(system, new_client, question=question, sc=sc, pg=pg,
                  max_output_tokens=777)[direct.FINAL_ARM]
    # Names are intentionally new; every actual model argument is byte-for-byte equal.
    assert [request for _, request in new_requests] == [request for _, request in old_requests]
    assert current["answer"] == original["answer"]
    for key in ("status", "logical_calls", "usage", "budget_exhausted"):
        assert current["diagnostics"][key] == original["diagnostics"][key]
    old_stages = list(original["diagnostics"]["stage_diagnostics"].values())
    new_stages = list(current["diagnostics"]["stage_diagnostics"].values())
    assert len(old_stages) == len(new_stages)
    for old, new in zip(old_stages, new_stages, strict=True):
        for key in ("status", "decision", "calls", "proposal", "proposal_validation",
                    "verification", "verification_validation", "allowed_operations"):
            assert old.get(key) == new.get(key)
    assert system.raw_sessions["session_1"].turns[0].text == "I wrote Alpha and Beta."


def test_main_and_no_ar_share_an_identical_edit_response(system):
    client, requests = factory([edit()])
    results = run(system, client, arms=(direct.FINAL_ARM, "DIRECT_NO_AR", "DIRECT_NO_ROUTE"))
    assert len(requests) == 1
    names = [edit_stage(result)[0] for result in results.values()]
    assert len(set(names)) == 1
    assert all(result["answer"] == "Alpha, Beta" for result in results.values())
    assert all(result["diagnostics"]["logical_calls"] == 1 for result in results.values())
    # Copies cannot leak a later mutation from one arm into another.
    edit_stage(results[direct.FINAL_ARM])[1]["decision"] = "mutated"
    assert edit_stage(results["DIRECT_NO_AR"])[1]["decision"] == "EDIT"


def test_main_requests_match_gold_hashes_from_pre_ablation_frozen_runtime(system):
    # Independently generated with the calibration150 runtime before the optional
    # helper flags existed. This also catches a common-mode change in both paths.
    client, requests = factory([accept(), edit()])
    result = run(system, client, pg="None", max_output_tokens=777)[direct.FINAL_ARM]
    assert [content_hash(request) for _, request in requests] == [
        "d1cb7a56c74bf08afc5959d0b554a1f1110e3a5a0db9b7110155c0b2088e917c",
        "7480d98e326afe84287aac9fe1ad7f97edf6ed1fd478be924396a23d6270b733",
    ]
    assert result["answer"] == "Alpha, Beta"


def test_shared_stage_identity_is_arm_order_independent(system):
    first_client, first_requests = factory([edit()])
    second_client, second_requests = factory([edit()])
    arms = (direct.FINAL_ARM, "DIRECT_NO_AR", "DIRECT_NO_ROUTE")
    first = run(system, first_client, arms=arms)
    second = run(system, second_client, arms=tuple(reversed(arms)))
    assert first_requests == second_requests
    assert first == second


def test_ar_veto_shares_edit_and_charges_ar_only_to_arms_using_it(system):
    client, requests = factory([REJECT, KEEP, KEEP])
    results = run(system, client, pg="None", arms=tuple(direct.COMPONENTS))
    assert len(requests) == 3  # AR + one shared bounded EDIT + independent unbounded EDIT.
    assert {arm: result["diagnostics"]["logical_calls"] for arm, result in results.items()} == {
        direct.FINAL_ARM: 2, "DIRECT_NO_AR": 1, "DIRECT_NO_ROUTE": 2, "DIRECT_NO_BOUNDS": 2,
    }
    assert edit_stage(results[direct.FINAL_ARM]) == edit_stage(results["DIRECT_NO_AR"])
    assert edit_stage(results[direct.FINAL_ARM]) == edit_stage(results["DIRECT_NO_ROUTE"])
    assert edit_stage(results["DIRECT_NO_BOUNDS"])[0] != edit_stage(results[direct.FINAL_ARM])[0]
    assert "DIRECT/AR" not in results["DIRECT_NO_AR"]["stages"]
    assert all(result["answer"] == "None" for result in results.values())


def test_ar_restoration_changes_edit_input_and_prevents_sharing(system):
    client, requests = factory([
        accept(), edit(), edit(old="None", new="Beta", issue="unsupported_abstention"),
    ])
    results = run(system, client, pg="None", arms=(direct.FINAL_ARM, "DIRECT_NO_AR"))
    assert len(requests) == 3
    assert results[direct.FINAL_ARM]["answer"] == "Alpha, Beta"
    assert results["DIRECT_NO_AR"]["answer"] == "Beta"
    assert edit_stage(results[direct.FINAL_ARM])[0] != edit_stage(results["DIRECT_NO_AR"])[0]
    assert '"candidate": "Alpha"' in requests[1][1]["messages"][0]["content"]
    assert '"candidate": "None"' in requests[2][1]["messages"][0]["content"]
    assert '"previous_candidate": "Alpha"' in requests[2][1]["messages"][0]["content"]


def test_route_deletion_only_activates_previously_unrouted_candidates(system):
    client, requests = factory([edit(old="Alice", new="Alice Smith", issue="wrong_fact")])
    results = run(system, client, question="Who wrote Alpha?", sc="Alice", pg="Alice",
                  arms=(direct.FINAL_ARM, "DIRECT_NO_AR", "DIRECT_NO_ROUTE"))
    assert len(requests) == 1
    assert results[direct.FINAL_ARM]["answer"] == results["DIRECT_NO_AR"]["answer"] == "Alice"
    assert results["DIRECT_NO_ROUTE"]["answer"] == "Alice Smith"
    assert edit_stage(results[direct.FINAL_ARM])[1]["execution"] == "unrouted"
    assert edit_stage(results["DIRECT_NO_ROUTE"])[1]["execution"] == "review"
    assert edit_stage(results[direct.FINAL_ARM])[0] == edit_stage(results["DIRECT_NO_AR"])[0]
    assert edit_stage(results[direct.FINAL_ARM])[0] != edit_stage(results["DIRECT_NO_ROUTE"])[0]
    assert all(result["diagnostics"]["original_edit_route"] is False for result in results.values())


def test_route_deletion_retains_quality_negative_answer_protection(system):
    client, requests = factory([])
    result = run(system, client, sc="No!", pg="No!", arms=("DIRECT_NO_ROUTE",))["DIRECT_NO_ROUTE"]
    assert result["answer"] == "No!" and not requests
    diag = edit_stage(result)[1]
    assert diag["status"] == "protected" and diag["allowed_operations"] == []
    assert diag["execution"] == "review"


def test_bounds_deletion_removes_only_the_limit_sentence_and_validation(system):
    proposal = edit(new="Alpha one two three four five six seven eight nine ten",
                    issue="missing_qualifier")
    client, requests = factory([proposal, proposal, proposal])
    results = run(system, client, arms=(direct.FINAL_ARM, "DIRECT_NO_BOUNDS"))
    assert len(requests) == 3
    assert results[direct.FINAL_ARM]["answer"] == "Alpha"
    assert results["DIRECT_NO_BOUNDS"]["answer"] == proposal["edits"][0]["new"]
    original_prompt = requests[0][1]["messages"][0]["content"]
    ablated_prompt = requests[2][1]["messages"][0]["content"]
    sentence = " Maximum NEW words by issue: " + json.dumps(quality.EDIT_ADDITION_LIMITS) + "."
    assert original_prompt.replace(sentence, "") == ablated_prompt
    assert quality.PROPOSE in ablated_prompt
    assert "Keep repairs to the missing phrase." in ablated_prompt
    assert sentence not in ablated_prompt
    assert edit_stage(results[direct.FINAL_ARM])[1]["status"] == "invalid_proposal"
    assert edit_stage(results["DIRECT_NO_BOUNDS"])[1]["enforce_edit_addition_limits"] is False


@pytest.mark.parametrize("proposal,candidate", [
    (edit(source="missing"), "Alpha"),
    (edit(old="missing"), "Alpha"),
    (edit(), "Alpha Alpha"),
    (edit(new="Alpha"), "Alpha"),
    (edit(new="None"), "Alpha"),
    (edit(new="x" * 8001), "Alpha"),
    (edit(issue="unknown"), "Alpha"),
    (edit(old="None", issue="incomplete_set"), "None"),
    (edit(old="2024-01-01", new="January 1, 2024", issue="time_precision"), "2024-01-01"),
    ({**edit(), "evidence_ids": []}, "Alpha"),
    ({**edit(), "evidence_ids": ["D1:1"] * 13}, "Alpha"),
    ({**edit(), "edits": []}, "Alpha"),
    ({**edit(), "edits": [{"old": "Alpha", "new": "Beta"}] * 4}, "Alpha"),
    ({**edit(), "edits": [{"old": "Alpha", "new": "Beta"},
                           {"old": "Al", "new": "Ba"}]}, "Alpha"),
])
def test_bounds_deletion_preserves_all_other_proposal_guards(system, proposal, candidate):
    catalog = source_catalog(list(system.raw_sessions.values()))
    result = quality.validate_proposal(
        proposal, candidate, candidate, ["EDIT"], catalog, enforce_edit_addition_limits=False,
    )
    assert not result["valid"]


def test_bounds_deletion_still_allows_8000_characters_and_valid_source_aliases(system):
    catalog = source_catalog(list(system.raw_sessions.values()))
    for source in ("D1:1", "session_1:turn=0"):
        result = quality.validate_proposal(
            edit(new="x" * 8000, source=source), "Alpha", "Alpha", ["EDIT"], catalog,
            enforce_edit_addition_limits=False,
        )
        assert result["valid"] and len(result["answer"]) == 8000


@pytest.mark.parametrize("pg,responses,expected", [
    ("Alpha", [edit(source="missing"), edit(source="missing")], 2),
    ("None", [accept(), edit(source="missing"), edit(source="missing")], 3),
])
def test_unused_ar_slot_never_funds_a_third_edit_attempt(system, pg, responses, expected):
    client, requests = factory(responses)
    result = run(system, client, pg=pg)[direct.FINAL_ARM]
    assert len(requests) == expected
    diag = edit_stage(result)[1]
    assert diag["stage_call_cap"] == diag["logical_calls"] == 2
    assert diag["status"] == "invalid_proposal"
    assert result["diagnostics"]["status"] == "complete"


def test_dispatch_preserves_unchanged_legacy_comparators_and_trace_accounting(system):
    old_client, old_requests = factory()
    legacy = tuple(arm for arm in direct.DEFAULT_ARMS if arm not in direct.COMPONENTS)
    old = chain.run_arms(system, QUESTION, "Alpha", "Alpha", old_client, MODEL, BEHAVIOR,
                         arms=legacy, max_calls_per_arm=3, max_output_tokens=777)
    client, requests = factory()
    results = run(system, client, arms=direct.DEFAULT_ARMS, max_output_tokens=777)
    assert tuple(results) == direct.DEFAULT_ARMS
    assert {arm: results[arm] for arm in legacy} == old
    assert requests[:len(old_requests)] == old_requests
    lookup = dict(requests)
    for result in results.values():
        stages = result["diagnostics"]["stage_diagnostics"]
        assert list(stages) == result["stages"]
        records = [record for stage in stages.values() for record in stage["request_records"]]
        assert len(records) == result["diagnostics"]["logical_calls"]
        assert len(records) <= 3
        assert result["diagnostics"]["usage"] == chain._usage(records)
        for record in records:
            assert record["request_sha256"] == content_hash(lookup[record["stage"]])
            assert record["requested_max_output_tokens"] == 777
            assert record["requested_model"] == MODEL
    assert len(requests) < sum(r["diagnostics"]["logical_calls"] for r in results.values())


def checkpoint_store():
    cache = {}

    def store(name, identity, work):
        if name in cache:
            old_identity, value = cache[name]
            if old_identity != identity:
                raise ValueError("Stage identity changed")
            return copy.deepcopy(value)
        value = work()
        if value["diagnostics"].get("status") != "request_error":
            cache[name] = (copy.deepcopy(identity), copy.deepcopy(value))
        return value

    return store, cache


def test_checkpoint_replay_preserves_shared_responses_and_logical_cost(system):
    store, cache = checkpoint_store()
    client, requests = factory([edit(), KEEP])
    first = run(system, client, arms=tuple(direct.COMPONENTS), stage_store=store)
    replay_client, replay_requests = factory([])
    second = run(system, replay_client, arms=tuple(direct.COMPONENTS), stage_store=store)
    assert first == second and not replay_requests
    assert len(requests) == 2 and len(cache) == 3  # zero-call AR plus two EDIT policies.
    identities = [identity for identity, _ in cache.values() if identity["component"] == "EDIT"]
    for identity in identities:
        assert not {"PG_sha256", "arm", "apply_route", "enable_ar"} & set(identity)
        stage_name = identity["stage"]
        assert stage_name == "DIRECT/EDIT/" + content_hash({
            key: value for key, value in identity.items() if key != "stage"
        })


@pytest.mark.parametrize("field,value", [
    ("stage_call_cap", 3), ("component", "AR"), ("candidate_sha256", "changed"),
    ("rules_sha256", "changed"), ("execution", "unrouted"),
    ("enforce_edit_addition_limits", False), ("logical_calls", 2),
])
def test_checkpoint_rejects_changed_stage_rules_or_cost(system, field, value):
    store, cache = checkpoint_store()
    client, _ = factory([KEEP])
    run(system, client, stage_store=store)
    name = next(name for name in cache if name.startswith("DIRECT/EDIT/"))
    cache[name][1]["diagnostics"][field] = value
    replay, _ = factory([])
    with pytest.raises(ValueError, match="cache does not match"):
        run(system, replay, stage_store=store)


def test_request_failure_remains_incomplete_and_redacted(system):
    client, requests = factory([TimeoutError("private transport detail")])
    result = run(system, client, pg="None")[direct.FINAL_ARM]
    assert len(requests) == 1 and result["answer"] == "None"
    assert result["diagnostics"]["status"] == "request_error"
    assert len(result["stages"]) == 1
    assert "private transport detail" not in json.dumps(result)


def test_unknown_usage_is_not_counted_as_known_zero(system):
    client, requests = factory([edit()], usage=False)
    result = run(system, client)[direct.FINAL_ARM]
    assert len(requests) == result["diagnostics"]["logical_calls"] == 1
    assert result["diagnostics"]["usage"]["calls_without_usage"] == 1
    assert result["diagnostics"]["usage"]["calls_with_usage"] == 0


@pytest.mark.parametrize("kwargs", [
    {"arms": ()}, {"arms": ("SC", "SC")}, {"arms": ("COVERAGE",)},
    {"max_calls_per_arm": 0}, {"max_calls_per_arm": 1}, {"max_calls_per_arm": True},
    {"max_output_tokens": 0}, {"max_output_tokens": True}, {"question": " "},
])
def test_invalid_run_configuration_fails_before_requests(system, kwargs):
    client, requests = factory([])
    with pytest.raises(ValueError):
        run(system, client, **kwargs)
    assert not requests


def test_policy_and_interface_freeze_only_the_intended_deletions():
    manifest = direct.policy_manifest()
    assert manifest["main_policy"] == selected.policy_manifest()
    assert manifest["call_slots"] == {"AR": 1, "EDIT": 2, "total": 3}
    assert manifest["edit_rules"]["answer_precision_limits"] == quality.EDIT_ADDITION_LIMITS
    assert manifest["edit_rules_without_addition_limits"]["answer_precision_limits"] is None
    assert manifest["edit_rules"]["proposal_prompt"] == quality.PROPOSE
    assert manifest["edit_rules_without_addition_limits"]["proposal_prompt"] == quality.PROPOSE
    assert manifest["edit_rules"]["verify_edit"] is False
    assert not {"reference", "category", "score", "case_id", "question_id"} & set(
        inspect.signature(direct.run_direct_ablation_arms).parameters
    )


@pytest.mark.parametrize("name", ["apply_route", "enforce_edit_addition_limits"])
def test_optional_control_flags_require_booleans(system, name):
    client, requests = factory([])
    with pytest.raises(ValueError, match="boolean"):
        repair.run_vcr(system, QUESTION, "Alpha", "Alpha", client, MODEL, BEHAVIOR, **{name: 0})
    assert not requests
