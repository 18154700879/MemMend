"""Frozen source/locality factors, selected-method equivalence and stage recovery."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion
from test_evimem_direct_ablation import (
    BEHAVIOR,
    KEEP,
    MODEL,
    QUESTION,
    REJECT,
    accept,
    checkpoint_store,
    edit,
    factory,
)
from test_evimem_direct_ablation import (
    system as direct_system,
)
from test_evimem_selected_runner import runner

from agents_memory import evimem_selected_revision as selected
from agents_memory import evimem_source_edit_factorial as factorial
from agents_memory import evimem_validation_chain as chain
from agents_memory import evimem_validation_transport as transport
from agents_memory import propmem_quality as quality
from agents_memory.checkpoint import content_hash
from agents_memory.propmem_premise import source_catalog

system = direct_system


def run(system, client, *, arms=factorial.DEFAULT_ARMS, question=QUESTION,
        sc="Alpha", pg="Alpha", **kwargs):
    return factorial.run_factorial_arms(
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
def test_source_patch_exactly_preserves_selected_requests_answers_and_costs(
    system, question, sc, pg, responses,
):
    old_client, old_requests = factory(responses)
    old = selected.run_selected_revision(
        system, question, sc, pg, old_client, MODEL, BEHAVIOR, max_output_tokens=2400,
    )
    new_client, new_requests = factory(responses)
    new = run(system, new_client, arms=("SOURCE_PATCH",), question=question, sc=sc, pg=pg)[
        "SOURCE_PATCH"
    ]
    assert [request for _, request in new_requests] == [request for _, request in old_requests]
    assert new["answer"] == old["answer"]
    for field in ("status", "logical_calls", "usage", "budget_exhausted"):
        assert new["diagnostics"][field] == old["diagnostics"][field]
    old_stages = list(old["diagnostics"]["stage_diagnostics"].values())
    new_stages = list(new["diagnostics"]["stage_diagnostics"].values())
    assert len(old_stages) == len(new_stages)
    for original, current in zip(old_stages, new_stages, strict=True):
        for field in ("status", "decision", "calls", "proposal", "proposal_validation",
                      "verification", "verification_validation", "allowed_operations"):
            assert original.get(field) == current.get(field)


def test_all_four_edit_prompts_receive_identical_raw_records_focus_and_inputs(system):
    client, requests = factory([KEEP] * 4)
    results = run(system, client)
    assert len(requests) == 4
    context, inputs = [], []
    for arm, (_, request) in zip(factorial.FACTORS, requests, strict=True):
        prompt = request["messages"][0]["content"]
        before, instructions = prompt.split(
            "\n\nREVIEW INSTRUCTIONS (apply these to the input below)\n", 1,
        )
        context.append(before)
        inputs.append(json.loads(prompt.split("\n\nINPUT\n", 1)[1]))
        assert "I wrote Alpha and Beta." in before and "D1:1" in before
        assert '"text": "I wrote Alpha and Beta."' in before
        require_sources, local_edits = factorial.FACTORS[arm]
        assert ("evidence_ids" in instructions) is require_sources
        assert ("Copy a turn-level source_id exactly" in instructions) is require_sources
        assert ("Maximum NEW words by issue" in instructions) is local_edits
        assert ("exact UNIQUE substring" in instructions) is local_edits
        assert "If the evidence or the information gap is uncertain, KEEP." in instructions
        assert "There are no reference answers or evaluation scores." in instructions
        assert "For an existing None, EDIT is permitted ONLY with issue unsupported_abstention" \
            in instructions
        assert results[arm]["diagnostics"]["original_edit_route"] is True
    assert len(set(context)) == 1
    assert all(value == inputs[0] for value in inputs)
    assert inputs[0]["candidate"] == inputs[0]["previous_candidate"] == "Alpha"
    assert inputs[0]["enabled_operations"] == ["EDIT"]
    assert set(inputs[0]) == {
        "question", "named_people", "candidate", "previous_candidate",
        "enabled_operations", "validation_feedback", "prior_proposal",
    }


@pytest.mark.parametrize("local_edits", [True, False])
@pytest.mark.parametrize("evidence_ids", [None, [], ["missing"], ["D1:1"] * 13])
def test_source_factor_removes_only_edit_coordinate_requirement(system, local_edits, evidence_ids):
    proposal = edit()
    if not local_edits:
        proposal.pop("edits")
        proposal["answer"] = "Alpha, Beta"
    if evidence_ids is None:
        proposal.pop("evidence_ids")
    else:
        proposal["evidence_ids"] = evidence_ids
    catalog = source_catalog(list(system.raw_sessions.values()))
    source = factorial.validate_proposal(
        proposal, "Alpha", "Alpha", ["EDIT"], catalog,
        require_sources=True, local_edits=local_edits,
    )
    no_source = factorial.validate_proposal(
        proposal, "Alpha", "Alpha", ["EDIT"], catalog,
        require_sources=False, local_edits=local_edits,
    )
    assert not source["valid"] and source["errors"]
    assert no_source["valid"] and no_source["answer"] == "Alpha, Beta"
    assert no_source["evidence"] == []


@pytest.mark.parametrize("proposal,candidate", [
    (edit(old="missing"), "Alpha"),
    (edit(), "Alpha Alpha"),
    (edit(new="Alpha"), "Alpha"),
    (edit(new="None"), "Alpha"),
    (edit(new="x" * 8001), "Alpha"),
    (edit(issue="unknown"), "Alpha"),
    (edit(old="None", issue="incomplete_set"), "None"),
    (edit(old="2024-01-01", new="January 1, 2024", issue="time_precision"), "2024-01-01"),
    ({**edit(), "edits": []}, "Alpha"),
    ({**edit(), "edits": [{"old": "Alpha", "new": "Beta"}] * 4}, "Alpha"),
    ({**edit(), "edits": [{"old": "Alpha", "new": "Beta"},
                          {"old": "Al", "new": "Ba"}]}, "Alpha"),
])
def test_no_source_patch_preserves_all_non_source_validation_errors(system, proposal, candidate):
    catalog = source_catalog(list(system.raw_sessions.values()))
    expected = quality.validate_proposal(proposal, candidate, candidate, ["EDIT"], catalog)
    actual = factorial.validate_proposal(
        proposal, candidate, candidate, ["EDIT"], catalog,
        require_sources=False, local_edits=True,
    )
    assert actual["errors"] == expected["errors"]
    assert not actual["valid"] and actual["answer"] == expected["answer"]


@pytest.mark.parametrize("require_sources", [True, False])
def test_full_rewrite_accepts_non_patch_answer_beyond_local_added_word_cap(system, require_sources):
    catalog = source_catalog(list(system.raw_sessions.values()))
    # This tests the mechanical word limit, not factual entailment by a semantic Judge.
    answer = "Alpha one two three four five six seven eight nine ten"
    patch = edit(new=answer, issue="missing_qualifier")
    rewrite = {key: value for key, value in patch.items() if key != "edits"}
    rewrite["answer"] = answer
    local = factorial.validate_proposal(
        patch, "Alpha", "Alpha", ["EDIT"], catalog,
        require_sources=require_sources, local_edits=True,
    )
    global_answer = factorial.validate_proposal(
        rewrite, "Alpha", "Alpha", ["EDIT"], catalog,
        require_sources=require_sources, local_edits=False,
    )
    assert not local["valid"] and any("new_words" in error for error in local["errors"])
    assert global_answer["valid"] and global_answer["answer"] == answer
    assert "edits" not in rewrite
    prompt = factorial.proposal_instructions(require_sources, False)
    assert "Preserve supported factual information." in prompt
    assert "KEEP if no genuine repair is needed." in prompt


@pytest.mark.parametrize("require_sources", [True, False])
@pytest.mark.parametrize("candidate,answer,issue,error", [
    ("Alpha", "", "wrong_fact", "empty_or_invalid_answer"),
    ("Alpha", "x" * 8001, "wrong_fact", "empty_or_invalid_answer"),
    ("Alpha", "None", "wrong_fact", "use_abstain_not_edit_for_rejection"),
    ("Alpha", "Alpha", "wrong_fact", "rewrite_must_change_answer_or_use_keep"),
    ("Alpha", "Beta", "unknown", "unknown_edit_issue"),
    ("None", "Alpha", "incomplete_set", "existing_refusal_needs_actual_answer_not_explanation"),
    ("2024-01-01", "January 1, 2024", "time_precision",
     "already_exact_calendar_day_not_a_precision_repair"),
])
def test_rewrite_preserves_refusal_issue_date_and_size_guards(
    system, require_sources, candidate, answer, issue, error,
):
    proposal = {"decision": "EDIT", "reason": "A claimed gap.", "issue": issue,
                "answer": answer, "evidence_ids": ["D1:1"]}
    result = factorial.validate_proposal(
        proposal, candidate, candidate, ["EDIT"],
        source_catalog(list(system.raw_sessions.values())),
        require_sources=require_sources, local_edits=False,
    )
    assert not result["valid"] and error in result["errors"]


@pytest.mark.parametrize("question,candidate", [
    (QUESTION, "No!"), ("Who wrote Alpha?", "Alice"),
])
def test_all_four_arms_share_unrouted_or_protected_behavior(system, question, candidate):
    client, requests = factory([])
    values = run(system, client, question=question, sc=candidate, pg=candidate)
    assert not requests
    assert all(value["answer"] == candidate for value in values.values())
    assert all(value["diagnostics"]["logical_calls"] == 0 for value in values.values())
    for arm in factorial.FACTORS:
        assert values[arm]["diagnostics"]["original_edit_route"] is False


def test_four_arms_share_exact_ar_but_use_distinct_edit_requests(system):
    client, requests = factory([accept(), KEEP, KEEP, KEEP, KEEP])
    values = run(system, client, pg="None")
    assert list(values) == list(factorial.DEFAULT_ARMS)
    assert len(requests) == 5
    assert values["SC"]["answer"] == "Alpha" and values["PG"]["answer"] == "None"
    assert values["SC"]["diagnostics"]["logical_calls"] == 0
    assert values["PG"]["diagnostics"]["logical_calls"] == 0
    ar_values, edit_names = [], []
    for arm, factors in factorial.FACTORS.items():
        value = values[arm]
        diagnostics = value["diagnostics"]
        ar_values.append(diagnostics["stage_diagnostics"]["FACTORIAL/AR"])
        edit_names.append(edit_stage(value)[0])
        assert value["answer"] == "Alpha" and diagnostics["logical_calls"] == 2
        assert diagnostics["factors"] == {
            "require_edit_source_coordinates": factors[0], "local_edit_policy": factors[1],
        }
        stage_records = [record for stage in diagnostics["stage_diagnostics"].values()
                         for record in stage["request_records"]]
        assert diagnostics["usage"] == chain._usage(stage_records)
        assert all(record["requested_max_output_tokens"] == 2400 for record in stage_records)
    assert len({content_hash(value) for value in ar_values}) == 1
    assert len(set(edit_names)) == 4
    assert len(requests) < sum(value["diagnostics"]["logical_calls"] for value in values.values())


@pytest.mark.parametrize("pg,expected_calls,per_arm", [("Alpha", 8, 2), ("None", 9, 3)])
def test_edit_has_two_attempts_and_never_reuses_an_unused_ar_slot(
    system, pg, expected_calls, per_arm,
):
    invalid = {"decision": "EDIT"}  # The required reason is absent in every factor cell.
    responses = ([accept()] if pg == "None" else []) + [invalid] * 8
    client, requests = factory(responses)
    values = run(system, client, pg=pg)
    assert len(requests) == expected_calls
    for arm in factorial.FACTORS:
        assert values[arm]["diagnostics"]["logical_calls"] == per_arm
        assert values[arm]["answer"] == "Alpha"
        _, stage = edit_stage(values[arm])
        assert stage["logical_calls"] == stage["stage_call_cap"] == 2
        assert stage["status"] == "invalid_proposal"
        assert values[arm]["diagnostics"]["status"] == "complete"


def test_checkpoint_replay_reuses_ar_and_each_independent_edit_and_detects_tampering(system):
    store, cache = checkpoint_store()
    client, requests = factory([accept(), KEEP, KEEP, KEEP, KEEP])
    first = run(system, client, pg="None", stage_store=store)
    replay, replay_requests = factory([])
    assert run(system, replay, pg="None", stage_store=store) == first
    assert len(requests) == len(cache) == 5 and not replay_requests
    identities = [identity for identity, _ in cache.values() if identity["component"] == "EDIT"]
    assert len({identity["rules_sha256"] for identity in identities}) == 4
    for identity in identities:
        assert identity["stage"] == "FACTORIAL/EDIT/" + content_hash({
            key: value for key, value in identity.items() if key != "stage"
        })
    edit_name = next(name for name in cache if "/EDIT/" in name)
    cache[edit_name][1]["diagnostics"]["stage_call_cap"] = 3
    with pytest.raises(ValueError, match="checkpoint does not match"):
        run(system, replay, pg="None", stage_store=store)


@pytest.mark.parametrize("fail_ar", [True, False])
def test_failed_stages_remain_incomplete_and_resume_without_repeating_completed_stages(
    system, fail_ar,
):
    store, cache = checkpoint_store()
    if fail_ar:
        responses = [TimeoutError("PRIVATE_ERROR")]
    else:
        responses = [accept(), KEEP, TimeoutError("PRIVATE_ERROR"), KEEP, KEEP]
    client, requests = factory(responses)
    first = run(system, client, pg="None", stage_store=store)
    incomplete = [arm for arm in factorial.FACTORS
                  if first[arm]["diagnostics"]["status"] == "request_error"]
    assert incomplete == (list(factorial.FACTORS) if fail_ar else ["NO_SOURCE_PATCH"])
    assert "PRIVATE_ERROR" not in json.dumps(first)
    expected_retry_calls = 5 if fail_ar else 1
    retry, retry_requests = factory([accept(), KEEP, KEEP, KEEP, KEEP] if fail_ar else [KEEP])
    recovered = run(system, retry, pg="None", stage_store=store)
    assert len(retry_requests) == expected_retry_calls
    assert all(value["diagnostics"]["status"] == "complete" for value in recovered.values())
    assert all(recovered[arm]["answer"] == "Alpha" for arm in factorial.FACTORS)
    assert all(recovered[arm]["diagnostics"]["logical_calls"] == 2 for arm in factorial.FACTORS)
    assert len(cache) == 5
    assert len(requests) == (1 if fail_ar else 5)


def test_method_identity_has_no_gold_interface_and_source_policy_never_changes_ar():
    forbidden = {"reference", "category", "score", "scores", "targets", "case_id", "question_id"}
    assert not forbidden & set(inspect.signature(factorial.run_factorial_arms).parameters)
    manifest = factorial.policy_manifest()
    assert manifest["AR"] == selected.policy_manifest()["AR"]
    assert manifest["slots"] == {"AR": 1, "EDIT": 2, "total": 3}
    assert manifest["no_reallocation"] is True
    assert set(manifest["edit_rules"]) == set(factorial.FACTORS)
    assert len({content_hash(rules) for rules in manifest["edit_rules"].values()}) == 4
    for arm, (sources, local) in factorial.FACTORS.items():
        rules = manifest["edit_rules"][arm]
        assert rules["require_edit_source_coordinates"] is sources
        assert rules["local_edit_policy"] is local
        assert rules["semantic_verifier"] is False
        assert rules["allowed_operations"] == ["EDIT"]
        assert rules["issue_whitelist"] == sorted(quality.EDIT_ISSUES)
        assert rules["answer_character_cap"] == 8000
        assert rules["new_word_limits"] == (quality.EDIT_ADDITION_LIMITS if local else None)
    assert manifest["edit_rules"]["SOURCE_PATCH"]["proposal_instructions"] == quality.PROPOSE


def test_failed_second_proposal_resumes_from_first_successful_request_cache(system, tmp_path):
    physical_requests = []
    responses = [{"decision": "EDIT"}, TimeoutError("PRIVATE_ERROR"), KEEP]

    def create(**request):
        physical_requests.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return ChatCompletion.model_validate({
            "id": f"offline-{len(physical_requests)}", "object": "chat.completion", "created": 1,
            "model": "gpt-5.6-sol-2026-07-09",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps(response),
            }}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30,
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        })

    base = SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )

    def bound(stage):
        return transport.bound_client(
            base, tmp_path, "frozen_test_run", "case", stage, MODEL, "low", 2400,
            response_model="gpt-5.6-sol-2026-07-09",
        )

    store = runner.checked_stage(tmp_path / "stages", "frozen_test_run", "case")
    arm = "NO_SOURCE_REWRITE"
    failed = run(system, bound, arms=(arm,), stage_store=store)[arm]
    assert failed["diagnostics"]["status"] == "request_error"
    assert len(physical_requests) == 2
    recovered = run(system, bound, arms=(arm,), stage_store=store)[arm]
    assert recovered["diagnostics"]["status"] == "complete"
    assert recovered["diagnostics"]["logical_calls"] == 2
    assert len(physical_requests) == 3
    assert physical_requests[1] == physical_requests[2]
    assert physical_requests[0] != physical_requests[1]
    assert run(system, bound, arms=(arm,), stage_store=store)[arm] == recovered
    assert len(physical_requests) == 3
    usage = transport.usage_for_stages(tmp_path, "case", "FACTORIAL/EDIT/")
    assert usage["calls"] == 2 and usage["failed_attempts"] == 1
    assert usage["usage_complete"] is True


@pytest.mark.parametrize("kwargs", [
    {"arms": ()}, {"arms": ("SC", "SC")}, {"arms": ("COVERAGE",)},
    {"max_calls_per_arm": 0}, {"max_calls_per_arm": 1}, {"max_calls_per_arm": True},
    {"max_output_tokens": 0}, {"max_output_tokens": True}, {"max_output_tokens": 777},
    {"question": " "},
])
def test_invalid_method_configuration_fails_before_requests(system, kwargs):
    client, requests = factory([])
    with pytest.raises(ValueError):
        run(system, client, **kwargs)
    assert not requests
