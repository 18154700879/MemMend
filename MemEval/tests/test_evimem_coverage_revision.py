"""Coverage mechanisms use real inference code with traceable offline clients."""

from __future__ import annotations

import copy
import inspect
import json
from types import SimpleNamespace

import pytest

from agents_memory import evimem_coverage_revision as coverage
from agents_memory import evimem_selected_revision as selected
from agents_memory import evimem_validation_chain as chain
from agents_memory import propmem_quality as quality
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
    session = RawSession("session_1", 0, "1 January, 2024", (
        RawTurn(0, "Alice", "I wrote Alpha and Beta. RAW_SOURCE_SENTINEL_A.", "D1:1"),
        RawTurn(1, "Bob", "I read them. RAW_SOURCE_SENTINEL_B.", "D1:2"),
    ))
    value.raw_sessions = {session.session_id: session}
    return value


def accept():
    return {
        "verdict": "ACCEPT", "premise": "SUPPORTED", "reason": "Alice wrote these books.",
        "evidence_ids": ["D1:1"],
        "checks": dict.fromkeys((
            "evidence_supports_answer", "answers_required_information",
            "preserves_supported_information", "no_unnecessary_additions", "substantive_repair",
        ), True),
        "comparison": {
            "original_already_answers": False, "question_requires": "Alice's books",
            "missing_or_wrong_in_original": "The refusal omits the books",
            "revision_repairs": "Restore a supported answer",
        },
    }


def plan(*, status="supported", ids=None, summary="The author has written both books."):
    return {"facets": [{
        "id": "F1", "requirement": "All books written by Alice", "status": status,
        "evidence_ids": ["D1:1"] if ids is None else ids, "summary": summary,
    }]}


def edit(*, old="Alpha", new="Alpha, Beta", source="D1:1", issue="incomplete_set"):
    return {
        "decision": "EDIT", "reason": "The requested list omits a supported member.",
        "issue": issue, "evidence_ids": [source], "edits": [{"old": old, "new": new}],
    }


def factory(values=None, *, use_usage=True):
    queue, requests = (list(values) if values is not None else None), []

    def bind(stage):
        def create(**request):
            requests.append((stage, copy.deepcopy(request)))
            prompt = request["messages"][0]["content"]
            if queue is not None:
                if not queue:
                    pytest.fail("Unexpected extra model request")
                value = queue.pop(0)
            elif coverage.PLANNER_INSTRUCTIONS in prompt:
                value = plan()
            elif coverage.PROPOSER_INSTRUCTIONS in prompt:
                payload = json.loads(prompt.split("\n\nINPUT\n")[1])
                candidate = payload["current_answer"]
                value = edit(old=candidate, issue=(
                    "unsupported_abstention" if candidate == "None" else "incomplete_set"
                ))
            elif stage.startswith("GENERIC_REVISION/"):
                value = {"answer": "Alpha, Beta", "reason": "Both books."}
            elif quality.RESTORE_VERIFY in prompt or quality.VERIFY in prompt:
                value = accept()
            else:
                value = edit()
            if isinstance(value, Exception):
                raise value
            finish = "stop"
            if isinstance(value, tuple):
                value, finish = value
            text = value if isinstance(value, str) else json.dumps(value)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text),
                                         finish_reason=finish)],
                model=request["model"],
                usage={"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18,
                       "completion_tokens_details": {"reasoning_tokens": 2}} if use_usage else None,
            )
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, requests


def run(system, client, *, question=QUESTION, sc="Alpha", pg="None", **kwargs):
    return coverage.run_coverage_arms(
        system, question, sc, pg, client, MODEL, BEHAVIOR, **kwargs,
    )


def payload(request):
    return json.loads(request["messages"][0]["content"].split("\n\nINPUT\n")[1])


def test_all_arms_share_ar_plan_but_have_independent_edit_requests(system):
    client, requests = factory()
    result = run(system, client)
    assert tuple(result) == coverage.ARMS
    assert result["SC"]["answer"] == "Alpha" and result["PG"]["answer"] == "None"
    assert all(result[arm]["answer"] == "Alpha, Beta" for arm in coverage.ARMS[2:])
    expected = dict(zip(coverage.ARMS, [0, 0, 3, 2, 3, 2, 2, 3]))
    assert {arm: r["diagnostics"]["logical_calls"] for arm, r in result.items()} == expected
    assert len(requests) == 11  # shared AR/plan + four edits + old selected 2 + generic 3
    assert sum(s.startswith("COVERAGE/AR/") for s, _ in requests) == 1
    assert sum(s.startswith("COVERAGE/PLAN/") for s, _ in requests) == 1
    assert len({s for s, _ in requests}) == len(requests)
    full = result["COVERAGE"]["diagnostics"]["stage_diagnostics"]
    no_text = result["COVERAGE_NO_SOURCE_TEXT"]["diagnostics"]["stage_diagnostics"]
    assert full["COVERAGE/AR"] == no_text["COVERAGE/AR"]
    assert full["COVERAGE/PLAN"] == no_text["COVERAGE/PLAN"]
    assert full["COVERAGE/AR"]["calls"][0]["stage"] == "semantic_verification"
    for arm in coverage.COMPONENTS:
        diag = result[arm]["diagnostics"]
        assert diag["status"] == "complete"
        assert diag["usage"]["total_tokens"] == 18 * expected[arm]
        assert diag["usage"]["reasoning_tokens"] == 2 * expected[arm]
        assert diag["usage"]["calls_without_usage"] == 0
        assert sum(d["logical_calls"] for d in diag["stage_diagnostics"].values()) == expected[arm]
        for stage, data in diag["stage_diagnostics"].items():
            assert all(r["stage"].startswith(stage + "/") for r in data["request_records"])
            for record in data["request_records"]:
                assert record["request_sha256"] == content_hash(dict(requests)[record["stage"]])


def test_planner_has_question_and_raw_sources_but_no_answers_or_targets(system):
    client, requests = factory([plan(), {"decision": "KEEP", "reason": "Complete."}])
    result = run(system, client, sc="SC_PRIVATE_CANDIDATE", pg="PG_PRIVATE_CANDIDATE",
                 arms=("COVERAGE_NO_AR",))
    planner_payload = payload(requests[0][1])
    assert set(planner_payload) == {"question", "original_records"}
    assert "SC_PRIVATE_CANDIDATE" not in requests[0][1]["messages"][0]["content"]
    assert "PG_PRIVATE_CANDIDATE" not in requests[0][1]["messages"][0]["content"]
    assert "RAW_SOURCE_SENTINEL_A" in planner_payload["original_records"]
    assert "RAW_SOURCE_SENTINEL_B" in planner_payload["original_records"]
    assert result["COVERAGE_NO_AR"]["answer"] == "PG_PRIVATE_CANDIDATE"


def test_source_text_ablation_omits_original_and_resolved_records_only(system):
    client, requests = factory()
    results = run(system, client, arms=("COVERAGE", "COVERAGE_NO_SOURCE_TEXT"))
    full_payload = payload(next(r for s, r in requests if s == "COVERAGE/EDIT/call_1"))
    no_text_payload = payload(next(
        r for s, r in requests if s == "COVERAGE/NO_SOURCE_TEXT_EDIT/call_1"
    ))
    assert {k: v for k, v in full_payload.items() if k not in {
        "original_records", "resolved_sources",
    }} == no_text_payload
    assert "RAW_SOURCE_SENTINEL" not in json.dumps(no_text_payload)
    assert no_text_payload["coverage_plan"] == plan()
    assert "RAW_SOURCE_SENTINEL_A" in full_payload["resolved_sources"]["F1"][0]["text"]
    assert full_payload["resolved_sources"]["F1"][0]["speaker"] == "Alice"
    assert full_payload["resolved_sources"]["F1"][0]["timestamp"] == "1 January, 2024"
    diag = results["COVERAGE_NO_SOURCE_TEXT"]["diagnostics"]["stage_diagnostics"]
    assert diag["COVERAGE/NO_SOURCE_TEXT_EDIT"]["proposal_validation"]["evidence"][0]["text"]
    assert "semantic truth" in diag["COVERAGE/NO_SOURCE_TEXT_EDIT"][
        "proposal_validation"
    ]["source_guard_scope"]


def test_no_plan_keeps_raw_sources_and_no_ar_starts_pg(system):
    client, requests = factory()
    run(system, client, arms=("COVERAGE_NO_PLAN", "COVERAGE_NO_AR"))
    no_plan = payload(next(r for s, r in requests if s == "COVERAGE/NO_PLAN_EDIT/call_1"))
    no_ar = payload(next(r for s, r in requests if s == "COVERAGE/NO_AR_EDIT/call_1"))
    assert "coverage_plan" not in no_plan and "original_records" in no_plan
    assert "resolved_sources" not in no_plan and no_plan["current_answer"] == "Alpha"
    assert no_ar["current_answer"] == "None" and no_ar["previous_SC_answer"] == "Alpha"
    assert "coverage_plan" in no_ar and "original_records" in no_ar


@pytest.mark.parametrize("question,candidate", [
    ("Where does Alice live?", "Paris"), ("Did Alice write a book?", "No."),
    ("Why did Alice move?", "For work"),
])
def test_short_factoids_negatives_and_why_questions_are_all_reviewed(system, question, candidate):
    client, requests = factory([plan(), {"decision": "KEEP", "reason": "Already complete."}])
    result = run(system, client, question=question, sc=candidate, pg=candidate, arms=("COVERAGE",))
    assert result["COVERAGE"]["answer"] == candidate and len(requests) == 2
    assert requests[0][0] == "COVERAGE/PLAN/call_1" and requests[1][0] == "COVERAGE/EDIT/call_1"


@pytest.mark.parametrize("budget,full_calls,no_ar_calls", [(1, 1, 1), (2, 2, 2), (3, 3, 2)])
def test_total_budget_counts_shared_work_without_reallocation(
    system, budget, full_calls, no_ar_calls,
):
    client, requests = factory()
    result = run(system, client, max_calls_per_arm=budget,
                 arms=("COVERAGE", "COVERAGE_NO_AR", "COVERAGE_NO_PLAN"))
    assert result["COVERAGE"]["diagnostics"]["logical_calls"] == full_calls
    assert result["COVERAGE_NO_AR"]["diagnostics"]["logical_calls"] == no_ar_calls
    assert result["COVERAGE"]["diagnostics"]["budget_exhausted"] is (budget < 3)
    assert result["COVERAGE"]["answer"] == ("Alpha, Beta" if budget == 3 else "Alpha")
    assert result["COVERAGE_NO_PLAN"]["diagnostics"]["logical_calls"] == min(2, budget)
    assert all(r["diagnostics"]["logical_calls"] <= budget for r in result.values())
    assert all(stage.count("call_1") == 1 for stage, _ in requests)


def test_unused_and_deleted_slots_never_buy_extra_proposals(system):
    client, requests = factory()
    result = run(system, client, pg="Alpha", max_calls_per_arm=7,
                 arms=("COVERAGE", "COVERAGE_NO_PLAN", "COVERAGE_NO_AR"))
    assert [result[a]["diagnostics"]["logical_calls"] for a in result] == [2, 1, 2]
    assert len(requests) == 4  # one shared planner and exactly three proposals


def test_same_caps_and_source_identity_reach_new_and_legacy_arms(system):
    client, requests = factory()
    result = run(system, client, max_output_tokens=777)
    assert all(r["max_completion_tokens"] == 777 and "max_tokens" not in r for _, r in requests)
    identity_fields = ("question_sha256", "evidence_sha256", "SC_sha256", "PG_sha256")
    base = result["PG"]["diagnostics"]["input_identity"]
    assert all(all(r["diagnostics"]["input_identity"][k] == base[k] for k in identity_fields)
               for r in result.values())


def test_all_json_mode_prompts_explicitly_mention_json_for_gateway_compatibility(system):
    client, requests = factory()
    run(system, client)
    json_requests = [
        request for _, request in requests
        if request.get("response_format", {}).get("type") == "json_object"
    ]
    assert len(json_requests) == len(requests) == 11
    for request in json_requests:
        messages = "\n".join(message["content"] for message in request["messages"])
        assert "json" in messages.casefold()


@pytest.mark.parametrize("bad", [
    plan(ids=["unknown"]), plan(ids=[]), plan(status="invented"),
    {"facets": []}, {"facets": [plan()["facets"][0]] * 9},
    {"facets": [plan()["facets"][0], plan()["facets"][0]]},
    plan(summary="x" * 801), {**plan(), "answer": "forbidden extra field"},
])
def test_invalid_plans_keep_completed_answer_without_retry_or_proposal(system, bad):
    client, requests = factory([accept(), bad])
    result = run(system, client, arms=("COVERAGE", "COVERAGE_NO_SOURCE_TEXT"))
    assert len(requests) == 2
    for value in result.values():
        assert value["answer"] == "Alpha" and value["diagnostics"]["status"] == "complete"
        diagnostic = value["diagnostics"]["stage_diagnostics"]["COVERAGE/PLAN"]
        assert diagnostic["status"] == "invalid_plan"


def test_unresolved_plan_can_omit_citations_and_cannot_inject_resolved_quotes(system):
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert coverage.validate_plan(plan(status="unresolved", ids=[]), catalog)["valid"]
    injected = plan()
    injected["facets"][0]["text"] = "Fake original evidence"
    assert not coverage.validate_plan(injected, catalog)["valid"]
    assert "Do not hallucinate information for unresolved facets" in coverage.PROPOSER_INSTRUCTIONS


@pytest.mark.parametrize("bad", [
    edit(source="unknown"), edit(old="missing"), edit(new="None"),
    edit(new="No information is available about this event."),
    edit(new="I cannot determine the answer from the records."),
    edit(issue="unknown"), edit(new="x" * 8001),
    {**edit(), "answer": "a disallowed final answer field"},
    {**edit(), "edits": [{"old": "Alpha", "new": "Beta", "quote": "extra"}]},
    {**edit(), "edits": [{"old": "Alpha", "new": "Beta"}] * 4},
])
def test_invalid_edit_cannot_pass_either_source_text_arm(system, bad):
    client, requests = factory([accept(), plan(), bad, bad])
    result = run(system, client, arms=("COVERAGE", "COVERAGE_NO_SOURCE_TEXT"))
    assert len(requests) == 4
    for value in result.values():
        assert value["answer"] == "Alpha"
        stage = value["diagnostics"]["stage_diagnostics"][value["stages"][-1]]
        assert stage["status"] == "invalid_proposal" and not stage["proposal_validation"]["valid"]


def test_exact_replacements_reject_ambiguous_or_overlapping_anchors(system):
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert not coverage.validate_proposal(edit(), "Alpha Alpha", catalog)["valid"]
    bad = {**edit(), "edits": [{"old": "Alpha", "new": "Beta"},
                               {"old": "lpha", "new": "Gamma"}]}
    assert not coverage.validate_proposal(bad, "Alpha", catalog)["valid"]
    valid = {**edit(), "edits": [{"old": "Alpha", "new": "Alpha and Gamma"},
                                 {"old": "Beta", "new": "Delta"}]}
    result = coverage.validate_proposal(valid, "Alpha, Beta", catalog)
    assert result["valid"] and result["answer"] == "Alpha and Gamma, Delta"


@pytest.mark.parametrize("ids", [[], ["D1:1"] * 13, ["D1:1", "D1:1"],
                                 ["D1:1", "session_1:turn=0"], "D1:1"])
def test_proposal_citations_require_one_to_twelve_distinct_real_sources(system, ids):
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert not coverage.validate_proposal({**edit(), "evidence_ids": ids}, "Alpha", catalog)[
        "valid"
    ]


def test_planner_bounds_total_sources_and_per_facet_aliases(system):
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert not coverage.validate_plan(plan(ids=["D1:1", "session_1:turn=0"]), catalog)["valid"]
    for index in range(30):
        catalog[f"extra{index}"] = {"source_id": f"extra{index}", "text": "source text"}
    facets = []
    for index in range(5):
        facet = plan(ids=[f"extra{i}" for i in range(index * 5, index * 5 + 5)])["facets"][0]
        facets.append({**facet, "id": f"F{index}"})
    assert "too_many_plan_sources" in coverage.validate_plan({"facets": facets}, catalog)["errors"]
    assert not coverage.validate_plan(plan(ids=[f"extra{i}" for i in range(7)]), catalog)["valid"]


def test_answer_character_bound_and_existing_refusal_issue_are_enforced(system):
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert coverage.validate_proposal(edit(new="x" * 8000), "Alpha", catalog)["valid"]
    assert not coverage.validate_proposal(edit(new="x" * 8001), "Alpha", catalog)["valid"]
    assert not coverage.validate_proposal(edit(old="None"), "None", catalog)["valid"]
    value = coverage.validate_proposal(
        edit(old="None", issue="unsupported_abstention"), "None", catalog,
    )
    assert value["valid"] and value["answer"] == "Alpha, Beta"


def test_complete_causal_repair_has_no_legacy_issue_word_addition_cap(system):
    extra = "Alpha because of the severe flooding and the need to support her family near work"
    proposal = edit(new=extra, issue="missing_qualifier")
    catalog = source_catalog(list(system.raw_sessions.values()))
    legacy = quality.validate_proposal(proposal, "Alpha", "Alpha", ["EDIT"], catalog)
    assert not legacy["valid"]
    client, _ = factory([plan(), proposal])
    result = run(system, client, pg="Alpha", arms=("COVERAGE",))
    assert result["COVERAGE"]["answer"] == extra
    # This tests protocol acceptance, not factual truth: the mock citation exists,
    # but its content does not support this fabricated causal explanation.
    diag = result["COVERAGE"]["diagnostics"]["stage_diagnostics"]["COVERAGE/EDIT"]
    assert diag["status"] == "accepted_direct"
    assert "not semantic truth" in diag["proposal_validation"]["source_guard_scope"]


@pytest.mark.parametrize("failure_stage", ["AR", "PLAN", "EDIT"])
def test_request_failures_are_not_completed_keeps(system, failure_stage):
    prefix = {"AR": [], "PLAN": [accept()], "EDIT": [accept(), plan()]}[failure_stage]
    client, requests = factory([*prefix, TimeoutError("private transport detail")])
    result = run(system, client, arms=("COVERAGE",))["COVERAGE"]
    assert result["diagnostics"]["status"] == "request_error"
    assert result["diagnostics"]["logical_calls"] == len(requests) == len(prefix) + 1
    assert result["answer"] == ("None" if failure_stage == "AR" else "Alpha")
    assert "private transport detail" not in json.dumps(result)


@pytest.mark.parametrize("response", ["not json", (plan(), "length")])
def test_incomplete_planner_response_never_becomes_a_valid_plan(system, response):
    client, requests = factory([response])
    result = run(system, client, arms=("COVERAGE_NO_AR",))["COVERAGE_NO_AR"]
    assert len(requests) == 1 and result["answer"] == "None"
    assert result["diagnostics"]["stage_diagnostics"]["COVERAGE/PLAN"]["status"] == "invalid_plan"


def test_unknown_usage_is_recorded_explicitly(system):
    client, requests = factory(use_usage=False)
    result = run(system, client, arms=("COVERAGE",))["COVERAGE"]
    assert len(requests) == result["diagnostics"]["logical_calls"] == 3
    assert result["diagnostics"]["usage"]["calls_without_usage"] == 3


def checkpoint_store():
    cache = {}

    def store(name, identity, work):
        if name in cache:
            old_identity, value = cache[name]
            if identity != old_identity:
                raise ValueError("checkpoint identity changed")
            return copy.deepcopy(value)
        value = work()
        if value["diagnostics"].get("status") != "request_error":
            cache[name] = (copy.deepcopy(identity), copy.deepcopy(value))
        return value

    return store, cache


def test_cache_resume_preserves_requests_planner_identity_and_logical_cost(system):
    store, cache = checkpoint_store()
    client, requests = factory()
    result = run(system, client, stage_store=store)
    assert run(system, client, stage_store=store) == result
    assert len(requests) == 11
    identity = cache["COVERAGE/PLAN"][0]
    assert not set(identity) & {"SC_sha256", "PG_sha256", "candidate_sha256", "entity_names"}
    assert identity["evidence_sha256"] == result["COVERAGE"]["diagnostics"][
        "input_identity"
    ]["evidence_sha256"]
    assert identity["policy_sha256"] == content_hash(coverage.policy_manifest())
    with pytest.raises(ValueError, match="identity changed"):
        run(system, client, sc="A changed SC answer", stage_store=store)
    assert len(requests) == 11


def test_question_only_plan_is_reused_after_answers_change(system):
    store, _ = checkpoint_store()

    def plan_only_store(name, identity, work):
        return store(name, identity, work) if name == "COVERAGE/PLAN" else work()

    client, requests = factory()
    run(system, client, arms=("COVERAGE_NO_AR",), stage_store=plan_only_store)
    run(system, client, sc="New SC", pg="New PG", arms=("COVERAGE_NO_AR",),
        stage_store=plan_only_store)
    assert len(requests) == 3
    assert sum(name.startswith("COVERAGE/PLAN/") for name, _ in requests) == 1


def test_failure_resume_reuses_completed_ar_and_plan_only(system):
    store, _ = checkpoint_store()
    client, requests = factory([accept(), plan(), TimeoutError("failure"), edit()])
    first = run(system, client, arms=("COVERAGE",), stage_store=store)["COVERAGE"]
    assert first["diagnostics"]["status"] == "request_error"
    second = run(system, client, arms=("COVERAGE",), stage_store=store)["COVERAGE"]
    assert second["answer"] == "Alpha, Beta" and len(requests) == 4
    assert second["diagnostics"]["logical_calls"] == 3


@pytest.mark.parametrize("tamper", ["identity", "namespace", "cost"])
def test_corrupt_cache_fails_before_becoming_a_valid_result(system, tamper):
    def store(name, identity, work):
        value = work()
        if tamper == "identity":
            value["diagnostics"]["input_identity_sha256"] = "wrong"
        elif tamper == "namespace":
            value["diagnostics"]["request_records"][0]["stage"] = "OTHER/call_1"
        else:
            value["diagnostics"]["logical_calls"] = 0
        return value

    client, _ = factory([accept()])
    with pytest.raises(ValueError, match="Coverage stage cache"):
        run(system, client, arms=("COVERAGE",), stage_store=store)


def test_old_selected_and_generic_comparators_remain_identical(system):
    arms = ("SC", "PG", "NO_VAR_DIRECT", "GENERIC_REVISION")
    client_a, requests_a = factory()
    client_b, requests_b = factory()
    actual = run(system, client_a, arms=arms)
    expected = selected.run_selected_arms(
        system, QUESTION, "Alpha", "None", client_b, MODEL, BEHAVIOR, arms=arms,
    )
    assert actual == expected and requests_a == requests_b
    assert "COVERAGE" not in chain.ARMS and "COVERAGE" not in selected.ARMS


def test_method_interfaces_have_no_evaluation_inputs_and_policy_has_fixed_slots():
    assert not set(inspect.signature(coverage.run_coverage_arms).parameters) & {
        "reference", "ground_truth", "category", "question_id", "qid", "judge", "score", "f1",
    }
    policy = coverage.policy_manifest()
    assert policy["planner_inputs"] == ["question", "original_records"]
    assert policy["fixed_stage_slots"] == {"AR": 1, "planner": 1, "proposal": 1}
    assert policy["proposal_guards"]["issue_specific_added_word_caps"] is None
    assert policy["proposal_guards"]["edit_verifier"] is None


@pytest.mark.parametrize("kwargs", [
    {"arms": ()}, {"arms": ("COVERAGE", "COVERAGE")}, {"arms": ("VAR",)},
    {"max_calls_per_arm": 0}, {"max_calls_per_arm": True}, {"max_output_tokens": 0},
    {"question": ""}, {"sc": ""}, {"pg": ""},
])
def test_invalid_configurations_fail_without_requests(system, kwargs):
    client, requests = factory([])
    with pytest.raises(ValueError):
        run(system, client, **kwargs)
    assert not requests
