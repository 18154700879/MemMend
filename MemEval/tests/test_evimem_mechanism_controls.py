"""Offline end-to-end checks of real proposal replay and verifier interventions."""

import copy
import inspect
import json
from types import SimpleNamespace

import pytest

from agents_memory import evimem_mechanism_controls as controls
from agents_memory import evimem_validation_chain as chain
from agents_memory import sol_improvement as repair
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
    source = RawSession(
        "session_1", 0, "1 January, 2024",
        (RawTurn(0, "Alice", "I wrote Alpha and Beta.", "D1:1"),
         RawTurn(1, "Bob", "Congratulations! I have never written a book.", "D1:2")),
    )
    value.raw_sessions = {source.session_id: source}
    return value


def factory(values):
    queue, requests = list(values), []

    def bind(stage):
        def create(**request):
            requests.append((stage, copy.deepcopy(request)))
            if not queue:
                pytest.fail("Unexpected model request")
            value = queue.pop(0)
            if isinstance(value, Exception):
                raise value
            usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                     "completion_tokens_details": {"reasoning_tokens": 3}}
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(
                        content=value if isinstance(value, str) else json.dumps(value),
                    ),
                    finish_reason="stop",
                )],
                model=request["model"],
                usage=SimpleNamespace(model_dump=lambda: copy.deepcopy(usage)),
            )
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, requests


def specialist_accept(source="D1:1"):
    return {
        "verdict": "ACCEPT", "premise": "SUPPORTED", "reason": "Alice states both books.",
        "evidence_ids": [source],
        "checks": dict.fromkeys((
            "evidence_supports_answer", "answers_required_information",
            "preserves_supported_information", "no_unnecessary_additions", "substantive_repair",
        ), True),
        "comparison": {
            "original_already_answers": False, "question_requires": "All books Alice wrote.",
            "missing_or_wrong_in_original": "A book is missing.",
            "revision_repairs": "Both books are provided.",
        },
    }


def generic_accept(source="D1:1"):
    return {
        "verdict": "ACCEPT", "reason": "Alice states both books.", "evidence_ids": [source],
        "checks": {"evidence_supports_answer": True, "answers_question": True},
    }


def edit(old="Alpha", new="Alpha, Beta", source="D1:1", issue="incomplete_set"):
    return {
        "decision": "EDIT", "reason": "Add the missing book.", "issue": issue,
        "evidence_ids": [source], "edits": [{"old": old, "new": new}],
    }


def historical(system, values, *, question=QUESTION, candidate="Alpha", sc="Alpha",
               before=0, budget=3):
    client, requests = factory(values)
    limited = chain._LimitedClient(client, "VCR_AFTER_AR", budget - before, 2400, MODEL)
    answer, diag = repair.run_vcr(system, question, candidate, sc, limited, MODEL, BEHAVIOR)
    if limited.exhausted:
        answer = candidate
        diag.update(status="budget_exhausted", decision="KEEP")
    diag.update(logical_calls=len(limited.records), request_records=limited.records)
    fixture = controls.extract_fixed_vcr(
        system, question, sc, candidate, answer, diag, calls_before_vcr=before, budget_calls=budget,
    )
    return fixture, requests, diag


def intervene(system, fixture, values=(), *, question=QUESTION, candidate="Alpha", sc="Alpha",
              model=MODEL, cap=2400):
    client, requests = factory(values)
    outputs = controls.run_fixed_vcr_controls(
        system, question, sc, candidate, fixture, client, model, BEHAVIOR, max_output_tokens=cap,
    )
    return outputs, requests


def test_no_var_runs_fresh_ar_then_vcr_with_three_calls(system):
    client, requests = factory([specialist_accept(), edit(), specialist_accept()])
    result = controls.run_without_var(
        system, QUESTION, "Alpha", "None", client, MODEL, BEHAVIOR,
    )
    assert result["answer"] == "Alpha, Beta"
    assert result["stages"] == ["AR_AFTER_PG_NO_VAR", "VCR_AFTER_AR_NO_VAR"]
    assert result["diagnostics"]["logical_calls"] == len(requests) == 3
    assert result["diagnostics"]["usage"]["total_tokens"] == 360
    assert '"proposed_answer": "Alpha"' in requests[0][1]["messages"][0]["content"]
    assert '"candidate": "Alpha"' in requests[1][1]["messages"][0]["content"]


def test_no_var_cannot_accept_proposal_without_remaining_verifier_budget(system):
    client, requests = factory([specialist_accept(), edit()])
    result = controls.run_without_var(
        system, QUESTION, "Alpha", "None", client, MODEL, BEHAVIOR, max_calls_per_arm=2,
    )
    assert result["answer"] == "Alpha"
    assert result["diagnostics"]["status"] == "budget_exhausted"
    assert result["diagnostics"]["logical_calls"] == len(requests) == 2


def test_no_var_preserves_request_failure_without_private_message(system):
    client, _ = factory([TimeoutError("private credential text")])
    result = controls.run_without_var(system, QUESTION, "Alpha", "None", client, MODEL, BEHAVIOR)
    assert result["answer"] == "None" and result["diagnostics"]["status"] == "request_error"
    assert "private credential text" not in json.dumps(result)


def test_no_var_checkpoint_reuse_and_cap_override(system):
    cache = {}

    def store(name, identity, work):
        key = content_hash(identity)
        if key not in cache:
            cache[key] = work()
        return copy.deepcopy(cache[key])

    client, requests = factory([edit(), specialist_accept()])
    kwargs = dict(max_output_tokens=300, stage_store=store)
    first = controls.run_without_var(system, QUESTION, "Alpha", "Alpha", client, MODEL, BEHAVIOR,
                                     **kwargs)
    assert controls.run_without_var(system, QUESTION, "Alpha", "Alpha", client, MODEL, BEHAVIOR,
                                    **kwargs) == first
    assert len(requests) == 2
    assert all(r[1]["max_completion_tokens"] == 300 for r in requests)


@pytest.mark.parametrize(
    "verdict", [specialist_accept(), {"verdict": "REJECT", "reason": "Unneeded."}],
)
def test_fixed_proposal_is_exact_and_generic_data_matches_original(system, verdict):
    proposal = edit()
    proposal["reason"] = "PRIVATE_PROPOSAL_REASON_SENTINEL"
    fixture, original_requests, _ = historical(system, [proposal, verdict], before=1)
    old_fixture = copy.deepcopy(fixture)
    outputs, new_requests = intervene(system, fixture, [generic_accept()])
    assert fixture == old_fixture
    assert fixture["eligible"] and fixture["original_semantic_call_index"] == 2
    assert fixture["historical_total_calls"] == 3
    assert fixture["proposal"] == proposal
    assert fixture["original_semantic_call"]["usage"]["total_tokens"] == 120
    assert outputs[controls.SPECIALIST_REPLAY]["answer"] == fixture["historical_answer"]
    assert outputs[controls.NO_SEMANTIC_VERIFIER]["answer"] == "Alpha, Beta"
    assert outputs[controls.GENERIC_SUPPORT]["answer"] == "Alpha, Beta"
    assert len(new_requests) == 1 and new_requests[0][1]["max_completion_tokens"] == 2400
    original_prompt = original_requests[-1][1]["messages"][0]["content"]
    generic_prompt = new_requests[0][1]["messages"][0]["content"]
    assert original_prompt.rpartition(controls.INSTRUCTION_BOUNDARY)[0] == (
        generic_prompt.rpartition(controls.INSTRUCTION_BOUNDARY)[0]
    )
    assert original_prompt.rpartition(controls.CHANGE_BOUNDARY)[2] == (
        generic_prompt.rpartition(controls.CHANGE_BOUNDARY)[2]
    )
    assert "PRIVATE_PROPOSAL_REASON_SENTINEL" not in generic_prompt
    assert "substantive_repair" not in generic_prompt
    assert '"comparison"' not in generic_prompt
    for name in (controls.NO_SEMANTIC_VERIFIER, controls.GENERIC_SUPPORT):
        assert outputs[name]["diagnostics"]["removed_original_semantic_calls"] == 1
    assert outputs[controls.SPECIALIST_REPLAY]["diagnostics"]["new_calls"] == 0
    assert outputs[controls.NO_SEMANTIC_VERIFIER]["diagnostics"]["new_calls"] == 0
    assert outputs[controls.GENERIC_SUPPORT]["diagnostics"]["new_calls"] == 1


def test_generic_rejection_keeps_pre_vcr_input_not_old_specialist_answer(system):
    fixture, _, _ = historical(system, [edit(), specialist_accept()])
    outputs, _ = intervene(system, fixture, [{"verdict": "REJECT", "reason": "Unsupported."}])
    assert fixture["historical_answer"] == "Alpha, Beta"
    assert outputs[controls.GENERIC_SUPPORT]["answer"] == "Alpha"
    assert outputs[controls.GENERIC_SUPPORT]["diagnostics"]["verification_status"] == "vetoed"


def test_invalid_historical_verifier_remains_eligible_and_subject_binding_is_common(system):
    fixture, _, _ = historical(system, [edit(), specialist_accept("D1:2")])
    assert fixture["eligible"] and fixture["historical_status"] == "invalid_verification"
    outputs, _ = intervene(system, fixture, [generic_accept("D1:2")])
    generic = outputs[controls.GENERIC_SUPPORT]
    assert generic["answer"] == "Alpha"
    assert "no_factual_evidence_bound_to_question_subject" in (
        generic["diagnostics"]["verification_validation"]["errors"]
    )
    assert outputs[controls.NO_SEMANTIC_VERIFIER]["answer"] == "Alpha, Beta"


@pytest.mark.parametrize("response", [
    "not JSON", '{"verdict":"REJECT","verdict":"ACCEPT","reason":"x"}',
    specialist_accept(), {**generic_accept(), "comparison": {}},
    {**generic_accept(), "checks": {"evidence_supports_answer": 1, "answers_question": True}},
    {**generic_accept(), "checks": {"evidence_supports_answer": True, "answers_question": False}},
    generic_accept("D404:1"),
])
def test_malformed_or_unsupported_generic_response_never_accepts(system, response):
    fixture, _, _ = historical(system, [edit(), specialist_accept()])
    outputs, calls = intervene(system, fixture, [response])
    result = outputs[controls.GENERIC_SUPPORT]
    assert len(calls) == 1 and result["answer"] == "Alpha"
    assert not result["diagnostics"]["verification_validation"]["accept"]
    assert result["diagnostics"]["verification_status"] == "invalid_verification"


def test_generic_network_failure_is_not_a_completed_keep(system):
    fixture, _, _ = historical(system, [edit(), specialist_accept()])
    outputs, calls = intervene(system, fixture, [TimeoutError("private detail")])
    result = outputs[controls.GENERIC_SUPPORT]
    assert len(calls) == 1 and result["diagnostics"]["status"] == "request_error"
    assert "private detail" not in json.dumps(result)


def test_valid_proposal_without_historical_verifier_is_not_extended(system):
    fixture, _, _ = historical(system, [edit()], before=2)
    assert fixture["proposal_validation"]["valid"]
    assert not fixture["eligible"]
    assert fixture["eligibility_reason"] == "verification_not_reached_within_cap"
    outputs, calls = intervene(system, fixture)
    assert not calls and {r["answer"] for r in outputs.values()} == {"Alpha"}
    assert all(r["diagnostics"]["removed_original_semantic_calls"] == 0 for r in outputs.values())


def test_two_proposal_attempts_are_preserved_without_regeneration(system):
    invalid, valid = edit(source="D404:1"), edit()
    fixture, _, _ = historical(system, [invalid, valid, specialist_accept()])
    assert fixture["eligible"] and len(fixture["proposal_calls"]) == 2
    assert fixture["original_semantic_call_index"] == 3
    assert json.loads(fixture["proposal_calls"][0]["response_text"]) == invalid
    assert json.loads(fixture["proposal_calls"][1]["response_text"]) == valid
    outputs, requests = intervene(system, fixture, [generic_accept()])
    assert len(requests) == 1 and outputs[controls.GENERIC_SUPPORT]["answer"] == "Alpha, Beta"


@pytest.mark.parametrize("proposal", [edit(source="D404:1"), edit(old="Unknown"),
                                      edit(old="Alpha", new="None")])
def test_invalid_citation_or_edit_never_enters_direct_acceptance(system, proposal):
    fixture, _, _ = historical(system, [proposal, proposal])
    outputs, requests = intervene(system, fixture)
    assert not fixture["eligible"] and not fixture["proposal_validation"]["valid"]
    assert not requests and {r["answer"] for r in outputs.values()} == {"Alpha"}


def test_keep_and_unrouted_stages_remain_unchanged(system):
    fixture, _, _ = historical(system, [{"decision": "KEEP", "reason": "Already complete."}])
    outputs, requests = intervene(system, fixture)
    assert not requests and {r["answer"] for r in outputs.values()} == {"Alpha"}
    fixture, _, _ = historical(system, [], question="Where did Alice go?", candidate="Paris")
    outputs, requests = intervene(
        system, fixture, question="Where did Alice go?", candidate="Paris",
    )
    assert not requests and {r["answer"] for r in outputs.values()} == {"Paris"}


def test_absent_vcr_stage_is_unchanged(system):
    fixture = controls.extract_fixed_vcr(
        system, QUESTION, "Alpha", "Alpha", "Alpha", None, calls_before_vcr=3,
    )
    outputs, requests = intervene(system, fixture)
    assert not requests and not fixture["eligible"]
    assert {r["answer"] for r in outputs.values()} == {"Alpha"}


@pytest.mark.parametrize("mutation", ["proposal", "context", "answer", "model", "cap"])
def test_fixture_or_reader_changes_fail_before_any_new_request(system, mutation):
    fixture, _, _ = historical(system, [edit(), specialist_accept()])
    kwargs = {}
    if mutation == "proposal":
        fixture["proposal"]["edits"][0]["new"] = "Different answer"
    elif mutation == "context":
        kwargs["question"] = "Which books has Bob written?"
    elif mutation == "answer":
        kwargs["candidate"] = "Different answer"
    elif mutation == "model":
        kwargs["model"] = "gpt-5.2"
    else:
        kwargs["cap"] = 1000
    with pytest.raises(ValueError):
        intervene(system, fixture, **kwargs)


def test_historical_budget_violation_and_prompt_tampering_are_rejected(system):
    fixture, _, diag = historical(system, [edit(), specialist_accept()])
    with pytest.raises(ValueError, match="accounting"):
        controls.extract_fixed_vcr(system, QUESTION, "Alpha", "Alpha", fixture["historical_answer"],
                                   diag, calls_before_vcr=2, budget_calls=3)
    diag["calls"][0]["prompt_sha256"] = "tampered"
    with pytest.raises(ValueError, match="replay"):
        controls.extract_fixed_vcr(system, QUESTION, "Alpha", "Alpha", fixture["historical_answer"],
                                   diag, calls_before_vcr=0)


def test_missing_request_records_cannot_establish_reader_or_cap_equivalence(system):
    fixture, _, diag = historical(system, [edit(), specialist_accept()])
    diag.pop("request_records")
    with pytest.raises(ValueError, match="request-record count"):
        controls.extract_fixed_vcr(
            system, QUESTION, "Alpha", "Alpha", fixture["historical_answer"], diag,
            calls_before_vcr=0,
        )


def test_no_ground_truth_or_identifiers_enter_interfaces_or_generic_payload(system):
    forbidden = {
        "reference", "ground_truth", "category", "question_id", "qid", "f1", "judge", "score",
    }
    for function in (controls.run_without_var, controls.extract_fixed_vcr,
                     controls.run_fixed_vcr_controls):
        assert not set(inspect.signature(function).parameters) & forbidden
    fixture, _, diag = historical(system, [edit(), specialist_accept()])
    diag.update(reference="GOLD_SENTINEL", category="CATEGORY_SENTINEL", question_id="ID_SENTINEL")
    fixture = controls.extract_fixed_vcr(
        system, QUESTION, "Alpha", "Alpha", fixture["historical_answer"], diag, calls_before_vcr=0,
    )
    _, requests = intervene(system, fixture, [generic_accept()])
    prompt = requests[0][1]["messages"][0]["content"]
    payload = json.loads(prompt.rpartition(controls.CHANGE_BOUNDARY)[2])
    assert set(payload) == {
        "question", "named_people", "operation", "resolved_evidence",
        "current_answer", "proposed_answer",
    }
    assert not set(payload) & forbidden
    assert all(sentinel not in prompt and sentinel not in json.dumps(fixture)
               for sentinel in ("GOLD_SENTINEL", "CATEGORY_SENTINEL", "ID_SENTINEL"))
