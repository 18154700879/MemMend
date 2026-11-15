import copy
import inspect
import json
from types import SimpleNamespace

import pytest

from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_premise import source_catalog
from agents_memory.propmem_profiles import CompletionBehavior
from agents_memory.propmem_quality import (
    COMBINED,
    COMPLETENESS,
    POLICIES,
    PREMISE,
    QualityPolicy,
    allowed_operations,
    apply_edits,
    compose_reviews,
    focused_sources,
    proposal_forms,
    resolve_evidence,
    review_quality,
    validate_proposal,
    validate_verification,
)

BEHAVIOR = CompletionBehavior(500, True, 0.1)
QUESTION = "What type of people does the adoption agency Melanie is considering support?"
SOURCE_TEXT = "I chose them because they help LGBTQ+ folks with adoption."


@pytest.fixture
def system():
    result = PropMemSystem()
    result.entity_names = ["Caroline", "Melanie"]
    first = RawSession(
        "session_1",
        0,
        "1:14 pm on 25 May, 2023",
        (RawTurn(0, "Caroline", SOURCE_TEXT, "D1:1"),),
    )
    last = RawSession(
        "session_20",
        19,
        "1:14 pm on 29 September, 2023",
        (RawTurn(0, "Melanie", "My dog hid a bone in my slipper.", "D20:1"),),
    )
    result.raw_sessions = {first.session_id: first, last.session_id: last}
    return result


def api(*values):
    queue, calls = list(values), []

    def create(**kwargs):
        calls.append(kwargs)
        value = queue.pop(0)
        if isinstance(value, Exception):
            raise value
        if isinstance(value, SimpleNamespace):
            return value
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=value if isinstance(value, str) else json.dumps(value)
                    ),
                    finish_reason="stop",
                )
            ],
            model="test-reader",
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def keep():
    return {"decision": "KEEP", "reason": "No necessary supported repair."}


def abstain():
    return {
        "decision": "ABSTAIN",
        "issue": "false_premise",
        "evidence_ids": ["D1:1"],
        "reason": "The candidate transfers Caroline's chosen agency to Melanie.",
    }


def edit(old="in my slipper", new="in Melanie's slipper", issue="speaker_reference"):
    return {
        "decision": "EDIT",
        "issue": issue,
        "evidence_ids": ["D20:1"],
        "reason": "Make the first-person owner explicit.",
        "edits": [{"old": old, "new": new}],
    }


def accept(decision="EDIT"):
    checks = (
        ("same_event_scope", "incompatible_conditions", "not_merely_missing")
        if decision == "ABSTAIN"
        else (
            "evidence_supports_answer",
            "answers_required_information",
            "preserves_supported_information",
            "no_unnecessary_additions",
            "substantive_repair",
        )
    )
    return {
        "verdict": "ACCEPT",
        "reason": "The original record supports this necessary repair.",
        "premise": "CONTRADICTED" if decision == "ABSTAIN" else "SUPPORTED",
        "checks": dict.fromkeys(checks, True),
        "evidence_ids": ["D1:1"] if decision == "ABSTAIN" else ["D20:1"],
        **(
            {
                "comparison": {
                    "original_already_answers": False,
                    "question_requires": "The missing identity or fact requested by the question.",
                    "missing_or_wrong_in_original": "A requested fact is absent or ambiguous.",
                    "revision_repairs": "The supported fact is made explicit.",
                }
            }
            if decision != "ABSTAIN"
            else {}
        ),
    }


def review(system, client, candidate="LGBTQ+ folks", previous=None, policy=COMPLETENESS, **kwargs):
    return review_quality(
        system,
        QUESTION,
        candidate,
        candidate if previous is None else previous,
        client,
        "gpt-4.1-mini",
        BEHAVIOR,
        POLICIES[policy],
        **kwargs,
    )


def test_evidence_is_resolved_from_original_speaker_text_and_date(system):
    proposal = abstain()
    proposal["speaker"] = "Melanie"
    proposal["quote"] = "I made up this quotation."
    client, calls = api(proposal, accept("ABSTAIN"))
    answer, diagnostics = review(system, client, policy=PREMISE)
    assert answer == "None" and diagnostics["status"] == "accepted"
    prompt = calls[1]["messages"][0]["content"]
    verifier_input = json.loads(prompt.split("CHANGE TO VERIFY\n")[1])
    assert "current_answer" not in verifier_input and "proposed_answer" not in verifier_input
    evidence = verifier_input["resolved_evidence"][0]
    assert evidence == {
        "source_id": "session_1:turn=0",
        "session_id": "session_1",
        "speaker": "Caroline",
        "text": SOURCE_TEXT,
        "timestamp": "1:14 pm on 25 May, 2023",
    }
    assert "I made up this quotation" not in prompt
    assert proposal["reason"] not in prompt
    assert "session_20" in calls[0]["messages"][0]["content"]


@pytest.mark.parametrize("ids", [None, [], ["D80:1"], [["D1:1"]], [True], ["D1:1"] * 13])
def test_unknown_or_malformed_coordinates_are_not_evidence(system, ids):
    _, errors = resolve_evidence(ids, source_catalog(list(system.raw_sessions.values())))
    assert errors


def test_evidence_aliases_deduplicate(system):
    records, errors = resolve_evidence(
        ["D1:1", "session_1:turn=0"],
        source_catalog(list(system.raw_sessions.values())),
    )
    assert not errors and len(records) == 1


def test_unknown_source_can_be_repaired_once(system):
    malformed = {**abstain(), "evidence_ids": ["D99:1"]}
    client, calls = api(malformed, abstain(), accept("ABSTAIN"))
    answer, diag = review(system, client, policy=PREMISE)
    assert answer == "None" and len(calls) == 3
    assert [call["stage"] for call in diag["calls"]] == [
        "proposal_1",
        "proposal_2",
        "semantic_verification",
    ]
    assert "unknown_source_coordinate" in calls[1]["messages"][0]["content"]


def test_source_existence_cannot_override_semantic_veto(system):
    proposal = abstain()
    proposal["reason"] = "Fashion internship is not a design internship."
    client, calls = api(proposal, {"verdict": "REJECT", "reason": "Fashion is a kind of design."})
    answer, diagnostics = review(system, client, candidate="27 May, 2023", policy=PREMISE)
    assert answer == "27 May, 2023"
    assert diagnostics["status"] == "vetoed" and len(calls) == 2


def test_false_a19_refusal_restores_exact_previous_answer(system):
    client, calls = api(accept("RESTORE"))
    answer, diag = review(system, client, candidate="None", previous="27 May, 2023", policy=PREMISE)
    assert answer == "27 May, 2023" and diag["decision"] == "RESTORE"
    assert diag["automatic_restoration_nomination"] and len(calls) == 1
    assert diag["calls"][0]["stage"] == "semantic_verification"


@pytest.mark.parametrize(
    "candidate,previous,policy,expected",
    [
        ("No.", "No.", COMBINED, []),
        ("None", "None", PREMISE, []),
        ("None", "27 May, 2023", PREMISE, ["RESTORE"]),
        ("None", "None", COMPLETENESS, ["EDIT"]),
        ("in my slipper", "in my slipper", COMPLETENESS, ["EDIT"]),
    ],
)
def test_components_have_distinct_routes(candidate, previous, policy, expected):
    assert (
        allowed_operations("When did Melanie go?", candidate, previous, POLICIES[policy])
        == expected
    )


def test_preferences_allow_completion_but_not_premise_rejection():
    assert allowed_operations(
        "Would Melanie prefer a park or a mall?",
        "A park",
        "A park",
        POLICIES[COMBINED],
    ) == ["EDIT"]


def test_explicit_no_does_not_call_model(system):
    client, calls = api()
    answer, diagnostics = review(system, client, candidate="No")
    assert answer == "No" and diagnostics["status"] == "protected" and not calls


@pytest.mark.parametrize(
    "original,patched,issue",
    [
        ("in my slipper", "in Melanie's slipper", "speaker_reference"),
        ("mental health work", "mental health work for transgender people", "missing_qualifier"),
        ("June 2023", "The week before 27 June 2023", "time_precision"),
        ("None", "20 June, 2023", "unsupported_abstention"),
    ],
)
def test_edit_requires_approval_and_preserves_unedited_text(system, original, patched, issue):
    client, _ = api(edit(original, patched, issue), accept())
    answer, diag = review(system, client, candidate=original, policy=COMPLETENESS)
    assert answer == patched and diag["status"] == "accepted"
    client, _ = api(edit(original, patched, issue), {"verdict": "REJECT", "reason": "Unsupported."})
    assert review(system, client, candidate=original, policy=COMPLETENESS)[0] == original


def test_local_patches_do_not_rewrite_surrounding_words():
    assert apply_edits(
        "Oliver hid it in my slipper.",
        [
            {"old": "my", "new": "Melanie's"},
        ],
    ) == ("Oliver hid it in Melanie's slipper.", [])


@pytest.mark.parametrize(
    "candidate,edits",
    [
        ("aaa", [{"old": "aa", "new": "b"}]),
        ("at home at home", [{"old": "home", "new": "school"}]),
        ("at home", [{"old": "at home", "new": "school"}, {"old": "home", "new": "park"}]),
        ("at home", [{"old": "home", "new": "home"}]),
        ("at home", [{"old": "at home", "new": ""}]),
        ("at home", [{"old": "", "new": "park"}]),
        ("at home", [{"old": "at home", "new": "None."}]),
        ("at home", [{"old": "at home", "new": "Unknown"}]),
        ("at home", [{"old": ["home"], "new": "park"}]),
    ],
)
def test_ambiguous_destructive_and_refusal_patches_fail(candidate, edits):
    answer, errors = apply_edits(candidate, edits)
    assert answer is None and errors


@pytest.mark.parametrize(
    "field,value",
    [
        ("decision", []),
        ("decision", True),
        ("issue", []),
        ("issue", {}),
        ("edits", "not an array"),
        ("reason", None),
        ("evidence_ids", {}),
    ],
)
def test_malformed_proposal_types_fall_back_without_crashing(system, field, value):
    malformed = {**edit(), field: value}
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert not validate_proposal(malformed, "in my slipper", "in my slipper", ["EDIT"], catalog)[
        "valid"
    ]
    client, calls = api(malformed, malformed)
    answer, diagnostics = review(system, client, candidate="in my slipper")
    assert answer == "in my slipper" and diagnostics["status"] == "invalid_proposal"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("checks", []),
        ("checks", {"evidence_supports_answer": True}),
        ("evidence_ids", ["D99:1"]),
        ("premise", "INSUFFICIENT"),
        ("verdict", True),
        ("reason", None),
    ],
)
def test_invalid_verifier_cannot_accept(system, field, value):
    malformed = {**accept(), field: value}
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert not validate_verification(malformed, "EDIT", catalog)["accept"]
    client, _ = api(edit(), malformed)
    answer, diagnostics = review(system, client, candidate="in my slipper")
    assert answer == "in my slipper" and diagnostics["status"] == "invalid_verification"


def test_integer_one_is_not_a_semantic_check(system):
    value = accept()
    value["checks"]["substantive_repair"] = 1
    assert not validate_verification(
        value, "EDIT", source_catalog(list(system.raw_sessions.values()))
    )["accept"]


def test_saved_proposal_survives_verifier_transport_failure(system):
    saved = []
    client, calls = api(edit(), TimeoutError("temporary failure"))
    answer, first = review(system, client, candidate="in my slipper", on_call=saved.append)
    assert answer == "in my slipper" and first["status"] == "request_error"
    assert len(saved) == 1 and len(calls) == 2
    client, calls = api(accept())
    answer, second = review(
        system,
        client,
        candidate="in my slipper",
        prior_calls=tuple(saved),
        on_call=saved.append,
    )
    assert answer == "in Melanie's slipper" and second["status"] == "accepted"
    assert len(saved) == 2 and len(calls) == 1
    client, calls = api()
    assert review(system, client, candidate="in my slipper", prior_calls=saved)[0] == answer
    assert not calls


@pytest.mark.parametrize("field,value", [("stage", "proposal_2"), ("prompt_sha256", "wrong")])
def test_replay_rejects_changed_stage_or_prompt_before_new_calls(system, field, value):
    client, _ = api(keep())
    _, diag = review(system, client)
    saved = copy.deepcopy(diag["calls"])
    saved[0][field] = value
    client, calls = api()
    with pytest.raises(ValueError, match="Cached quality call"):
        review(system, client, prior_calls=saved)
    assert not calls


def test_truncated_output_is_not_accepted_even_if_json_parses(system):
    truncated = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(abstain())),
                finish_reason="length",
            )
        ],
        usage=None,
        model="reader",
    )
    client, calls = api(truncated, truncated)
    answer, diag = review(system, client)
    assert answer == "LGBTQ+ folks" and diag["status"] == "invalid_proposal" and len(calls) == 2


def test_no_sources_falls_back_without_model_call(system):
    system.raw_sessions = {}
    client, calls = api()
    _, diag = review(system, client)
    assert diag["status"] == "insufficient_evidence" and not calls


def test_generation_api_has_no_evaluation_inputs():
    parameters = set(inspect.signature(review_quality).parameters)
    assert not parameters & {
        "ground_truth",
        "reference",
        "category",
        "score",
        "question_id",
        "judge",
    }
    with pytest.raises(ValueError):
        QualityPolicy("disabled", False, False)


def test_long_context_is_followed_by_active_instructions(system):
    client, calls = api(keep())
    review(system, client)
    prompt = calls[0]["messages"][0]["content"]
    assert (
        prompt.index("session_20") < prompt.index("REVIEW INSTRUCTIONS") < prompt.index("INPUT\n")
    )


def test_longer_explanation_of_a_refusal_is_not_completion(system):
    value = edit("None", "Only Caroline discussed this agency, not Melanie.", "missing_qualifier")
    catalog = source_catalog(list(system.raw_sessions.values()))
    checked = validate_proposal(value, "None", "None", ["EDIT"], catalog)
    assert not checked["valid"]
    assert "existing_refusal_needs_actual_answer_not_explanation" in checked["errors"]


def test_equivalent_day_formatting_is_not_a_precision_repair(system):
    value = edit("10 April 2024", "Wednesday, 10 April 2024", "time_precision")
    checked = validate_proposal(
        value,
        "10 April 2024",
        "10 April 2024",
        ["EDIT"],
        source_catalog(list(system.raw_sessions.values())),
    )
    assert not checked["valid"]
    assert "already_exact_calendar_day_not_a_precision_repair" in checked["errors"]


def test_critic_cannot_accept_when_original_already_answers(system):
    value = accept()
    value["comparison"]["original_already_answers"] = True
    assert not validate_verification(
        value,
        "EDIT",
        source_catalog(list(system.raw_sessions.values())),
    )["accept"]


@pytest.mark.parametrize("comparison", [None, [], {}, {"original_already_answers": False}])
def test_missing_information_comparison_is_required(system, comparison):
    value = {**accept(), "comparison": comparison}
    assert not validate_verification(
        value,
        "EDIT",
        source_catalog(list(system.raw_sessions.values())),
    )["accept"]


def test_listener_reaction_is_not_support_for_their_own_event(system):
    listener = RawSession(
        "session_20",
        19,
        "1:14 pm on 29 September, 2023",
        (RawTurn(0, "Melanie", "What made you choose that agency?", "D20:1"),),
    )
    system.raw_sessions[listener.session_id] = listener
    value = accept()
    value["evidence_ids"] = ["D1:1", "D20:1"]
    result = validate_verification(
        value,
        "EDIT",
        source_catalog(list(system.raw_sessions.values())),
        question=QUESTION,
        entity_names=system.entity_names,
    )
    assert not result["accept"]
    assert "no_factual_evidence_bound_to_question_subject" in result["errors"]


def test_focus_recovers_later_collection_member_and_context(system):
    later = RawSession(
        "session_20",
        19,
        "1:14 pm on 29 September, 2023",
        (
            RawTurn(0, "Caroline", "How are things?", "D20:1"),
            RawTurn(1, "Melanie", "We got another cat named Jasper.", "D20:2"),
            RawTurn(2, "Caroline", "Wonderful!", "D20:3"),
        ),
    )
    system.raw_sessions[later.session_id] = later
    records, diagnostics = focused_sources(
        "What are Melanie's pets' names?",
        "Milo and Poppy",
        list(system.raw_sessions.values()),
        system.entity_names,
    )
    assert any("Jasper" in record["text"] for record in records)
    assert {"session_20:turn=0", "session_20:turn=1", "session_20:turn=2"} <= set(
        diagnostics["source_ids"]
    )
    catalog = source_catalog(list(system.raw_sessions.values()))
    assert all(record == catalog[record["source_id"]] for record in records)


def test_focus_stems_word_forms_without_model_calls(system):
    session = RawSession(
        "session_8",
        7,
        "date",
        (RawTurn(0, "Melanie", "I am creating an inclusive community center.", "D8:1"),),
    )
    records, _ = focused_sources(
        "What does Melanie create?", "None", [session], system.entity_names
    )
    assert records and records[0]["text"] == session.turns[0].text


def test_output_examples_only_include_enabled_operations():
    forms = proposal_forms(["ABSTAIN", "RESTORE"])
    assert '"decision": "EDIT"' not in forms
    assert '"decision": "RESTORE"' in forms


def test_combined_policy_does_not_mix_operations_in_one_model_prompt(system):
    client, calls = api()
    with pytest.raises(ValueError, match="independent reviews"):
        review(system, client, policy=COMBINED)
    assert not calls


@pytest.mark.parametrize(
    "premise_answer,decision", [("None", "ABSTAIN"), ("old supported date", "RESTORE")]
)
def test_composition_prioritizes_validated_premise_without_using_scores(premise_answer, decision):
    premise = {"status": "accepted", "decision": decision, "calls": []}
    completion = {"status": "accepted", "decision": "EDIT", "calls": []}
    answer, diagnostic = compose_reviews(
        "anchor", (premise_answer, premise), ("another fact", completion)
    )
    assert answer == premise_answer
    assert diagnostic["selected_component"] == PREMISE
    assert diagnostic["completion_skipped_for_premise"]


def test_composition_uses_completion_when_premise_keeps_anchor():
    premise = {"status": "kept", "decision": "KEEP", "calls": [{"stage": "proposal_1"}]}
    completion = {
        "status": "accepted",
        "decision": "EDIT",
        "calls": [{"stage": "semantic_verification"}],
    }
    answer, diagnostic = compose_reviews("anchor", ("anchor", premise), ("repaired", completion))
    assert answer == "repaired" and diagnostic["selected_component"] == COMPLETENESS
    assert [call["component"] for call in diagnostic["calls"]] == [PREMISE, COMPLETENESS]


def test_composition_propagates_transport_failure_for_retry():
    premise = {"status": "request_error", "decision": "KEEP", "calls": []}
    answer, diagnostic = compose_reviews("anchor", ("anchor", premise))
    assert answer == "anchor" and diagnostic["status"] == "request_error"


def test_automatic_restore_is_vetoed_when_question_is_invalid(system):
    client, calls = api(
        {"verdict": "REJECT", "reason": "The date belongs to another person's event."}
    )
    answer, diag = review(system, client, candidate="None", previous="27 May, 2023", policy=PREMISE)
    assert answer == "None" and diag["status"] == "vetoed" and len(calls) == 1


def test_overlong_qualifier_can_only_repair_to_a_short_missing_phrase(system):
    long = edit(
        "mental health work",
        "mental health work with transgender people to help them accept themselves "
        "and find community support",
        "missing_qualifier",
    )
    short = edit(
        "mental health work", "mental health work for transgender people", "missing_qualifier"
    )
    client, calls = api(long, short, accept())
    answer, diag = review(system, client, candidate="mental health work")
    assert answer == "mental health work for transgender people"
    assert diag["status"] == "accepted" and len(calls) == 3
    assert "repair_only_the_missing_phrase" in calls[1]["messages"][0]["content"]


def test_collection_completion_is_not_cut_to_a_qualifier_length_limit(system):
    value = edit(
        "one", "one, two, three, four, five, six, seven, eight, nine, ten", "incomplete_set"
    )
    result = validate_proposal(
        value, "one", "one", ["EDIT"], source_catalog(list(system.raw_sessions.values()))
    )
    assert result["valid"]
