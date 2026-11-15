"""Exercise the real frozen proposal/verifier paths behind the new routing."""

import copy
import inspect
import json
from types import SimpleNamespace

import pytest

from agents_memory import propmem_premise_paths as paths
from agents_memory import propmem_quality as quality
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_profiles import CompletionBehavior
from agents_memory.sol_improvement import policy_manifest, route_vcr, run_ar, run_vcr

BEHAVIOR = CompletionBehavior(500, True, None, require_json_answer=True)
QUESTION = "Which books has Alice written?"


@pytest.fixture
def system():
    value = PropMemSystem()
    value.entity_names = ["Alice", "Bob"]
    source = RawSession(
        "session_1",
        0,
        "1 January, 2024",
        (
            RawTurn(0, "Alice", "I wrote Alpha and Beta.", "D1:1"),
            RawTurn(1, "Bob", "Congratulations! I have never written a book.", "D1:2"),
        ),
    )
    value.raw_sessions = {source.session_id: source}
    return value


def api(*values):
    queue, calls = list(values), []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if not queue:
            pytest.fail("Unexpected Reader request")
        value = queue.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(value)), finish_reason="stop"
                )
            ],
            model="gpt-5.6-sol",
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def approved():
    return {
        "verdict": "ACCEPT",
        "premise": "SUPPORTED",
        "reason": "Alice explicitly reports both books.",
        "evidence_ids": ["D1:1"],
        "checks": dict.fromkeys(
            (
                "evidence_supports_answer",
                "answers_required_information",
                "preserves_supported_information",
                "no_unnecessary_additions",
                "substantive_repair",
            ),
            True,
        ),
        "comparison": {
            "original_already_answers": False,
            "question_requires": "All books Alice wrote.",
            "missing_or_wrong_in_original": "A supported book is missing.",
            "revision_repairs": "Both source-listed books are supplied.",
        },
    }


def edit(old, new, issue="incomplete_set", source_id="D1:1"):
    return {
        "decision": "EDIT",
        "issue": issue,
        "reason": "Include the missing supported fact.",
        "evidence_ids": [source_id],
        "edits": [{"old": old, "new": new}],
    }


def run(method, system, client, candidate, previous=None, question=QUESTION, **kwargs):
    return method(
        system,
        question,
        candidate,
        previous if previous is not None else candidate,
        client,
        "gpt-5.6-sol",
        BEHAVIOR,
        **kwargs,
    )


@pytest.mark.parametrize(
    "question,answer,expected",
    [
        ("Where did Alice go?", "None", True),
        ("Where did Alice go?", "Unknown.", True),
        ("What has Alice done?", "Insufficient evidence", True),
        (QUESTION, "Alpha", True),
        ("How many books has Alice written?", "Two", True),
        ("What do Alice and Bob have in common?", "Books", True),
        (QUESTION, "No.", False),
        ("Where did Alice go?", "Paris", False),
        ("Where did Alice go?", " ".join(["word"] * 20), False),
        ("Where did Alice go?", " ".join(["word"] * 21), True),
    ],
)
def test_route_is_question_answer_only_with_strict_word_boundary(question, answer, expected):
    assert route_vcr(question, answer) is expected


@pytest.mark.parametrize("method", [run_ar, run_vcr])
def test_methods_have_no_scoring_or_question_identity_interface(method):
    assert not set(inspect.signature(method).parameters) & {
        "reference", "ground_truth", "category", "question_id", "qid", "f1", "judge", "score"
    }


def test_unrouted_and_explicit_no_preserve_exact_bytes_without_source_access():
    for question, answer in [(QUESTION, " No. "), ("Where did Alice go?", " Paris ")]:
        client, calls = api()
        result, diag = run(run_vcr, object(), client, answer, question=question)
        assert result == answer
        assert diag["status"] == "unrouted" and diag["exact_upstream_reuse"]
        assert diag["calls"] == calls == []
        with pytest.raises(ValueError, match="unrouted"):
            run(run_vcr, object(), client, answer, question=question, prior_calls=[{}])


def test_ar_nominates_exact_frozen_sc_and_uses_existing_prompt(system):
    value = approved()
    value["answer"] = "A verifier must not replace the nominated SC answer."
    client, calls = api(value)
    result, diag = run(run_ar, system, client, "None", "Alpha, Beta")
    assert result == "Alpha, Beta" and diag["status"] == "accepted"
    assert diag["automatic_restoration_nomination"] and len(calls) == 1
    verifier_input = json.loads(calls[0]["messages"][0]["content"].split("CHANGE TO VERIFY\n")[1])
    assert verifier_input["proposed_answer"] == "Alpha, Beta"
    assert quality.RESTORE_VERIFY in calls[0]["messages"][0]["content"]
    original_client, original_calls = api(copy.deepcopy(value))
    original_answer, _ = paths.review_path(
        system, QUESTION, "None", "Alpha, Beta", original_client, "gpt-5.6-sol",
        BEHAVIOR, paths.POLICIES[paths.P2],
    )
    assert original_answer == result and original_calls == calls


@pytest.mark.parametrize("candidate,previous", [("Alpha", "Alpha"), ("None", "None"), ("No", "No")])
def test_ar_disabled_paths_make_no_requests(candidate, previous):
    client, calls = api()
    result, diag = run(run_ar, object(), client, candidate, previous)
    assert result == candidate and not calls and not diag["calls"]


def test_vcr_missing_list_member_uses_real_proposal_citations_and_verifier(system):
    proposal = edit("Alpha", "Alpha, Beta")
    proposal.update(speaker="Bob", quote="Invented quotation")
    client, calls = api(proposal, approved())
    result, diag = run(run_vcr, system, client, "Alpha")
    assert result == "Alpha, Beta" and diag["status"] == "accepted" and len(calls) == 2
    assert quality.PROPOSE in calls[0]["messages"][0]["content"]
    text = calls[1]["messages"][0]["content"]
    value = json.loads(text.split("CHANGE TO VERIFY\n")[1])
    assert value["resolved_evidence"][0]["speaker"] == "Alice"
    assert value["resolved_evidence"][0]["text"] == "I wrote Alpha and Beta."
    assert "Invented quotation" not in text and proposal["reason"] not in text
    assert diag["allowed_operations"] == ["EDIT"]


def test_vcr_refusal_recovery_requires_actual_answer_issue(system):
    client, calls = api(edit("None", "Alpha, Beta", "unsupported_abstention"), approved())
    result, diag = run(run_vcr, system, client, "None")
    assert result == "Alpha, Beta" and diag["status"] == "accepted" and len(calls) == 2
    client, calls = api(edit("None", "Alpha, Beta"), edit("None", "Alpha, Beta"))
    result, diag = run(run_vcr, system, client, "None")
    assert result == "None" and diag["status"] == "invalid_proposal" and len(calls) == 2
    assert "existing_refusal_needs_actual_answer_not_explanation" in (
        diag["proposal_validation"]["errors"]
    )


def test_correct_refusal_cannot_be_overridden_by_other_persons_real_source(system):
    client, calls = api(edit("None", "Alpha, Beta", "unsupported_abstention"), approved())
    result, diag = run(
        run_vcr, system, client, "None", question="Which books has Bob written?"
    )
    assert result == "None" and diag["status"] == "invalid_verification" and len(calls) == 2
    assert "no_factual_evidence_bound_to_question_subject" in (
        diag["verification_validation"]["errors"]
    )


def test_semantic_rejection_preserves_refusal_even_with_real_coordinates(system):
    client, calls = api(
        edit("None", "Alpha, Beta", "unsupported_abstention"),
        {"verdict": "REJECT", "reason": "The question attributes Alice's books to Bob."},
    )
    result, diag = run(
        run_vcr, system, client, "None", question="Which books has Bob written?"
    )
    assert result == "None" and diag["status"] == "vetoed" and len(calls) == 2


def test_unknown_citations_never_reach_verification(system):
    proposal = edit("Alpha", "Alpha, Beta", source_id="D404:1")
    client, calls = api(proposal, proposal)
    result, diag = run(run_vcr, system, client, "Alpha")
    assert result == "Alpha" and diag["status"] == "invalid_proposal" and len(calls) == 2


def test_retry_replays_successful_proposal_and_retries_only_failed_verifier(system):
    saved = []
    client, _ = api(edit("Alpha", "Alpha, Beta"), TimeoutError("temporary transport failure"))
    _, diag = run(run_vcr, system, client, "Alpha", on_call=saved.append)
    assert diag["status"] == "request_error" and len(saved) == 1
    client, calls = api(approved())
    answer, diag = run(
        run_vcr, system, client, "Alpha", prior_calls=saved, on_call=saved.append
    )
    assert answer == "Alpha, Beta" and diag["status"] == "accepted" and len(calls) == 1
    client, calls = api()
    assert run(run_vcr, system, client, "Alpha", prior_calls=saved)[0] == answer
    assert not calls
    wrong = copy.deepcopy(saved)
    wrong[0]["prompt_sha256"] = "another-question"
    with pytest.raises(ValueError, match="Cached quality call"):
        run(run_vcr, system, client, "Alpha", prior_calls=wrong)


def test_ar_request_failure_is_not_successful_keep(system):
    client, _ = api(TimeoutError("temporary transport failure"))
    answer, diag = run(run_ar, system, client, "None", "Alpha, Beta")
    assert answer == "None" and diag["status"] == "request_error"


def test_manifest_freezes_existing_policies_and_no_additional_retrieval():
    value = policy_manifest()
    assert value["AR"]["policy"] == paths.policy_manifest(paths.POLICIES[paths.P2])
    assert value["VCR"]["policy"] == quality.policy_manifest(
        quality.POLICIES[quality.COMPLETENESS]
    )
    assert value["arms"] == ["AR", "AR_VCR"]
    assert "no additional retrieval" in value["evidence"]
    assert value["VCR"]["long_answer_words_exclusive"] == 20
