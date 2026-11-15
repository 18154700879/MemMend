"""Production PG -> AR -> direct VCR preserves guards, routing, and hard budgets."""

import copy
import json
from types import SimpleNamespace

import pytest

from agents_memory import evimem_mechanism_controls as controls
from agents_memory import propmem_quality as quality
from agents_memory import sol_improvement as repair
from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_profiles import CompletionBehavior

QUESTION = "Which books has Alice written?"
MODEL = "gpt-5.6-sol"
BEHAVIOR = CompletionBehavior(2400, True, None, require_json_answer=True)


@pytest.fixture
def system():
    system = PropMemSystem()
    system.entity_names = ["Alice", "Bob"]
    source = RawSession("session_1", 0, "1 January, 2024", (
        RawTurn(0, "Alice", "I wrote Alpha and Beta.", "D1:1"),
        RawTurn(1, "Bob", "Congratulations! I have never written a book.", "D1:2"),
    ))
    system.raw_sessions = {source.session_id: source}
    return system


def client_factory(values):
    queue, requests = list(values), []

    def bind(stage):
        def create(**request):
            requests.append((stage, copy.deepcopy(request)))
            if not queue:
                pytest.fail("Unexpected semantic verification or proposal request")
            value = queue.pop(0)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value)),
                                         finish_reason="stop")],
                model=MODEL, usage=None,
            )
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, requests


def edit(old="Alpha", new="Alpha, Beta", source="D1:1", issue="incomplete_set"):
    return {"decision": "EDIT", "reason": "Include the missing book.", "issue": issue,
            "evidence_ids": [source], "edits": [{"old": old, "new": new}]}


def accept():
    return {
        "verdict": "ACCEPT", "premise": "SUPPORTED", "reason": "Alice states both books.",
        "evidence_ids": ["D1:1"],
        "checks": dict.fromkeys((
            "evidence_supports_answer", "answers_required_information",
            "preserves_supported_information", "no_unnecessary_additions", "substantive_repair",
        ), True),
        "comparison": {"original_already_answers": False,
                       "question_requires": "Alice's books", "missing_or_wrong_in_original": "Beta",
                       "revision_repairs": "Both books"},
    }


def vcr(system, values, *, candidate="Alpha", previous="Alpha", **kwargs):
    factory, requests = client_factory(values)
    answer, diag = repair.run_vcr(
        system, QUESTION, candidate, previous, factory("VCR"), MODEL, BEHAVIOR, **kwargs,
    )
    return answer, diag, requests


def test_default_vcr_is_exactly_explicit_verified_mode(system):
    implicit = vcr(system, [edit(), accept()])
    explicit = vcr(system, [edit(), accept()], verify_edit=True)
    assert implicit == explicit
    answer, diag, requests = implicit
    assert answer == "Alpha, Beta" and diag["status"] == "accepted"
    assert [r["stage"] for r in diag["calls"]] == ["proposal_1", "semantic_verification"]
    assert len(requests) == 2
    assert quality.VERIFY in requests[-1][1]["messages"][0]["content"]


def test_direct_mode_uses_identical_proposal_and_no_semantic_request(system):
    _, verified, original_requests = vcr(system, [edit(), accept()])
    answer, direct, direct_requests = vcr(system, [edit()], verify_edit=False)
    assert answer == "Alpha, Beta" and direct["status"] == "accepted_direct"
    assert direct["decision"] == "EDIT" and len(direct_requests) == 1
    assert direct_requests[0] == original_requests[0]
    assert direct["proposal"] == verified["proposal"]
    assert direct["proposal_validation"] == verified["proposal_validation"]
    assert "verification" not in direct


@pytest.mark.parametrize("proposal,candidate", [
    (edit(source="unknown"), "Alpha"),
    (edit(old="absent"), "Alpha"),
    (edit(new="None"), "Alpha"),
    (edit(issue="not_an_allowed_issue"), "Alpha"),
    (edit(old="None", issue="incomplete_set"), "None"),
    (edit(old="1 January 2024", new="yesterday", issue="time_precision"), "1 January 2024"),
    (edit(new="Alpha one two three four five six seven eight", issue="missing_qualifier"), "Alpha"),
])
def test_direct_mode_keeps_all_original_source_and_edit_guards(system, proposal, candidate):
    answer, diag, requests = vcr(
        system, [proposal, proposal], candidate=candidate, verify_edit=False,
    )
    assert answer == candidate and diag["status"] == "invalid_proposal"
    assert not diag["proposal_validation"]["valid"]
    assert len(requests) == 2
    assert [r["stage"] for r in diag["calls"]] == ["proposal_1", "proposal_2"]


def test_validation_repair_accepts_only_later_valid_proposal(system):
    answer, diag, requests = vcr(
        system, [edit(source="unknown"), edit()], verify_edit=False,
    )
    assert answer == "Alpha, Beta" and diag["status"] == "accepted_direct"
    assert len(requests) == 2 and diag["proposal_validation"]["valid"]
    assert "unknown_source_coordinate" in requests[1][1]["messages"][0]["content"]


def test_direct_keep_and_unrouted_answers_do_not_change(system):
    answer, diag, requests = vcr(
        system, [{"decision": "KEEP", "reason": "Already complete."}], verify_edit=False,
    )
    assert answer == "Alpha" and diag["status"] == "kept" and len(requests) == 1
    answer, diag, requests = vcr(system, [], candidate="No.", verify_edit=False)
    assert answer == "No." and diag["status"] == "unrouted" and not requests


def test_direct_replays_original_proposal_without_any_model_call(system):
    _, original, _ = vcr(system, [edit(), accept()])
    answer, direct, requests = vcr(
        system, [], verify_edit=False, prior_calls=original["calls"][:1],
    )
    assert answer == "Alpha, Beta" and not requests
    assert direct["calls"] == original["calls"][:1]


def test_disable_edit_verifier_does_not_disable_restoration_or_abstention(system):
    factory, requests = client_factory([{"verdict": "REJECT", "reason": "Not supported."}])
    answer, diag = quality.review_quality(
        system, QUESTION, "None", "Alpha", factory("RESTORE"), MODEL, BEHAVIOR,
        quality.POLICIES[quality.PREMISE], verify_edit=False,
    )
    assert answer == "None" and diag["status"] == "vetoed" and len(requests) == 1
    assert diag["calls"][0]["stage"] == "semantic_verification"
    proposal = {"decision": "ABSTAIN", "reason": "Wrong owner.", "issue": "false_premise",
                "evidence_ids": ["D1:2"]}
    factory, requests = client_factory([proposal, {"verdict": "REJECT", "reason": "Uncertain."}])
    answer, diag = quality.review_quality(
        system, QUESTION, "Alpha", "Alpha", factory("ABSTAIN"), MODEL, BEHAVIOR,
        quality.POLICIES[quality.PREMISE], verify_edit=False,
    )
    assert answer == "Alpha" and diag["status"] == "vetoed" and len(requests) == 2
    assert diag["calls"][-1]["stage"] == "semantic_verification"


def test_joint_chain_keeps_ar_verification_and_fits_two_call_budget(system):
    factory, requests = client_factory([accept(), edit()])
    direct = controls.run_without_var(
        system, QUESTION, "Alpha", "None", factory, MODEL, BEHAVIOR,
        max_calls_per_arm=2, verify_vcr_edit=False,
    )
    assert direct["answer"] == "Alpha, Beta"
    assert direct["diagnostics"]["status"] == "complete"
    assert direct["diagnostics"]["logical_calls"] == len(requests) == 2
    stages = direct["diagnostics"]["stage_diagnostics"]
    assert stages["AR_AFTER_PG_NO_VAR"]["calls"][0]["stage"] == "semantic_verification"
    assert stages["VCR_AFTER_AR_NO_VAR"]["status"] == "accepted_direct"
    factory, requests = client_factory([accept(), edit()])
    verified = controls.run_without_var(
        system, QUESTION, "Alpha", "None", factory, MODEL, BEHAVIOR, max_calls_per_arm=2,
    )
    assert verified["answer"] == "Alpha" and len(requests) == 2
    assert verified["diagnostics"]["status"] == "budget_exhausted"


def test_direct_mode_cannot_bypass_invalid_proposal_when_budget_exhausted(system):
    factory, requests = client_factory([edit(source="unknown")])
    result = controls.run_without_var(
        system, QUESTION, "Alpha", "Alpha", factory, MODEL, BEHAVIOR,
        max_calls_per_arm=1, verify_vcr_edit=False,
    )
    assert result["answer"] == "Alpha" and len(requests) == 1
    assert result["diagnostics"]["status"] == "budget_exhausted"
    assert not result["diagnostics"]["stage_diagnostics"]["VCR_AFTER_AR_NO_VAR"][
        "proposal_validation"
    ]["valid"]


def test_default_chain_matches_explicit_flag_and_stage_cache_separates_modes(system):
    cache, identities = {}, []

    def store(name, identity, work):
        identities.append(copy.deepcopy(identity))
        key = content_hash(identity)
        if key not in cache:
            cache[key] = work()
        return copy.deepcopy(cache[key])

    factory, requests = client_factory([edit(), accept(), edit()])
    original = controls.run_without_var(
        system, QUESTION, "Alpha", "Alpha", factory, MODEL, BEHAVIOR, stage_store=store,
    )
    repeated = controls.run_without_var(
        system, QUESTION, "Alpha", "Alpha", factory, MODEL, BEHAVIOR,
        stage_store=store, verify_vcr_edit=True,
    )
    assert repeated == original and len(requests) == 2
    direct = controls.run_without_var(
        system, QUESTION, "Alpha", "Alpha", factory, MODEL, BEHAVIOR,
        stage_store=store, verify_vcr_edit=False,
    )
    assert len(requests) == 3 and direct["diagnostics"]["logical_calls"] == 1
    for flag in (True, False):
        matching = [i for i in identities if i["verify_vcr_edit"] is flag]
        assert matching
        assert all(i["policy_sha256"] == content_hash(
            controls.policy_manifest(verify_vcr_edit=flag),
        ) for i in matching)
    assert original["diagnostics"]["input_identity"] != direct["diagnostics"]["input_identity"]


@pytest.mark.parametrize("flag", [0, 1, "false", None])
def test_non_boolean_flags_fail_before_requests(system, flag):
    factory, requests = client_factory([])
    with pytest.raises(ValueError, match="boolean"):
        repair.run_vcr(system, QUESTION, "Alpha", "Alpha", factory("VCR"), MODEL, BEHAVIOR,
                       verify_edit=flag)
    with pytest.raises(ValueError, match="boolean"):
        controls.run_without_var(system, QUESTION, "Alpha", "Alpha", factory, MODEL, BEHAVIOR,
                                 verify_vcr_edit=flag)
    assert not requests
