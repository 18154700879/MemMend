import copy
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from test_propmem_premise_paths import system as base_system
from test_propmem_quality import BEHAVIOR, QUESTION, abstain, accept, api, keep

from agents_memory import propmem_focus_mechanisms as mechanism
from agents_memory import propmem_quality as quality
from agents_memory.propmem import RawSession, RawTurn
from agents_memory.propmem_scope_ablation import FOCUS, FULL, review_scope

ANSWER = "LGBTQ+ folks"


@pytest.fixture
def system():
    return base_system.__wrapped__()


def source(system, variant=FOCUS, values=None):
    client, requests = api(*(values if values is not None else [abstain(), accept("ABSTAIN")]))
    answer, diagnostic = review_scope(
        system, QUESTION, ANSWER, ANSWER, client, "gpt-4.1-mini", BEHAVIOR,
        variant, ["session_1"],
    )
    return answer, diagnostic, requests


def run(system, client, variant, **kwargs):
    return mechanism.review_mechanism(
        system, QUESTION, ANSWER, ANSWER, client, "gpt-4.1-mini", BEHAVIOR, variant, **kwargs
    )


def split_focus(prompt):
    before, after = prompt.split("\n\nFOCUSED ORIGINAL TURNS ")
    heading, after = after.split("\n", 1)
    focus, tail = after.split("\n\n", 1)
    return before, heading, json.loads(focus), tail


@pytest.mark.parametrize(
    "variant,source_variant,expected_focus",
    [("focus_proposer_only", FOCUS, False), ("focus_verifier_only", FULL, True)],
)
def test_mixed_arms_reuse_exact_proposals_and_change_only_verifier_focus(
    system, variant, source_variant, expected_focus
):
    _, original, original_requests = source(system, source_variant)
    client, requests = api(accept("ABSTAIN"))
    saved = []
    answer, diag = run(
        system, client, variant, frozen_diagnostic=original, on_call=saved.append
    )
    assert answer == "None" and len(requests) == len(saved) == 1
    assert diag["reused_calls"] == original["calls"][:1]
    assert diag["calls"] == saved
    old = split_focus(original_requests[-1]["messages"][0]["content"])
    new = split_focus(requests[0]["messages"][0]["content"])
    assert old[:2] == new[:2] and old[3] == new[3]
    assert bool(new[2]) is expected_focus
    assert diag["source_request_hashes"] == [original["calls"][0]["prompt_sha256"]]


def test_rationale_adds_only_frozen_reason_to_verification_json(system):
    _, original, original_requests = source(system)
    client, requests = api(accept("ABSTAIN"))
    _, diag = run(system, client, "verifier_with_rationale", frozen_diagnostic=original)
    old_prefix, old_json = original_requests[-1]["messages"][0]["content"].split(
        "\n\nCHANGE TO VERIFY\n"
    )
    new_prefix, new_json = requests[0]["messages"][0]["content"].split(
        "\n\nCHANGE TO VERIFY\n"
    )
    inputs = json.loads(new_json)
    assert inputs.pop("proposal_reason") == original["proposal"]["reason"]
    assert old_prefix == new_prefix and inputs == json.loads(old_json)
    assert "current_answer" not in inputs and "proposed_answer" not in inputs
    assert diag["calls"][0]["stage"] == "semantic_verification"


def test_frozen_repair_is_replayed_without_shifting_new_call_resume(system):
    malformed = {**abstain(), "evidence_ids": ["imaginary"]}
    _, original, _ = source(system, FOCUS, [malformed, abstain(), accept("ABSTAIN")])
    client, requests = api(TimeoutError("interrupted"))
    answer, failed = run(system, client, "focus_proposer_only", frozen_diagnostic=original)
    assert answer == ANSWER and failed["status"] == "request_error"
    assert len(failed["reused_calls"]) == 2 and failed["calls"] == []
    saved = []
    client, requests = api(accept("ABSTAIN"))
    answer, completed = run(
        system, client, "focus_proposer_only", frozen_diagnostic=original,
        prior_calls=failed["calls"], on_call=saved.append,
    )
    assert answer == "None" and len(requests) == len(saved) == 1
    client, requests = api()
    callbacks = []
    answer, resumed = run(
        system, client, "focus_proposer_only", frozen_diagnostic=original,
        prior_calls=saved, on_call=callbacks.append,
    )
    assert answer == "None" and not requests and not callbacks
    assert resumed["calls"] == completed["calls"]


def test_wrong_frozen_source_and_wrong_resume_raise_before_calls(system):
    _, full, _ = source(system, FULL)
    client, requests = api()
    with pytest.raises(ValueError, match="Frozen proposal request"):
        run(system, client, "focus_proposer_only", frozen_diagnostic=full)
    assert not requests
    _, original, _ = source(system)
    bad = copy.deepcopy(original)
    bad["proposal"]["reason"] += " changed"
    with pytest.raises(ValueError, match="Frozen proposal validation"):
        run(system, client, "focus_proposer_only", frozen_diagnostic=bad)
    with pytest.raises(ValueError, match="Cached mechanism call"):
        run(
            system, client, "focus_proposer_only", frozen_diagnostic=original,
            prior_calls=original["calls"],
        )
    assert not requests


def test_no_focus_no_verifier_keeps_citation_checks_and_ignores_semantic_veto(system):
    _, original, _ = source(
        system, FULL, [abstain(), {"verdict": "REJECT", "reason": "Uncertain attribution"}]
    )
    client, requests = api()
    answer, diag = run(system, client, "no_focus_no_verifier", frozen_diagnostic=original)
    assert answer == "None" and diag["status"] == "accepted"
    assert diag["calls"] == [] and len(diag["reused_calls"]) == 1 and not requests
    bad = {**abstain(), "evidence_ids": ["not-a-source"]}
    _, original, _ = source(system, FULL, [bad, bad])
    answer, diag = run(system, client, "no_focus_no_verifier", frozen_diagnostic=original)
    assert answer == ANSWER and diag["status"] == "invalid_proposal" and not requests


def test_keep_has_no_verifier_and_rejects_unused_resume_suffix(system):
    _, original, _ = source(system, FOCUS, [keep()])
    client, requests = api()
    answer, diag = run(system, client, "focus_proposer_only", frozen_diagnostic=original)
    assert answer == ANSWER and diag["status"] == "kept" and not requests
    with pytest.raises(ValueError, match="unused suffix"):
        run(
            system, client, "focus_proposer_only", frozen_diagnostic=original,
            prior_calls=[{"stage": "semantic_verification"}],
        )


def test_focus_only_cannot_read_or_cite_excluded_turns(system):
    client, requests = api(abstain(), accept("ABSTAIN"))
    answer, diag = run(system, client, "focus_only")
    assert answer == "None" and diag["visible_source_ids"] == ["session_1:turn=0"]
    for request in requests:
        prompt = request["messages"][0]["content"]
        assert "My dog hid" not in prompt and "29 September" not in prompt
        assert "D20:1" not in prompt
        assert "D1:1" in prompt and "25 May" in prompt and "Caroline" in prompt
    assert len(system.raw_sessions) == 2
    unseen = {**abstain(), "evidence_ids": ["D20:1"]}
    client, requests = api(unseen, unseen)
    answer, diag = run(system, client, "focus_only")
    assert answer == ANSWER and diag["status"] == "invalid_proposal"
    assert len(requests) == 2
    client, _ = api(abstain(), {**accept("ABSTAIN"), "evidence_ids": ["D20:1"]})
    answer, diag = run(system, client, "focus_only")
    assert answer == ANSWER and diag["status"] == "invalid_verification"


def test_focus_only_preserves_nonconsecutive_coordinates_and_aliases(system):
    session = system.raw_sessions["session_1"]
    system.raw_sessions["session_1"] = replace(
        session, turns=(replace(session.turns[0], turn_index=9, dia_id="D1:10"),)
    )
    client, requests = api(
        {**abstain(), "evidence_ids": ["D1:10"]},
        {**accept("ABSTAIN"), "evidence_ids": ["session_1:turn=9"]},
    )
    answer, diag = run(system, client, "focus_only")
    assert answer == "None" and diag["visible_source_ids"] == ["session_1:turn=9"]
    assert "turn=9 dia_id=D1:10" in requests[0]["messages"][0]["content"]


def test_new_proposal_resume_emits_only_new_verifier_callback(system):
    saved = []
    client, _ = api(abstain(), TimeoutError("interrupted"))
    _, diag = run(system, client, "focus_only", on_call=saved.append)
    assert diag["status"] == "request_error" and len(saved) == 1
    callbacks = []
    client, requests = api(accept("ABSTAIN"))
    answer, diag = run(
        system, client, "focus_only", prior_calls=saved, on_call=callbacks.append
    )
    assert answer == "None" and len(requests) == len(callbacks) == 1
    assert [c["stage"] for c in diag["calls"]] == ["proposal_1", "semantic_verification"]


def test_random_focus_matches_count_and_length_deterministically_without_mutation(system):
    sessions = [RawSession(
        "session_3", 2, "2023-06-01",
        tuple(RawTurn(i, "Caroline", f"Object {i} was here.", f"D3:{i}") for i in range(30)),
    )]
    catalog = quality.source_catalog(sessions)
    relevant = [catalog[f"session_3:turn={i}"] for i in (1, 3, 6, 9)]
    before = copy.deepcopy(sessions)
    selected, diag = mechanism.random_focus(QUESTION, ANSWER, sessions, relevant)
    assert (selected, diag) == mechanism.random_focus(QUESTION, ANSWER, sessions, relevant)
    assert sessions == before
    assert len(selected) == len(relevant) == len({r["source_id"] for r in selected})
    assert abs(diag["actual_tokens"] - diag["target_tokens"]) < 10
    assert not diag["fallback_original_focus_for_budget"]
    assert diag["token_residual"] == diag["actual_tokens"] - diag["target_tokens"]
    assert not diag["same_sources_as_relevant"]
    assert all(record == catalog[record["source_id"]] for record in selected)


def test_random_focus_retains_full_history_in_both_requests(system):
    client, requests = api(abstain(), accept("ABSTAIN"))
    run(system, client, "random_focus")
    assert len(requests) == 2
    for request in requests:
        assert "My dog hid a bone in my slipper." in request["messages"][0]["content"]


def test_random_empty_and_entire_pool_focus_are_valid(system):
    sessions = list(system.raw_sessions.values())
    selected, diag = mechanism.random_focus(QUESTION, ANSWER, sessions, [])
    assert selected == [] and diag["token_residual"] == 0
    catalog = quality.source_catalog(sessions)
    relevant = [catalog["D1:1"], catalog["D20:1"]]
    selected, diag = mechanism.random_focus(QUESTION, ANSWER, sessions, relevant)
    assert selected == relevant and diag["same_sources_as_relevant"]


def test_random_oversized_samples_never_fall_back_to_relevant_focus(monkeypatch):
    class FixedSampler:
        def __init__(self, seed):
            pass

        def sample(self, population, count):
            return [1]

    monkeypatch.setattr(mechanism.random, "Random", FixedSampler)
    sessions = [RawSession(
        "session_1", 0, "2023-01-01",
        (RawTurn(0, "A", "Brief."), RawTurn(1, "B", "Much longer text. " * 30)),
    )]
    relevant = [quality.source_catalog(sessions)["session_1:turn=0"]]
    selected, diag = mechanism.random_focus(QUESTION, ANSWER, sessions, relevant)
    assert selected[0]["source_id"] == "session_1:turn=1"
    assert diag["token_residual"] > 0 and not diag["cap_satisfied"]
    assert not diag["fallback_original_focus_for_budget"]


@pytest.mark.parametrize("variant", mechanism.VARIANTS)
def test_protected_routing_does_not_read_sources_or_call_model(variant):
    client, requests = api()
    answer, diag = mechanism.review_mechanism(
        object(), QUESTION, "None", ANSWER, client, "reader", BEHAVIOR, variant
    )
    assert answer == "None" and diag["status"] == "path_disabled" and not requests


def test_parallel_arms_do_not_mutate_original_globals(system):
    original = quality.focused_sources
    before = copy.deepcopy(system.raw_sessions)

    def worker(variant):
        client, _ = api(abstain(), accept("ABSTAIN"))
        return run(system, client, variant)

    with ThreadPoolExecutor(max_workers=2) as executor:
        answers = list(executor.map(worker, ["random_focus", "focus_only"]))
    assert all(answer == "None" for answer, _ in answers)
    assert quality.focused_sources is original and system.raw_sessions == before
