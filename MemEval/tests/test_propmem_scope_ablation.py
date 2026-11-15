import copy
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_propmem_premise_paths import system as base_system
from test_propmem_quality import BEHAVIOR, QUESTION, abstain, accept, api

from agents_memory import propmem_quality as quality
from agents_memory.propmem_premise_paths import P1, POLICIES, review_path
from agents_memory.propmem_scope_ablation import FOCUS, FULL, RETRIEVED, review_scope


@pytest.fixture
def system():
    return base_system.__wrapped__()


def run(system, client, variant, **kwargs):
    return review_scope(
        system,
        QUESTION,
        "LGBTQ+ folks",
        "LGBTQ+ folks",
        client,
        "gpt-4.1-mini",
        BEHAVIOR,
        variant,
        ["session_1"],
        **kwargs,
    )


def test_focus_control_preserves_all_original_requests_and_decisions(system):
    old_client, old_calls = api(abstain(), accept("ABSTAIN"))
    new_client, new_calls = api(abstain(), accept("ABSTAIN"))
    answer, old = review_path(
        system,
        QUESTION,
        "LGBTQ+ folks",
        "LGBTQ+ folks",
        old_client,
        "gpt-4.1-mini",
        BEHAVIOR,
        POLICIES[P1],
    )
    new_answer, new = run(system, new_client, FOCUS)
    assert new_calls == old_calls
    assert new_answer == answer == "None"
    assert new["calls"] == old["calls"]


def test_full_without_focus_changes_only_the_focus_json(system):
    full_client, full_calls = api(abstain(), accept("ABSTAIN"))
    control_client, control_calls = api(abstain(), accept("ABSTAIN"))
    run(system, full_client, FULL)
    run(system, control_client, FOCUS)
    for actual, control in zip(full_calls, control_calls, strict=True):
        left = actual["messages"][0]["content"]
        right = control["messages"][0]["content"]
        start = "\n\nFOCUSED ORIGINAL TURNS "
        left_before, left_after = left.split(start)
        right_before, right_after = right.split(start)
        assert left_before == right_before
        left_header, left_after = left_after.split("\n", 1)
        right_header, right_after = right_after.split("\n", 1)
        assert left_header == right_header
        left_json, left_tail = left_after.split("\n\n", 1)
        right_json, right_tail = right_after.split("\n\n", 1)
        assert json.loads(left_json) == []
        assert json.loads(right_json)
        assert left_tail == right_tail


def test_retrieved_scope_cannot_cite_removed_sessions(system):
    proposed = {**abstain(), "evidence_ids": ["D20:1"]}
    client, calls = api(copy.deepcopy(proposed), copy.deepcopy(proposed))
    before = dict(system.raw_sessions)
    answer, diag = run(system, client, RETRIEVED)
    assert answer == "LGBTQ+ folks" and diag["status"] == "invalid_proposal"
    assert all(c["stage"].startswith("proposal_") for c in diag["calls"])
    assert len(calls) == 2
    assert "My dog hid" not in calls[0]["messages"][0]["content"]
    assert system.raw_sessions == before


def test_scope_interventions_do_not_mutate_shared_reviewer_globals(system):
    original_focus = quality.focused_sources

    def one(variant):
        client, calls = api(abstain(), accept("ABSTAIN"))
        result = run(system, client, variant)
        return result, calls

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(one, [FULL, FOCUS, RETRIEVED]))
    assert quality.focused_sources is original_focus
    assert all(r[0][0] == "None" for r in results)
    assert len(system.raw_sessions) == 2


def test_failed_verifier_resumes_same_proposal_and_scope(system):
    saved = []
    client, _ = api(abstain(), TimeoutError("temporary"))
    _, first = run(system, client, FULL, on_call=saved.append)
    assert first["status"] == "request_error" and len(saved) == 1
    client, calls = api(accept("ABSTAIN"))
    answer, second = run(system, client, FULL, prior_calls=saved, on_call=saved.append)
    assert answer == "None" and second["status"] == "accepted" and len(calls) == 1
    with pytest.raises(ValueError, match="Cached quality call"):
        run(system, api()[0], RETRIEVED, prior_calls=saved)


@pytest.mark.parametrize("variant", [FULL, FOCUS, RETRIEVED])
def test_existing_refusal_stays_protected_without_evidence_access(variant):
    client, calls = api()
    answer, diag = review_scope(
        object(),
        QUESTION,
        "None",
        "old answer",
        client,
        "reader",
        BEHAVIOR,
        variant,
        [],
    )
    assert answer == "None" and diag["status"] == "path_disabled" and not calls
