import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_premise import (
    review_answer,
    review_route,
    source_catalog,
    validate_review,
)
from agents_memory.propmem_profiles import CompletionBehavior

BEHAVIOR = CompletionBehavior(500, True, 0.1)
QUESTION = "What type of individuals does the adoption agency Melanie is considering support?"
TEXT = "I chose them because they help LGBTQ+ folks with adoption."


def session(number, speaker, text):
    return RawSession(
        f"session_{number}",
        number - 1,
        "1:14 pm on 25 May, 2023",
        (RawTurn(0, speaker, text, f"D{number}:1"),),
    )


@pytest.fixture
def system():
    value = PropMemSystem()
    value.entity_names = ["Caroline", "Melanie"]
    first = session(1, "Caroline", TEXT)
    value.raw_sessions = {first.session_id: first}
    return value


def client(*values):
    responses = list(values)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        value = responses.pop(0)
        if isinstance(value, Exception):
            raise value
        content = value if isinstance(value, str) else json.dumps(value)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
            ],
            model="test-reader",
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def abstain():
    return {
        "decision": "ABSTAIN",
        "status": "CONTRADICTED",
        "reason": "The agency belongs to Caroline.",
        "conflict": {
            "kind": "subject",
            "question_span": "the adoption agency Melanie is considering",
            "requested_value": "Melanie",
            "observed_value": "Caroline",
            "scope": "The draft transfers Caroline's chosen agency to Melanie.",
            "evidence": [
                {"source_id": "D1:1", "speaker": "Caroline", "field": "text", "quote": TEXT}
            ],
        },
    }


def keep(status="INSUFFICIENT"):
    return {"decision": "KEEP", "status": status, "reason": "Retain the documented answer."}


def need(query="Melanie adoption agency"):
    return {
        "decision": "NEED_EVIDENCE",
        "status": "INSUFFICIENT",
        "reason": "Check the other person's agency.",
        "queries": [query],
    }


def test_wrong_person_requires_actual_speaker_and_original_clause(system):
    api, calls = client(abstain())
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        list(system.raw_sessions.values()),
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "None"
    assert diag["review_status"] == "accepted"
    assert diag["rounds"][0]["validation"]["source_ids"] == ["session_1:turn=0"]
    assert len(calls) == 1
    assert TEXT in calls[0]["messages"][0]["content"]
    assert calls[0]["max_tokens"] > BEHAVIOR.max_output_tokens


def test_explanatory_person_value_is_bound_to_the_verified_speaker(system):
    value = abstain()
    value["conflict"]["observed_value"] = (
        "Caroline is the one considering adoption agencies, not Melanie"
    )
    api, calls = client(value)
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        list(system.raw_sessions.values()),
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "None" and diag["review_status"] == "accepted" and len(calls) == 1


@pytest.mark.parametrize(
    "description",
    [
        "Melanie is the one considering adoption agencies",
        "Caroline and Melanie",
        "Caroline is not the person",
    ],
)
def test_explanatory_name_cannot_bypass_speaker_or_group_constraints(system, description):
    value = abstain()
    value["conflict"]["observed_value"] = description
    result = validate_review(
        value, QUESTION, source_catalog(list(system.raw_sessions.values())), system.entity_names
    )
    assert not result["valid"]


def test_wrong_event_is_rejected_using_original_fact(system):
    flood = "My old area was hit by a nasty flood last week. Lots of homes were ruined."
    source = session(2, "Caroline", flood)
    system.raw_sessions = {source.session_id: source}
    value = abstain()
    value["reason"] = "The question substitutes drought for this flood."
    value["conflict"].update(
        kind="event",
        question_span="the drought",
        requested_value="drought",
        observed_value="flood",
        scope="The same disaster affecting the old area's houses.",
        evidence=[{"source_id": "D2:1", "speaker": "Caroline", "field": "text", "quote": flood}],
    )
    api, _ = client(value)
    answer, diag = review_answer(
        system,
        "How did the drought impact Caroline's old area?",
        "Homes ruined by flood",
        [source],
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "None" and diag["decision"] == "ABSTAIN"


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda v: v["conflict"]["evidence"][0].update(speaker="Melanie"), "speaker_mismatch"),
        (
            lambda v: v["conflict"]["evidence"][0].update(source_id="D99:1"),
            "unknown_source_or_field",
        ),
        (
            lambda v: v["conflict"]["evidence"][0].update(quote="Melanie chose this agency."),
            "quote_not_in_source",
        ),
        (lambda v: v.update(status="INSUFFICIENT"), "absence_is_not_contradiction"),
        (
            lambda v: v["conflict"].update(question_span="Caroline owns a dog"),
            "condition_not_in_question",
        ),
        (lambda v: v["conflict"].update(observed_value="Alice"), "unknown_person_binding"),
        (
            lambda v: v["conflict"]["evidence"][0].update(
                quote="they help LGBTQ+ folks with adoption"
            ),
            "subject_conflict_needs_original_first_person_speaker",
        ),
        (lambda v: v.update(answer="None"), "invalid_review_fields"),
    ],
)
def test_invalid_conflict_never_replaces_existing_answer(system, change, error):
    value = abstain()
    change(value)
    api, _ = client(value, value)
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        list(system.raw_sessions.values()),
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "LGBTQ+ folks"
    assert diag["review_status"] == "invalid_review"
    assert error in diag["rounds"][0]["validation"]["errors"]


def test_whitespace_folding_does_not_allow_paraphrases(system):
    value = abstain()
    value["conflict"]["evidence"][0]["quote"] = TEXT.replace(" ", "\n  ")
    assert validate_review(
        value, QUESTION, source_catalog(list(system.raw_sessions.values())), system.entity_names
    )["valid"]


@pytest.mark.parametrize(
    "question,candidate,route",
    [
        (QUESTION, "None", "existing_abstention"),
        ("Is Oscar Melanie's pet?", "No", "explicit_negative_answer"),
        ("Would Melanie prefer a national park or a theme park?", "national park", "hypothetical"),
        ("What places might Melanie enjoy?", "national parks", "hypothetical"),
    ],
)
def test_existing_refusals_negative_facts_and_hypothetical_choices_are_preserved(
    system, question, candidate, route
):
    api, calls = client()
    answer, diag = review_answer(
        system, question, candidate, list(system.raw_sessions.values()), api, "reader", BEHAVIOR
    )
    assert answer == candidate and diag["route"] == route
    assert not calls


def test_word_none_inside_a_real_answer_does_not_skip_review():
    assert review_route("What is her next action?", "Nonetheless, she plans to visit.") == "review"


def supported_keep(person="Caroline"):
    return {
        "decision": "KEEP",
        "status": "SUPPORTED",
        "reason": "The named person's agency matches.",
        "alignment": {
            "subject": "matched",
            "event": "matched",
            "relation": "matched",
            "time": "not_required",
        },
        "support": [
            {
                "source_id": "D1:1",
                "speaker": "Caroline",
                "quote": TEXT,
                "person": person,
                "binding": "first_person",
            }
        ],
    }


def test_supported_keep_requires_person_binding_not_just_true_quoted_content(system):
    catalog = source_catalog(list(system.raw_sessions.values()))
    correct_question = QUESTION.replace("Melanie", "Caroline")
    assert validate_review(supported_keep(), correct_question, catalog, system.entity_names)[
        "valid"
    ]
    bad = validate_review(supported_keep("Melanie"), QUESTION, catalog, system.entity_names)
    assert not bad["valid"]
    assert "support_first_person_attributed_to_wrong_person" in bad["errors"]
    bad = validate_review(supported_keep(), QUESTION, catalog, system.entity_names)
    assert "question_people_not_covered_by_support" in bad["errors"]


def test_supported_keep_cannot_declare_a_conflicting_event(system):
    value = supported_keep()
    value["alignment"]["event"] = "contradicted"
    result = validate_review(
        value,
        QUESTION.replace("Melanie", "Caroline"),
        source_catalog(list(system.raw_sessions.values())),
        system.entity_names,
    )
    assert not result["valid"]
    assert "supported_keep_needs_matching_question_conditions" in result["errors"]


def test_invalid_person_match_gets_one_bounded_source_based_repair(system):
    api, calls = client(supported_keep(), abstain())
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        list(system.raw_sessions.values()),
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "None" and diag["review_status"] == "accepted"
    assert len(calls) == 2 and diag["validation_repair"]
    assert "question_people_not_covered_by_support" in calls[1]["messages"][0]["content"]
    assert TEXT in calls[1]["messages"][0]["content"]


def test_normal_lists_and_equivalent_dates_are_retained_verbatim(system):
    for question, candidate in [
        ("What did Melanie do?", "joined a church, bought a cross necklace"),
        ("When was the workshop?", "14 July 2023"),
    ]:
        api, _ = client(keep())
        answer, _ = review_answer(
            system, question, candidate, list(system.raw_sessions.values()), api, "reader", BEHAVIOR
        )
        assert answer == candidate


def test_insufficient_evidence_can_add_same_conversation_sources_once(system):
    extra = session(2, "Melanie", "I chose an adoption agency that supports LGBTQ+ folks.")
    system.raw_sessions[extra.session_id] = extra
    api, calls = client(need(), keep())
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        [system.raw_sessions["session_1"]],
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "LGBTQ+ folks" and len(calls) == 2
    assert diag["added_session_ids"] == ["session_2"]
    assert extra.turns[0].text not in calls[0]["messages"][0]["content"]
    assert extra.turns[0].text in calls[1]["messages"][0]["content"]
    assert TEXT in calls[1]["messages"][0]["content"]


def test_unresolved_search_gap_does_not_become_refusal(system):
    api, calls = client(need("unrecorded zirconium spacecraft"))
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        list(system.raw_sessions.values()),
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "LGBTQ+ folks" and len(calls) == 1
    assert diag["review_status"] == "insufficient_evidence"


def test_second_lookup_request_cannot_exceed_the_budget(system):
    extra = session(2, "Melanie", "We discussed another adoption agency.")
    system.raw_sessions[extra.session_id] = extra
    api, calls = client(need(), need())
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        [system.raw_sessions["session_1"]],
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "LGBTQ+ folks" and len(calls) == 2
    assert diag["review_status"] == "insufficient_evidence"


def test_resume_reuses_the_first_review_after_second_request_fails(system):
    extra = session(2, "Melanie", "We discussed another adoption agency.")
    system.raw_sessions[extra.session_id] = extra
    saved = []
    api, _ = client(need(), RuntimeError("Connection error"))
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        [system.raw_sessions["session_1"]],
        api,
        "reader",
        BEHAVIOR,
        on_round=lambda r: saved.append(copy.deepcopy(r)),
    )
    assert answer == "LGBTQ+ folks" and diag["review_status"] == "request_error" and len(saved) == 1
    retry_api, calls = client(keep())
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        [system.raw_sessions["session_1"]],
        retry_api,
        "reader",
        BEHAVIOR,
        prior_rounds=saved,
    )
    assert answer == "LGBTQ+ folks" and diag["review_status"] == "kept" and len(calls) == 1


def test_storage_failure_is_not_reported_as_a_model_refusal(system):
    api, _ = client(keep())

    def fail(_):
        raise OSError("disk failure")

    with pytest.raises(OSError, match="disk failure"):
        review_answer(
            system,
            QUESTION,
            "LGBTQ+ folks",
            list(system.raw_sessions.values()),
            api,
            "reader",
            BEHAVIOR,
            on_round=fail,
        )


@pytest.mark.parametrize("reply", ["not json", "", [], {"decision": "ABSTAIN"}])
def test_invalid_model_output_keeps_the_original_answer(system, reply):
    api, _ = client(reply, reply)
    answer, diag = review_answer(
        system,
        QUESTION,
        "LGBTQ+ folks",
        list(system.raw_sessions.values()),
        api,
        "reader",
        BEHAVIOR,
    )
    assert answer == "LGBTQ+ folks" and diag["review_status"] == "invalid_review"


def test_other_conversation_source_is_rejected_before_call(system):
    api, calls = client()
    with pytest.raises(ValueError, match="exact sessions"):
        review_answer(
            system,
            QUESTION,
            "LGBTQ+ folks",
            [session(9, "Other", "Unrelated")],
            api,
            "reader",
            BEHAVIOR,
        )
    assert not calls


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location("a19_reuse", scripts / "run_propmem_a19_reuse.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


@pytest.fixture
def anchor():
    return {
        "question_id": "conv:0:digest",
        "sample_id": "conv",
        "question": QUESTION,
        "ground_truth": "",
        "predicted": "LGBTQ+ folks",
        "f1": 0.0,
        "answer_status": "ok",
        "judge_status": "ok",
        "judge_relevant": 1,
        "judge_complete": 0,
        "judge_accurate": 0,
        "judge_explanation": "frozen original grade",
        "answer_diagnostics": {"raw_session_ids": ["session_1"]},
    }


def test_unchanged_wrong_answer_keeps_original_judge_without_a_call(runner, anchor, monkeypatch):
    monkeypatch.setattr(
        runner.evaluation, "evaluate_with_judge", lambda *a: pytest.fail("Must reuse the score")
    )
    row = runner.score_result(anchor, anchor["predicted"], {"review_status": "kept"})
    assert row["judge_explanation"] == anchor["judge_explanation"]
    assert row["f1"] == 0 and row["judge_reused"]
    assert "premise_guard" not in anchor["answer_diagnostics"]


def test_accepted_abstention_uses_existing_scoring_without_modifying_anchor(runner, anchor):
    before = copy.deepcopy(anchor)
    row = runner.score_result(anchor, "None", {"review_status": "accepted"})
    assert row["f1"] == 1 and [row[k] for k in runner.paired.JUDGE_KEYS] == [1, 1, 1]
    assert anchor == before and not row["judge_reused"]


def test_successful_guard_is_not_rerun_for_a_judge_failure(
    runner, anchor, system, monkeypatch, tmp_path
):
    calls = []
    monkeypatch.setattr(runner.paired, "capture_reader_client", lambda value, *args: value)
    monkeypatch.setattr(
        runner,
        "review_answer",
        lambda *args, **kwargs: (calls.append(1) or "None", {"review_status": "accepted"}),
    )
    grades = [{"judge_status": "error"}, {"judge_status": "ok"}]
    monkeypatch.setattr(runner.evaluation, "evaluate_with_judge", lambda *a: grades.pop(0))
    profile = SimpleNamespace(reader_model="reader", answer=BEHAVIOR)
    first = runner.run_question(anchor, system, object(), profile, tmp_path, "identity")
    assert runner.needs_retry(first)
    second = runner.run_question(anchor, system, object(), profile, tmp_path, "identity")
    assert not runner.needs_retry(second) and len(calls) == 1


def test_checkpoint_tampering_and_cross_run_reuse_are_rejected(runner, tmp_path):
    path = tmp_path / "checkpoint.json"
    runner.checkpoint(path, "run-one", "q", {"answer": "None"})
    with pytest.raises(ValueError, match="identity"):
        runner.checked_checkpoint(path, "run-two", "q")
    saved = json.loads(path.read_text())
    saved["value"]["answer"] = "changed"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="modified"):
        runner.checked_checkpoint(path, "run-one", "q")


def test_review_needs_no_extraction_or_embedding_credentials(runner, monkeypatch):
    import os

    for role in ("READER", "EVALUATOR", "RETRIEVAL_AGENT", "EMBEDDING"):
        for suffix in ("API_KEYS", "API_KEY"):
            monkeypatch.delenv(f"{role}_{suffix}", raising=False)
    monkeypatch.setenv("OPENAI_API_KEYS", "shared-test-credential")
    monkeypatch.setenv("READER_API_KEY", "dedicated-reader-credential")
    calls = []
    monkeypatch.setattr(
        runner, "resolve_role_config", lambda role, **kwargs: calls.append(role) or kwargs
    )
    config = runner.configure_review_roles(
        SimpleNamespace(reader_model="reader", judge_model="judge")
    )
    assert calls == ["reader", "evaluator"]
    assert os.environ["READER_API_KEY"] == "dedicated-reader-credential"
    assert "READER_API_KEYS" not in os.environ
    assert os.environ["EVALUATOR_API_KEYS"] == "shared-test-credential"
    assert set(config) == {"reader", "evaluator"}
