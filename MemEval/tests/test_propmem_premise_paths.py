import copy
import importlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion
from test_propmem_a20_reuse import grade
from test_propmem_quality import BEHAVIOR, QUESTION, SOURCE_TEXT, abstain, accept, api

from agents_memory import propmem_quality as original
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_premise_paths import (
    P1,
    P2,
    POLICIES,
    PremisePathPolicy,
    allowed_operations,
    policy_manifest,
    review_path,
)

RESTORE_QUESTION = "Where did Melanie's dog hide a bone?"
OLD_ANSWER = "in Melanie's slipper"


@pytest.fixture
def system():
    result = PropMemSystem()
    result.entity_names = ["Caroline", "Melanie"]
    sessions = [
        RawSession(
            "session_1",
            0,
            "1:14 pm on 25 May, 2023",
            (RawTurn(0, "Caroline", SOURCE_TEXT, "D1:1"),),
        ),
        RawSession(
            "session_20",
            19,
            "1:14 pm on 29 September, 2023",
            (RawTurn(0, "Melanie", "My dog hid a bone in my slipper.", "D20:1"),),
        ),
    ]
    result.raw_sessions = {session.session_id: session for session in sessions}
    return result


def ask(system, client, name, **kwargs):
    question, candidate, previous = (
        (QUESTION, "LGBTQ+ folks", "LGBTQ+ folks")
        if name == P1
        else (RESTORE_QUESTION, "None", OLD_ANSWER)
    )
    return review_path(
        system,
        question,
        candidate,
        previous,
        client,
        "gpt-4.1-mini",
        BEHAVIOR,
        POLICIES[name],
        **kwargs,
    )


@pytest.mark.parametrize(
    "candidate,previous,name,expected",
    [
        ("a fact", "a fact", P1, ["ABSTAIN"]),
        ("a fact", "a fact", P2, []),
        (" None ", OLD_ANSWER, P1, []),
        (" None ", OLD_ANSWER, P2, ["RESTORE"]),
        ("None", "None", P1, []),
        ("None", "None", P2, []),
        ("No.", "No.", P1, []),
        ("No.", "No.", P2, []),
        ("None", "No", P2, []),
    ],
)
def test_paths_respect_original_routing_and_refusal_protections(
    candidate, previous, name, expected
):
    assert allowed_operations(RESTORE_QUESTION, candidate, previous, POLICIES[name]) == expected


@pytest.mark.parametrize("name", [P1, P2])
def test_hypothetical_preferences_still_cannot_enter_either_path(name):
    assert (
        allowed_operations("Would Melanie enjoy a dog park?", "None", "Yes", POLICIES[name]) == []
    )


@pytest.mark.parametrize("name", [P1, P2])
def test_disabled_path_keeps_exact_a19_without_reading_sources_or_calling_model(name):
    client, calls = api()
    candidate, previous = ("None", OLD_ANSWER) if name == P1 else (OLD_ANSWER, OLD_ANSWER)
    answer, diag = review_path(
        object(), RESTORE_QUESTION, candidate, previous, client, "reader", BEHAVIOR, POLICIES[name]
    )
    assert answer == candidate and diag["status"] == "path_disabled"
    assert diag["allowed_operations"] == [] and diag["decision"] == "KEEP"
    assert not diag["calls"] and not calls


@pytest.mark.parametrize("name", [P1, P2])
@pytest.mark.parametrize("approved", [True, False])
def test_active_prompts_parameters_and_decisions_match_frozen_a20(system, name, approved):
    operation = POLICIES[name].operation
    verdict = accept(operation) if approved else {"verdict": "REJECT", "reason": "Wrong event."}
    responses = [abstain(), verdict] if name == P1 else [verdict]
    full_client, full_calls = api(*copy.deepcopy(responses))
    path_client, path_calls = api(*copy.deepcopy(responses))
    question, candidate, previous = (
        (QUESTION, "LGBTQ+ folks", "LGBTQ+ folks")
        if name == P1
        else (RESTORE_QUESTION, "None", OLD_ANSWER)
    )
    full_answer, full_diag = original.review_quality(
        system,
        question,
        candidate,
        previous,
        full_client,
        "gpt-4.1-mini",
        BEHAVIOR,
        original.POLICIES[original.PREMISE],
    )
    answer, diag = ask(system, path_client, name)
    assert path_calls == full_calls
    assert answer == full_answer and diag["status"] == full_diag["status"]
    assert diag["status"] == ("accepted" if approved else "vetoed")
    assert diag["variant"] == name and diag["allowed_operations"] == [operation]
    assert len(path_calls) == (2 if name == P1 else 1)
    if name == P2 and approved:
        assert answer == OLD_ANSWER


def test_p1_rejects_a_model_proposal_to_restore_or_edit(system):
    client, calls = api(
        {"decision": "RESTORE", "issue": "over_rejection", "evidence_ids": ["D1:1"]},
        {"decision": "EDIT", "issue": "speaker_reference", "evidence_ids": ["D1:1"]},
    )
    answer, diag = ask(system, client, P1)
    assert answer == "LGBTQ+ folks" and diag["status"] == "invalid_proposal"
    assert len(calls) == 2


def test_p2_only_restores_exact_ancestor_even_if_verifier_supplies_another_answer(system):
    verdict = accept("RESTORE")
    verdict["answer"] = "an unrelated new answer"
    client, _ = api(verdict)
    answer, diag = ask(system, client, P2)
    assert diag["status"] == "accepted" and answer == OLD_ANSWER


@pytest.mark.parametrize("name", [P1, P2])
def test_failed_verification_resumes_without_resampling_successful_proposal(system, name):
    saved = []
    responses = (
        [abstain(), TimeoutError("temporary")] if name == P1 else [TimeoutError("temporary")]
    )
    client, _ = api(*responses)
    _, first = ask(system, client, name, on_call=saved.append)
    assert first["status"] == "request_error" and len(saved) == (1 if name == P1 else 0)
    client, calls = api(accept(POLICIES[name].operation))
    answer, second = ask(system, client, name, prior_calls=tuple(saved), on_call=saved.append)
    assert second["status"] == "accepted" and len(calls) == 1
    client, calls = api()
    assert ask(system, client, name, prior_calls=saved)[0] == answer
    assert not calls


def test_replay_rejects_calls_from_another_prompt_or_disabled_path(system):
    client, _ = api(abstain(), accept("ABSTAIN"))
    _, diag = ask(system, client, P1)
    saved = copy.deepcopy(diag["calls"])
    saved[0]["prompt_sha256"] = "another prompt"
    client, calls = api()
    with pytest.raises(ValueError, match="Cached quality call"):
        ask(system, client, P1, prior_calls=saved)
    with pytest.raises(ValueError, match="disabled or protected"):
        review_path(
            system,
            QUESTION,
            "LGBTQ+ folks",
            "LGBTQ+ folks",
            client,
            "reader",
            BEHAVIOR,
            POLICIES[P2],
            prior_calls=diag["calls"],
        )
    assert not calls


def test_protocol_records_enabled_operation_without_modifying_original_policies():
    assert set(original.POLICIES) == {original.PREMISE, original.COMPLETENESS, original.COMBINED}
    for name, calls in [(P1, 3), (P2, 1)]:
        manifest = policy_manifest(POLICIES[name])
        assert manifest["enabled_operations"] == [POLICIES[name].operation]
        assert manifest["maximum_calls_per_routed_question"] == calls
        assert manifest["abstention_verification_prompt"] == original.PREMISE_VERIFY
        assert manifest["restoration_verification_prompt"] == original.RESTORE_VERIFY
    assert not set(inspect.signature(review_path).parameters) & {
        "reference",
        "ground_truth",
        "category",
        "question_id",
        "f1",
        "judge",
    }
    with pytest.raises(ValueError, match="exactly"):
        PremisePathPolicy("invalid", "EDIT")


@pytest.fixture(scope="module")
def runner():
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    sys.path.insert(0, scripts)
    try:
        yield importlib.import_module("run_propmem_premise_paths")
    finally:
        sys.path.remove(scripts)


@pytest.fixture
def prepared_run(runner, tmp_path, system, monkeypatch):
    profile = runner.a20.a19.resolve_propmem_profile("published_concurrent")
    previous = [
        {
            "question_id": "conv:0:a",
            "question": QUESTION,
            "ground_truth": "",
            "category": 5,
            "predicted": "LGBTQ+ folks",
            **grade(passes=(1, 0, 0)),
        },
        {
            "question_id": "conv:1:b",
            "question": RESTORE_QUESTION,
            "ground_truth": OLD_ANSWER,
            "category": 4,
            "predicted": OLD_ANSWER,
            **grade(),
        },
    ]
    for row in previous:
        row.update(sample_id="conv", answer_status="ok", answer_diagnostics={})
        row["f1"] = runner.a20.evaluation.compute_f1(row["predicted"], row["ground_truth"])
    anchors = copy.deepcopy(previous)
    anchors[1].update(predicted="None", f1=0.0, **grade(passes=(0, 0, 0)))
    expected = {r["question_id"]: {**r, "answer": r["ground_truth"]} for r in anchors}
    paths = {}
    for label, rows, filename in [
        ("a19", anchors, runner.a20.a19.A19_NAME),
        ("a18", previous, runner.a20.a19.ANCHOR),
    ]:
        directory = tmp_path / label
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps({"status": "complete"}))
        result_path = directory / f"{filename}_results.json"
        result_path.write_text(json.dumps({"results": rows}))
        paths[label] = {
            "source_dir": str(directory),
            "manifest_sha256": runner.a20.a19.sha(directory / "manifest.json"),
            "results_sha256": runner.a20.a19.sha(result_path),
        }
    provenance = {**paths["a19"], "ancestor": paths["a18"]}
    monkeypatch.setattr(
        runner.a20,
        "prepare",
        lambda args: (anchors, previous, expected, {"conv": system}, profile, provenance),
    )
    monkeypatch.setattr(runner, "load_dotenv", lambda *args: None)
    monkeypatch.setattr(runner, "validate_profile_model_environment", lambda *args: None)
    roles = {
        name: SimpleNamespace(name=name, public_dict=lambda name=name: {"role": name})
        for name in ("reader", "evaluator")
    }
    monkeypatch.setattr(runner.a20.a19, "configure_review_roles", lambda *args: roles)
    for role in ("READER", "EVALUATOR"):
        monkeypatch.setenv(f"OPENAI_{role}_REQUESTS_PER_MINUTE", "90")
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        if "\n\nINPUT\n" in prompt:
            value = abstain()
        else:
            payload = json.loads(prompt.rsplit("\n\nCHANGE TO VERIFY\n", 1)[1])
            value = accept(payload["operation"])
        return ChatCompletion(
            id=f"test-{len(requests)}",
            created=0,
            model=profile.reader_model,
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(value)},
                }
            ],
        )

    def client(role):
        method = create if role.name == "reader" else lambda **kwargs: pytest.fail("new Judge call")
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=method)), close=lambda: None
        )

    monkeypatch.setattr(runner, "create_openai_client", client)
    return SimpleNamespace(
        anchors=anchors,
        previous=previous,
        profile=profile,
        system=system,
        requests=requests,
        output=tmp_path / "output",
    )


def test_cli_defaults_to_both_paths_and_rejects_duplicates(runner, tmp_path):
    args = ["--output-dir", str(tmp_path / "output")]
    assert runner.parse_args(args).variants == [P1, P2]
    with pytest.raises(ValueError, match="unique"):
        runner.parse_args([*args, "--variants", P1, P1])


def test_dry_run_has_no_requests_or_output_directory(runner, prepared_run, capsys):
    runner.main(["--output-dir", str(prepared_run.output), "--dry-run"])
    report = json.loads(capsys.readouterr().out)
    assert report["routes"][P1] == {"ABSTAIN": 1, "keep_without_review": 1}
    assert report["routes"][P2] == {"RESTORE": 1, "keep_without_review": 1}
    assert not prepared_run.requests and not prepared_run.output.exists()


def test_full_runner_audits_both_paths_and_resumes_without_resampling(runner, prepared_run):
    args = ["--output-dir", str(prepared_run.output), "--concurrency", "2"]
    runner.main(args)
    manifest = runner.a20.a19.read(prepared_run.output / "manifest.json")
    assert manifest["status"] == "complete" and len(prepared_run.requests) == 3
    audit = importlib.import_module("audit_propmem_a20_run")
    report = audit.audit(prepared_run.output)
    assert report["path_ablation_rows_verified"] == 4
    assert report["reader_calls_match_saved_calls_without_duplicate_component_generation"] == 3
    assert report["actual_new_judge_calls"] == 0
    for name in (P1, P2):
        payload = runner.a20.a19.read(prepared_run.output / name / f"{name}_results.json")
        changed = [r for r in payload["results"] if not r["shared_anchor_result"]]
        assert len(changed) == 1
        assert changed[0]["judge_reuse_source"] == ("automatic_refusal" if name == P1 else "a18")
    runner.main([*args, "--resume"])
    assert len(prepared_run.requests) == 3
    with pytest.raises(ValueError, match="identical frozen identity"):
        runner.main([*args, "--resume", "--variants", P1])
    snapshot = prepared_run.output / "runtime_code/src/agents_memory/propmem_premise_paths.py"
    snapshot.write_text("tampered snapshot")
    with pytest.raises(ValueError, match="Frozen ablation code was modified"):
        runner.main([*args, "--resume"])
    assert snapshot.read_text() == "tampered snapshot"


def test_successful_path_answer_is_reused_after_judge_failure(
    runner, prepared_run, monkeypatch, tmp_path
):
    calls = []

    def review(*args, **kwargs):
        calls.append(1)
        return "None", {"status": "accepted", "decision": "ABSTAIN", "calls": []}

    monkeypatch.setattr(runner, "review_path", review)
    monkeypatch.setattr(
        runner.a20.a19.paired, "capture_reader_client", lambda client, *args: client
    )
    anchor = {**prepared_run.anchors[0], "ground_truth": "a supported answer"}
    responses = [grade("error", (None, None, None)), grade(passes=(0, 0, 0))]
    cache = runner.a20.GradeCache(tmp_path, "id", lambda *args: responses.pop(0))
    kwargs = dict(
        anchor=anchor,
        previous=anchor,
        system=prepared_run.system,
        client=object(),
        profile=prepared_run.profile,
        policy=POLICIES[P1],
        output=tmp_path / P1,
        identity_sha="id",
        grades=cache,
    )
    assert runner.a20.needs_retry(runner.run_question(**kwargs))
    assert not runner.a20.needs_retry(runner.run_question(**kwargs))
    assert not runner.a20.needs_retry(runner.run_question(**kwargs))
    assert len(calls) == 1 and not responses
