import copy
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_propmem_a20_reuse import grade
from test_propmem_quality import BEHAVIOR, QUESTION, SOURCE_TEXT, abstain, accept, api

from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_premise_paths import P1, POLICIES, review_path


@pytest.fixture(scope="module")
def runner():
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    sys.path.insert(0, scripts)
    try:
        yield importlib.import_module("run_propmem_mechanism_ablation")
    finally:
        sys.path.remove(scripts)


@pytest.fixture
def system():
    result = PropMemSystem()
    result.entity_names = ["Caroline", "Melanie"]
    session = RawSession(
        "session_1",
        0,
        "1:14 pm on 25 May, 2023",
        (RawTurn(0, "Caroline", SOURCE_TEXT, "D1:1"),),
    )
    result.raw_sessions = {session.session_id: session}
    return result


@pytest.fixture
def previous(runner):
    row = {
        "question_id": "conv:0:abc",
        "sample_id": "conv",
        "question": QUESTION,
        "ground_truth": "",
        "category": 5,
        "predicted": "LGBTQ+ folks",
        "answer_status": "ok",
        "answer_diagnostics": {},
        **grade(passes=(1, 0, 0)),
    }
    row["f1"] = runner.a20.evaluation.compute_f1(row["predicted"], row["ground_truth"])
    return row


@pytest.fixture
def profile():
    return SimpleNamespace(reader_model="gpt-4.1-mini", answer=BEHAVIOR)


def source_row(system, previous, verdict):
    client, _ = api(abstain(), verdict)
    answer, diag = review_path(
        system,
        previous["question"],
        previous["predicted"],
        previous["predicted"],
        client,
        "gpt-4.1-mini",
        BEHAVIOR,
        POLICIES[P1],
    )
    row = copy.deepcopy(previous)
    row["predicted"] = answer
    row["answer_diagnostics"]["quality_review"] = diag
    return row


@pytest.mark.parametrize(
    "verdict,status",
    [
        ({"verdict": "REJECT", "reason": "No contradiction."}, "vetoed"),
        ({"verdict": "ACCEPT", "reason": "Missing required fields."}, "invalid_verification"),
        (accept("ABSTAIN"), "accepted"),
    ],
)
def test_no_verifier_accepts_same_validated_proposal_regardless_of_verifier(
    runner, system, previous, profile, verdict, status
):
    source = source_row(system, previous, verdict)
    replayed = runner.replay_p1(previous, previous, system, profile, source)
    assert replayed[1]["status"] == status
    answer, diag = runner.frozen_no_verifier(previous, replayed)
    assert answer == "None" and diag["status"] == "accepted"
    assert diag["calls"] == []
    assert len(diag["mechanism"]["reused_proposal_calls"]) == 1
    assert diag["mechanism"]["ignored_historical_verification_calls"] == 1
    assert "verification" not in diag


def test_no_verifier_still_rejects_unvalidated_citations(runner, previous):
    replayed = (
        previous["predicted"],
        {
            "status": "invalid_proposal",
            "allowed_operations": ["ABSTAIN"],
            "calls": [],
            "proposal": abstain(),
            "proposal_validation": {
                "valid": False,
                "decision": "ABSTAIN",
                "errors": ["unknown_source_coordinate"],
            },
        },
    )
    answer, diag = runner.frozen_no_verifier(previous, replayed)
    assert answer == previous["predicted"] and diag["decision"] == "KEEP"


def test_direct_reuse_rebuilds_prompts_and_rejects_wrong_input_or_extra_calls(
    runner, system, previous, profile
):
    source = source_row(system, previous, accept("ABSTAIN"))
    replayed = runner.replay_p1(previous, previous, system, profile, source)
    answer, diag = runner.reused_direct(replayed)
    assert answer == "None" and not diag["calls"]
    assert diag["mechanism"]["all_rebuilt_prompt_hashes_match"]
    assert len(diag["mechanism"]["reused_calls"]) == 2
    different = {**previous, "predicted": "changed answer"}
    with pytest.raises(ValueError, match="Cached quality call"):
        runner.replay_p1(different, previous, system, profile, source)
    source["answer_diagnostics"]["quality_review"]["calls"].append(
        source["answer_diagnostics"]["quality_review"]["calls"][-1]
    )
    with pytest.raises(ValueError, match="consume exactly"):
        runner.replay_p1(previous, previous, system, profile, source)


def test_exact_p1_grade_reused_and_reference_mismatch_rejected(runner, previous):
    frozen = {**previous, "predicted": "None", "f1": 1.0, **grade()}
    diag = {"status": "accepted", "decision": "ABSTAIN", "calls": []}
    row = runner.score_answer(previous, "None", diag, [("p1", frozen)], object())
    assert row["judge_reuse_source"] == "p1" and row["f1"] == 1.0
    bad = {**frozen, "ground_truth": "different reference"}
    with pytest.raises(ValueError, match="exact question and reference"):
        runner.score_answer(previous, "None", diag, [("p1", bad)], object())


def test_direct_new_call_resumes_after_verifier_failure_without_reproposal(
    runner, system, previous, profile, tmp_path, monkeypatch
):
    anchor = {**previous, "predicted": "None", "f1": 1.0, **grade()}
    frozen = copy.deepcopy(anchor)
    monkeypatch.setattr(
        runner.a20.a19.paired, "capture_reader_client", lambda client, *args: client
    )
    client, calls = api(abstain(), TimeoutError("temporary transport failure"))
    kwargs = dict(
        name=runner.DIRECT,
        anchor=anchor,
        previous=previous,
        frozen_row=frozen,
        replayed=None,
        system=system,
        client=client,
        profile=profile,
        output=tmp_path,
        identity_sha="identity",
        grades=object(),
    )
    first = runner.run_question(**kwargs)
    assert runner.a20.needs_retry(first) and len(calls) == 2
    assert not list((tmp_path / "answer_checkpoints").glob("*.json"))
    client, calls = api(accept("ABSTAIN"))
    kwargs["client"] = client
    second = runner.run_question(**kwargs)
    assert not runner.a20.needs_retry(second) and len(calls) == 1
    kwargs["client"] = runner.no_api_client()
    assert runner.run_question(**kwargs) == second


def test_judge_failure_reuses_frozen_answer_and_retry_cache(runner, previous, tmp_path):
    previous = {**previous, "ground_truth": "specific fact", "f1": 0.5}
    replayed = (
        previous["predicted"],
        {
            "status": "vetoed",
            "allowed_operations": ["ABSTAIN"],
            "calls": [],
            "proposal": abstain(),
            "proposal_validation": {"valid": True, "decision": "ABSTAIN", "answer": "None"},
        },
    )
    attempts = []

    def judge(*args):
        attempts.append(args)
        return grade() if len(attempts) == 2 else {**grade(), "judge_status": "error"}

    cache = runner.a20.GradeCache(tmp_path, "id", judge)
    kwargs = dict(
        name=runner.NO_VERIFIER,
        anchor=previous,
        previous=previous,
        frozen_row=previous,
        replayed=replayed,
        system=object(),
        client=runner.no_api_client(),
        profile=object(),
        output=tmp_path,
        identity_sha="id",
        grades=cache,
    )
    assert runner.a20.needs_retry(runner.run_question(**kwargs))
    assert not runner.a20.needs_retry(runner.run_question(**kwargs))
    assert not runner.a20.needs_retry(runner.run_question(**kwargs))
    assert len(attempts) == 2


def test_dry_run_does_not_read_credentials_create_output_or_call_models(
    runner, previous, tmp_path, monkeypatch
):
    source = tmp_path / "a19"
    ancestor = tmp_path / "a18"
    output = tmp_path / "output"
    monkeypatch.setattr(
        runner.a20,
        "prepare",
        lambda args: (
            [previous],
            [previous],
            {},
            {},
            object(),
            {"ancestor": {"source_dir": str(ancestor)}},
        ),
    )
    monkeypatch.setattr(runner, "read_frozen_p1", lambda *args: ({}, {}, {"counts": {}}, {}))

    def forbidden(*args, **kwargs):
        raise AssertionError("Dry run must stay offline")

    monkeypatch.setattr(runner, "load_dotenv", forbidden)
    monkeypatch.setattr(runner, "create_openai_client", forbidden)
    runner.main(["--source-dir", str(source), "--output-dir", str(output), "--dry-run"])
    assert not output.exists()


def test_complete_mock_run_audits_and_resumes_without_new_calls(
    runner, system, previous, tmp_path, monkeypatch
):
    import json

    from openai.types.chat import ChatCompletion

    profile = runner.a20.a19.resolve_propmem_profile("published_concurrent")
    parents = [copy.deepcopy(previous), {**copy.deepcopy(previous), "question_id": "conv:1:def"}]
    anchors = copy.deepcopy(parents)
    anchors[1].update(predicted="None", f1=1.0, **grade())
    first = source_row(system, parents[0], {"verdict": "REJECT", "reason": "No contradiction."})
    answer, diag = review_path(
        system,
        parents[1]["question"],
        "None",
        parents[1]["predicted"],
        runner.no_api_client(),
        profile.reader_model,
        profile.answer,
        POLICIES[P1],
    )
    second = copy.deepcopy(anchors[1])
    second["predicted"] = answer
    second["answer_diagnostics"]["quality_review"] = diag
    source = {first["question_id"]: first, second["question_id"]: second}
    replayed = {
        row["question_id"]: runner.replay_p1(
            row, parent, system, profile, source[row["question_id"]]
        )
        for row, parent in zip(anchors, parents, strict=True)
    }
    expected = {r["question_id"]: {**r, "answer": r["ground_truth"]} for r in anchors}
    provenance = {
        "source_dir": str(tmp_path / "a19"),
        "ancestor": {"source_dir": str(tmp_path / "a18")},
    }
    frozen = {"source_dir": str(tmp_path / "p1"), "counts": {"reused": 1, "new": 1}}
    verification = {"test_frozen_verification": True}
    monkeypatch.setattr(
        runner.a20,
        "prepare",
        lambda args: (anchors, parents, expected, {"conv": system}, profile, provenance),
    )
    monkeypatch.setattr(
        runner, "read_frozen_p1", lambda *args: (source, replayed, frozen, verification)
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
        value = abstain() if "\n\nINPUT\n" in prompt else accept("ABSTAIN")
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
        def unexpected(**kwargs):
            pytest.fail("New Judge call was unnecessary")

        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create if role.name == "reader" else unexpected)
            ),
            close=lambda: None,
        )

    monkeypatch.setattr(runner, "create_openai_client", client)
    output = tmp_path / "output"
    args = [
        "--source-dir",
        provenance["source_dir"],
        "--p1-source-dir",
        frozen["source_dir"],
        "--output-dir",
        str(output),
        "--concurrency",
        "2",
    ]
    runner.main(args)
    assert len(requests) == 2
    auditor = importlib.import_module("audit_propmem_mechanism_ablation")
    report = auditor.audit(output, tmp_path / "data.json")
    assert report["verified_output_rows"] == 4
    assert report["new_reader_calls"] == 2 and report["new_judge_calls"] == 0
    runner.main([*args, "--resume"])
    assert len(requests) == 2
    with pytest.raises(ValueError, match="identical identity"):
        runner.main([*args, "--resume", "--variants", runner.DIRECT])
