import copy
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion
from test_propmem_premise import keep as premise_keep
from test_propmem_quality import BEHAVIOR, QUESTION, SOURCE_TEXT, abstain, accept, keep

from agents_memory.propmem import PropMemSystem, RawSession, RawTurn


@pytest.fixture(scope="module")
def runner():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    yield importlib.import_module("run_propmem_stage_cascade")
    sys.path.pop(0)


def api(*values):
    queue, requests = list(values), []

    def create(**kwargs):
        requests.append(kwargs)
        value = queue.pop(0)
        if isinstance(value, Exception):
            raise value
        return ChatCompletion.model_validate(
            {
                "id": "mock",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1-mini-2025-04-14",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(value)},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    ), requests


@pytest.fixture
def system():
    system = PropMemSystem()
    system.entity_names = ["Caroline", "Melanie"]
    session = RawSession(
        "session_1", 0, "25 May, 2023", (RawTurn(0, "Caroline", SOURCE_TEXT, "D1:1"),)
    )
    system.raw_sessions = {session.session_id: session}
    return system


@pytest.fixture
def profile():
    public = {"reader_model": "gpt-4.1-mini", "judge_model": "gpt-5.2"}
    return SimpleNamespace(**public, answer=BEHAVIOR, public_dict=lambda: public)


def score(passes=(1, 0, 0)):
    return dict(
        zip(("judge_relevant", "judge_complete", "judge_accurate"), passes, strict=True)
    ) | {"judge_explanation": "frozen", "judge_status": "ok"}


@pytest.fixture
def initial(runner, system):
    text = system._serialize_raw_sessions(list(system.raw_sessions.values()))
    return {
        "question_id": "conv:0:abcdef",
        "sample_id": "conv",
        "question": QUESTION,
        "ground_truth": "",
        "category": 5,
        "predicted": "LGBTQ+ folks",
        "f1": 0.0,
        "answer_status": "ok",
        **score(),
        "answer_diagnostics": {
            "raw_session_ids": ["session_1"],
            "reader_evidence_sha256": runner.hashlib.sha256(text.encode()).hexdigest(),
        },
    }


def controls(runner, initial, system, profile):
    client, _ = api(premise_keep(), keep())
    first, d1 = runner.invoke("a19", initial, initial["predicted"], system, profile, client)
    last, d2 = runner.invoke("p1", initial, first, system, profile, client)
    a19 = copy.deepcopy(initial)
    a19["predicted"] = first
    a19["answer_diagnostics"]["premise_guard"] = d1
    p1 = copy.deepcopy(a19)
    p1["predicted"] = last
    p1["answer_diagnostics"]["quality_review"] = d2
    return {"a19": a19, "p1": p1}


def test_exact_stage_reuse_requires_reconstructed_candidate_and_previous(
    runner, initial, system, profile
):
    old = controls(runner, initial, system, profile)
    assert runner.exact_replay("a19", initial, initial["predicted"], system, profile, old["a19"])
    assert runner.exact_replay("p1", initial, initial["predicted"], system, profile, old["p1"])
    different = {**initial, "predicted": "a different initial answer"}
    assert (
        runner.exact_replay("a19", different, different["predicted"], system, profile, old["a19"])
        is None
    )
    # Even with an identical current A19 answer, P1's previous argument must be rebuilt.
    assert (
        runner.exact_replay("p1", different, initial["predicted"], system, profile, old["p1"])
        is None
    )


def test_equal_answer_with_different_evidence_cannot_reuse(runner, initial, system, profile):
    old = controls(runner, initial, system, profile)
    altered = copy.deepcopy(initial)
    altered["answer_diagnostics"]["raw_session_ids"] = []
    assert (
        runner.exact_replay("a19", altered, initial["predicted"], system, profile, old["a19"])
        is None
    )


def test_full_replay_produces_no_physical_reader_calls(runner, initial, system, profile, tmp_path):
    old = controls(runner, initial, system, profile)
    grades = runner.ExactGradeCache(
        tmp_path, "id", lambda *args: pytest.fail("new grade"), [("p1", [old["p1"]])]
    )
    row = runner.run_question(
        "a3_a19_p1",
        initial,
        system,
        profile,
        old,
        runner.mechanism.no_api_client(),
        tmp_path,
        "id",
        grades,
    )
    assert not runner.needs_retry(row)
    assert row["predicted"] == initial["predicted"]
    assert row["judge_reuse_source"] == "frozen:p1"
    stages = row["answer_diagnostics"]["stage_cascade"]
    assert all(stages[s]["origin"] == "historical_exact_request_replay" for s in ("a19", "p1"))
    assert not list(tmp_path.rglob("*.json.gz"))


def test_changed_initial_reexecutes_both_stages_and_preserves_previous(
    runner, initial, system, profile, tmp_path
):
    old = controls(runner, initial, system, profile)
    changed = {**initial, "predicted": "New upstream answer"}
    client, requests = api(premise_keep(), keep())
    grades = runner.ExactGradeCache(
        tmp_path, "id", lambda *args: pytest.fail("new grade"), [("initial", [changed])]
    )
    row = runner.run_question(
        "a16_a19_p1", changed, system, profile, old, client, tmp_path, "id", grades
    )
    assert row["predicted"] == "New upstream answer" and len(requests) == 2
    runtime = json.loads(requests[1]["messages"][0]["content"].rsplit("\n\nINPUT\n", 1)[1])
    assert runtime["candidate"] == runtime["previous_candidate"] == changed["predicted"]
    assert not set(runtime) & {"ground_truth", "category", "f1", "question_id"}
    assert len(list((tmp_path / "reader_traces").rglob("*.json.gz"))) == 2


def test_a19_failure_blocks_p1_then_resume_retries_only_missing_stage(
    runner, initial, system, profile, tmp_path
):
    old = controls(runner, initial, system, profile)
    changed = {**initial, "predicted": "New upstream answer"}
    grades = runner.ExactGradeCache(
        tmp_path, "id", lambda *args: pytest.fail("new grade"), [("initial", [changed])]
    )
    client, requests = api(TimeoutError("network unavailable"))
    first = runner.run_question(
        "a3_a19_p1", changed, system, profile, old, client, tmp_path, "id", grades
    )
    assert runner.needs_retry(first) and len(requests) == 1
    assert first["answer_diagnostics"]["stage_cascade"]["p1"]["origin"] == "blocked"
    client, requests = api(premise_keep(), keep())
    second = runner.run_question(
        "a3_a19_p1", changed, system, profile, old, client, tmp_path, "id", grades
    )
    assert not runner.needs_retry(second) and len(requests) == 2


def test_p1_verifier_resume_retains_successful_a19_and_proposal(
    runner, initial, system, profile, tmp_path
):
    old = controls(runner, initial, system, profile)
    changed = {**initial, "predicted": "New upstream answer"}
    grades = runner.ExactGradeCache(
        tmp_path,
        "id",
        lambda qid, q, ref, a: runner.a20.fixed_judge(
            q, ref, a, runner.mechanism.no_api_client(), "gpt-5.2"
        ),
        [],
    )
    client, requests = api(premise_keep(), abstain(), TimeoutError("temporary"))
    first = runner.run_question(
        "a3_a19_p1", changed, system, profile, old, client, tmp_path, "id", grades
    )
    assert runner.needs_retry(first) and len(requests) == 3
    client, requests = api(accept("ABSTAIN"))
    second = runner.run_question(
        "a3_a19_p1", changed, system, profile, old, client, tmp_path, "id", grades
    )
    assert not runner.needs_retry(second) and second["predicted"] == "None" and len(requests) == 1
    assert second["judge_reuse_source"] == "automatic_refusal"
    assert (
        runner.run_question(
            "a3_a19_p1",
            changed,
            system,
            profile,
            old,
            runner.mechanism.no_api_client(),
            tmp_path,
            "id",
            grades,
        )
        == second
    )


def test_stage_resume_rejects_changed_input_or_identity(runner, initial, system, profile, tmp_path):
    old = controls(runner, initial, system, profile)
    runner.run_stage(
        "a19",
        initial,
        initial["predicted"],
        system,
        profile,
        old["a19"],
        runner.mechanism.no_api_client(),
        tmp_path,
        "id",
    )
    with pytest.raises(ValueError, match="input changed"):
        runner.run_stage(
            "a19", initial, "changed", system, profile, old["a19"], None, tmp_path, "id"
        )
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.run_stage(
            "a19",
            initial,
            initial["predicted"],
            system,
            profile,
            old["a19"],
            None,
            tmp_path,
            "other",
        )


def test_exact_grade_key_includes_reference_and_successful_low_grades_are_not_retried(
    runner, initial, tmp_path
):
    calls = []
    cache = runner.ExactGradeCache(
        tmp_path,
        "id",
        lambda *args: calls.append(args) or score((0, 0, 0)),
        [("source", [initial])],
    )
    assert (
        cache.get(initial["question_id"], QUESTION, "", initial["predicted"])[1] == "frozen:source"
    )
    assert (
        cache.get(initial["question_id"], QUESTION, "different reference", initial["predicted"])[1]
        == "new_judge"
    )
    assert (
        cache.get(initial["question_id"], QUESTION, "different reference", initial["predicted"])[1]
        == "a20_shared"
    )
    assert len(calls) == 1


def test_dry_run_does_not_resolve_keys_or_write_output(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "prepare", lambda args: {"anchors": [], "dry_run_counts": {}})
    monkeypatch.setattr(
        runner.a20.a19, "configure_review_roles", lambda *args: pytest.fail("credentials")
    )
    monkeypatch.setattr(runner, "create_openai_client", lambda *args: pytest.fail("client"))
    output = tmp_path / "must_not_exist"
    runner.main(["--dry-run", "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("mode", ["new", "reused", "new_judge"])
def test_end_to_end_mock_run_audit_and_tampered_stage_rejection(
    runner, initial, system, profile, tmp_path, monkeypatch, mode
):
    auditor = importlib.import_module("audit_propmem_stage_cascade")
    if mode == "new_judge":
        initial = {**initial, "ground_truth": "Reference fact"}
    old = controls(runner, initial, system, profile)
    changed = initial if mode == "reused" else {**initial, "predicted": "New upstream answer"}
    qid = initial["question_id"]
    context = {
        "anchors": [old["a19"]],
        "previous": [initial],
        "profile": profile,
        "a19": {qid: old["a19"]},
        "p1": {qid: old["p1"]},
        "systems": {"conv": system},
        "initial": {name: {qid: changed} for name in runner.INITIAL},
        "expected": {qid: {**initial, "answer": ""}},
        "dry_run_counts": {},
        "source": {
            "source_dir": str(tmp_path / "source"),
            "ancestor": {"source_dir": str(tmp_path / "ancestor")},
        },
        "controls": {
            "initial": {name: {"path": str(tmp_path / f"{name}.json")} for name in runner.INITIAL}
        },
    }
    monkeypatch.setattr(runner, "prepare", lambda args: context)
    monkeypatch.setattr(runner, "validate_profile_model_environment", lambda *args: None)
    for role_name in ("READER", "EVALUATOR"):
        monkeypatch.setenv(f"OPENAI_{role_name}_REQUESTS_PER_MINUTE", "30")
    role = SimpleNamespace(public_dict=lambda: {"model": "mock"})
    monkeypatch.setattr(
        runner.a20.a19, "configure_review_roles", lambda *args: {"reader": role, "evaluator": role}
    )
    values = [] if mode == "reused" else [premise_keep(), keep()]
    if mode == "new_judge":
        values = [
            premise_keep(),
            abstain(),
            accept("ABSTAIN"),
            {"relevant": 0, "complete": 0, "accurate": 0, "explanation": "Incorrect refusal"},
        ]
    client, _ = api(*values)
    client.close = lambda: None
    monkeypatch.setattr(runner, "create_openai_client", lambda role: client)
    output = tmp_path / "run"
    runner.main(["--output-dir", str(output), "--variants", "a3_a19_p1", "--concurrency", "1"])
    report = auditor.audit(output)
    assert report["status"] == "passed" and report["output_rows"] == 1
    assert report["reader"]["a3_a19_p1"]["a19"]["calls"] == (0 if mode == "reused" else 1)
    assert (
        report["reader"]["a3_a19_p1"]["p1"]["calls"]
        == {"reused": 0, "new": 1, "new_judge": 2}[mode]
    )
    assert report["judge"]["calls"] == (1 if mode == "new_judge" else 0)
    with pytest.raises(ValueError, match="Resume requires"):
        runner.main(["--output-dir", str(output), "--variants", "a3_a19_p1"])
    path = next((output / "a3_a19_p1" / "stage_checkpoints" / "p1").glob("*.json"))
    saved = runner.a20.a19.read(path)
    saved["value"]["answer"] = "tampered"
    runner.atomic_write_json(path, saved)
    with pytest.raises(ValueError, match="content was modified"):
        auditor.audit(output)
