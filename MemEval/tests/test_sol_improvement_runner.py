"""Offline integration coverage for frozen-source Sol repair and pilot accounting."""

import copy
import gzip
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_profiles import CompletionBehavior


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "sol_improvement_runner_test", scripts / "run_sol_improvement.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def fake_client(values):
    queue, calls = list(values), []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if not queue:
            pytest.fail("Unexpected API request")
        value = queue.pop(0)
        if isinstance(value, Exception):
            raise value
        return ChatCompletion.model_validate(
            {
                "id": f"offline-{len(calls)}",
                "object": "chat.completion",
                "created": 1,
                "model": kwargs["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(value)},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def approved():
    return {
        "verdict": "ACCEPT",
        "premise": "SUPPORTED",
        "reason": "Alice wrote these books.",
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
            "question_requires": "All books.",
            "missing_or_wrong_in_original": "A source-listed book is absent.",
            "revision_repairs": "Return all books.",
        },
    }


def edit():
    return {
        "decision": "EDIT",
        "issue": "incomplete_set",
        "reason": "Add missing book.",
        "evidence_ids": ["D1:1"],
        "edits": [{"old": "Alpha", "new": "Alpha, Beta"}],
    }


def grade():
    return {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "Offline grade."}


def campaign(
    runner, directory, values, *, full="None", sc="Alpha", question="Which books has Alice written?"
):
    qid = "conversation:0:offline"
    expected = {
        qid: {
            "question_id": qid,
            "sample_id": "conversation",
            "question": question,
            "answer": "REFERENCE_ONLY_NOT_FOR_READER",
            "category": 4,
        }
    }
    args = SimpleNamespace(
        output_dir=directory,
        model="gpt-5.6-sol",
        judge_model="gpt-5.2",
        reasoning_effort="low",
        max_output_tokens=16384,
    )
    behavior = CompletionBehavior(500, True, None, require_json_answer=True)
    system = PropMemSystem(embedding_client=object(), use_propositions=False, use_clustering=False)
    system.entity_names = ["Alice", "Bob"]
    source = RawSession(
        "session_1", 0, "1 January, 2024", (RawTurn(0, "Alice", "I wrote Alpha and Beta.", "D1:1"),)
    )
    system.raw_sessions = {source.session_id: source}
    row = {
        "question_id": qid,
        "sample_id": "conversation",
        "question": question,
        "category": 4,
        "ground_truth": "REFERENCE_ONLY_NOT_FOR_READER",
        "predicted": full,
        "answer_status": "ok",
        "judge_status": "ok",
        "judge_relevant": 0,
        "judge_complete": 0,
        "judge_accurate": 0,
        "judge_explanation": "Source grade.",
        "answer_diagnostics": {
            "fresh_upstream_answers": {"SC": sc},
            "raw_session_ids": ["session_1"],
            "reader_evidence_sha256": "frozen",
        },
    }
    sources = {arm: {qid: copy.deepcopy(row)} for arm in runner.SOURCE_ARMS}
    identity = {"run_id": "offline_sol_repair", "source": "frozen"}
    client, calls = fake_client(values)
    value = runner.Campaign(
        args, identity, expected, {"conversation": system}, {}, behavior, client, sources
    )
    return value, qid, calls


def traces(path):
    return [json.loads(gzip.decompress(p.read_bytes())) for p in path.glob("*.json.gz")]


def test_shared_ar_is_restored_once_and_gold_only_reaches_judge(runner, tmp_path):
    value, qid, calls = campaign(
        runner, tmp_path, [approved(), edit(), approved(), grade(), grade()]
    )
    rows = value.run_question(qid)
    assert {a: r["predicted"] for a, r in rows.items()} == {
        "SC": "Alpha",
        "Full_VAR": "None",
        "AR": "Alpha",
        "AR_VCR": "Alpha, Beta",
    }
    assert rows["Full_VAR"]["judge_reuse_source"] == "frozen_sol_Full_VAR"
    assert rows["AR"]["judge_reuse_source"] == "a20_shared"
    assert rows["AR_VCR"]["answer_diagnostics"]["shared_AR_answer_sha256"] == content_hash("Alpha")
    reader = [r for r in calls if r["model"] == "gpt-5.6-sol"]
    judge = [r for r in calls if r["model"] == "gpt-5.2"]
    assert len(reader) == 3 and len(judge) == 2
    assert all("REFERENCE_ONLY_NOT_FOR_READER" not in str(r) and qid not in str(r) for r in reader)
    assert all("REFERENCE_ONLY_NOT_FOR_READER" in str(r) for r in judge)
    assert all(
        r["max_completion_tokens"] == 16384 and r["reasoning_effort"] == "low" for r in reader
    )
    assert all(r["max_completion_tokens"] == 512 and "reasoning_effort" not in r for r in judge)
    assert len(traces(tmp_path / "reader_traces")) == 3
    assert value.run_question(qid) == rows and len(calls) == 5
    assert all(
        not r["answer_diagnostics"]["fresh_upstream_reader_generated"] for r in rows.values()
    )


def test_transport_failure_keeps_proposal_and_retries_only_verifier(runner, tmp_path):
    value, qid, calls = campaign(
        runner,
        tmp_path,
        [edit(), TimeoutError("offline timeout"), approved(), grade()],
        full="Alpha",
    )
    with pytest.raises(RuntimeError, match="request error"):
        value.run_question(qid)
    stem = runner.base.sha_bytes(qid)
    assert (tmp_path / "stage_checkpoints/AR" / f"{stem}.json").exists()
    assert not (tmp_path / "stage_checkpoints/AR_VCR" / f"{stem}.json").exists()
    saved = json.loads((tmp_path / "call_checkpoints/AR_VCR" / f"{stem}.json").read_text())
    assert len(saved["value"]["calls"]) == 1
    rows = value.run_question(qid)
    assert rows["AR_VCR"]["predicted"] == "Alpha, Beta" and len(calls) == 4
    assert calls[1] == calls[2]
    assert len(traces(tmp_path / "reader_traces/errors")) == 1
    assert len(traces(tmp_path / "reader_traces")) == 2


def test_unrouted_exact_source_answers_do_not_call_models(runner, tmp_path):
    value, qid, calls = campaign(
        runner, tmp_path, [], full="Alpha", question="What is Alice's book called?"
    )
    rows = value.run_question(qid)
    assert not calls
    assert all(r["predicted"] == "Alpha" for r in rows.values())
    assert all(r["judge_reuse_source"] == "frozen_sol_Full_VAR" for r in rows.values())


def test_cached_source_grade_requires_exact_reference_question_and_answer(runner, tmp_path):
    value, qid, calls = campaign(runner, tmp_path, [grade(), grade(), grade()], full="Alpha")
    question = value.expected[qid]["question"]
    reference = value.expected[qid]["answer"]
    assert value.get_grade(qid, question, reference, "Alpha")[1] == "frozen_sol_Full_VAR"
    for q, ref, answer in [
        (question, "changed-reference", "Alpha"),
        ("Changed question?", reference, "Alpha"),
        (question, reference, "Alpha."),
    ]:
        assert value.get_grade(qid, q, ref, answer)[1] == "new_judge"
    assert len(calls) == 3


def test_semantic_invalid_proposal_stays_valid_keep_across_resume(runner, tmp_path):
    invalid = {"decision": "EDIT", "issue": "incomplete_set", "edits": []}
    value, qid, calls = campaign(runner, tmp_path, [invalid, invalid], full="Alpha")
    rows = value.run_question(qid)
    assert rows["AR_VCR"]["predicted"] == "Alpha"
    assert rows["AR_VCR"]["answer_diagnostics"]["quality_review"]["status"] == "invalid_proposal"
    assert len(calls) == 2
    assert value.run_question(qid) == rows and len(calls) == 2


def test_modified_call_checkpoint_is_rejected(runner, tmp_path):
    value, qid, _ = campaign(runner, tmp_path, [edit(), TimeoutError("offline")], full="Alpha")
    with pytest.raises(RuntimeError):
        value.run_question(qid)
    path = tmp_path / "call_checkpoints/AR_VCR" / f"{runner.base.sha_bytes(qid)}.json"
    record = json.loads(path.read_text())
    record["value"]["calls"][0]["response_text"] = "changed"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="modified"):
        value.run_question(qid)


def test_selection_ignores_labels_outcomes_and_preserves_frozen_order(runner, tmp_path):
    expected = {
        f"c{c}:{i}": {"sample_id": f"c{c}", "category": 1, "answer": "unused"}
        for c in range(10)
        for i in range(25)
    }

    def rank(qid):
        return content_hash([20260917, "sol_improvement_pilot_v1", qid])

    pilot = set()
    for c in range(10):
        pilot.update(sorted((q for q in expected if q.startswith(f"c{c}:")), key=rank)[:20])
    pilot = sorted(pilot, key=rank)
    remaining = sorted(set(expected) - set(pilot), key=rank)
    path = tmp_path / "selection.json"
    path.write_text(
        json.dumps(
            {
                "pilot_question_ids": pilot,
                "remaining_question_ids": remaining,
                "full_order_sha256": content_hash(pilot + remaining),
                "pilot_size": 200,
                "source_results_sha256": runner.SOURCE_HASHES["Full_VAR/Full_VAR_results.json"],
                "source_identity_sha256": runner.SOURCE_IDENTITY,
            }
        )
    )
    assert runner.question_order(expected, path) == (pilot, pilot + remaining)
    for q in expected.values():
        q.update(category=5, answer="changed", f1=0.123, judge_accurate=0)
    assert runner.question_order(expected, path) == (pilot, pilot + remaining)
    saved = json.loads(path.read_text())
    saved["pilot_question_ids"].reverse()
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="selection"):
        runner.question_order(expected, path)


def test_pilot_scores_only_common_completed_ids_and_bootstraps_conversations(runner):
    records = {a: {} for a in runner.ARMS}
    for arm in runner.ARMS:
        for qid, conv, score in [("a", "one", 0.0), ("b", "one", 0.0), ("c", "two", 1.0)]:
            records[arm][qid] = {
                "question_id": qid,
                "sample_id": conv,
                "f1": score,
                "ground_truth": "x",
                "predicted": "x",
                "judge_relevant": 1,
                "judge_complete": 1,
                "judge_accurate": 1,
                "answer_diagnostics": {"quality_review": {"status": "kept"}},
            }
    report = runner.paired_report(records, ["a", "b", "c", "missing"], samples=100)
    assert report["n_complete_all_arms"] == 3
    assert report["arms"]["SC"]["macro_f1"] == 0.5
    assert report["arms"]["SC"]["judge_mean"] == 1.0
    assert report["comparisons"]["AR_vs_Full_VAR"]["delta_macro_f1_ci95"] == [0.0, 0.0]
    assert not report["pilot_gate"]["met"]
    del records["AR"]["b"]
    report = runner.paired_report(records, ["a", "b", "c"], samples=100)
    assert report["question_ids"] == ["a", "c"]
    assert all(r["n"] == 2 for r in report["arms"].values())


def test_persist_retains_full_denominator_but_pilot_report_does_not(runner, tmp_path):
    value, qid, _ = campaign(
        runner, tmp_path, [], full="Alpha", question="What is Alice's book called?"
    )
    rows = value.run_question(qid)
    records = {a: {qid: row} for a, row in rows.items()}
    expected = {**value.expected, "missing": {**value.expected[qid], "question_id": "missing"}}
    runner.persist_results(
        tmp_path, value.identity, records, expected, [qid, "missing"], "canary_complete", {}, 0
    )
    report = runner.write_pilot_report(tmp_path, records, [qid, "missing"])
    assert report["n_complete_all_arms"] == 1 and report["arms"]["AR"]["n"] == 1
    saved = json.loads((tmp_path / "SC/SC_results.json").read_text())
    assert saved["experiment_metadata"]["fresh_upstream_reader_generated"] is False
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "canary_complete"
    assert runner.load_records(tmp_path, value.identity_sha, expected) == records


def test_frozen_source_hash_checked_before_any_answer_read(runner, tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Frozen source content changed"):
        runner.frozen_sources(tmp_path, [], {}, {}, {})


def test_full_run_requires_finished_pilot_and_uses_integer_judge_gate(runner):
    records = {a: {} for a in runner.ARMS}
    runner.require_pilot_gate(records, ["a", "b"], pilot_only=True)
    with pytest.raises(ValueError, match="complete fixed pilot"):
        runner.require_pilot_gate(records, ["a", "b"], pilot_only=False)
    for arm in runner.ARMS:
        for qid in ["a", "b"]:
            records[arm][qid] = {
                "question_id": qid,
                "sample_id": "conversation",
                "f1": 0.0,
                "ground_truth": "x",
                "predicted": "y",
                "judge_relevant": 1,
                "judge_complete": 0,
                "judge_accurate": 0,
                "answer_diagnostics": {"quality_review": {"status": "kept"}},
            }
    with pytest.raises(ValueError, match="passing pilot gate"):
        runner.require_pilot_gate(records, ["a", "b"], pilot_only=False)
    records["AR"]["a"]["f1"] = 1.0
    # Equal total passes with different per-question distributions is exactly tied.
    records["AR"]["a"]["judge_complete"] = 1
    records["AR"]["b"]["judge_relevant"] = 0
    report = runner.paired_report(records, ["a", "b"], samples=100)
    pair = report["comparisons"]["AR_vs_Full_VAR"]
    assert pair["delta_judge_dimensions_passed"] == 0 and pair["delta_judge"] == 0
    runner.require_pilot_gate(records, ["a", "b"], pilot_only=False)
    records["AR"]["a"]["judge_complete"] = 0
    with pytest.raises(ValueError, match="passing pilot gate"):
        runner.require_pilot_gate(records, ["a", "b"], pilot_only=False)
    del records["AR"]["b"]
    with pytest.raises(ValueError, match="complete fixed pilot"):
        runner.require_pilot_gate(records, ["a", "b"], pilot_only=False)
