"""Offline scoring, cache, and counterfactual-cost tests for the mechanism runner."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory import evimem_validation_transport as transport
from agents_memory.checkpoint import content_hash
from agents_memory.evaluation import JUDGE_PROMPT

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "mechanism_runner_under_test", ROOT / "scripts/run_evimem_mechanisms.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judge_value():
    return {
        "metrics": {"f1": 1.0, "judge_accuracy": 1, "judge_relevance": 1,
                    "judge_completeness": 1},
        "reference_abstains": False, "explanation": "Supported by the reference.",
        "protocol": {"benchmark": "locomo", "judge_model": "gpt-5.2",
                     "reasoning_effort": "none", "max_output_tokens": 512},
    }


@pytest.fixture
def study(tmp_path, runner, monkeypatch):
    """Provide already-validated input fixtures; no live source directory is read."""
    directory, source_data, source_output = (
        tmp_path / "run", tmp_path / "data", tmp_path / "parent",
    )
    for path in (directory, source_data, source_output / "score_checkpoints"):
        path.mkdir(parents=True)
    requests, bound_stages = [], []
    failures = set()

    def create(**request):
        requests.append(copy.deepcopy(request))
        if any(marker in request["messages"][0]["content"] for marker in failures):
            raise TimeoutError("simulated Judge request failure")
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps({
                    "relevant": 1, "complete": 1, "accurate": 1,
                    "explanation": "Supported by the reference.",
                })), finish_reason="stop",
            )],
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def bound(base, output, identity_sha, cid, stage, model, effort, cap, **kwargs):
        assert base is client and Path(output) == directory
        assert model == "gpt-5.2" and effort == "none" and cap == 512
        assert kwargs["response_model"] == "gpt-5.2-2025-12-11"
        bound_stages.append((cid, stage))
        return client

    monkeypatch.setattr(transport, "make_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(transport, "bound_client", bound)
    monkeypatch.setattr(transport, "write_physical_usage", lambda *_: None)

    def prepare(*, answers=None, reference="Alpha", cases=("case_one",)):
        answers = answers or ["Alpha"] * len(runner.ARMS)
        assert len(answers) == len(runner.ARMS)
        inputs = {
            cid: {"case_id": cid, "question": "Which book did Alice write?"} for cid in cases
        }
        targets = {
            cid: {"case_id": cid, "reference": reference, "category": 1,
                  "native_id": "native_" + cid} for cid in cases
        }
        rows = [
            {"case_id": cid, "group_id": "group_" + cid, "arm": arm, "budget_calls": 3,
             "answer": answer, "answer_sha256": content_hash(answer), "status": "ok",
             "vcr_eligible": True}
            for cid in cases for arm, answer in zip(runner.ARMS, answers)
        ]
        runner.write_rows(source_data / "targets.jsonl", targets.values())
        runner.write_rows(source_output / "scores.jsonl", [])
        runner.write_rows(directory / "results.jsonl", rows)
        identity = {
            "source_data": str(source_data), "source_output": str(source_output),
            "source_identity_sha256": "parent_identity", "case_ids": list(cases),
            "protocol": {"judge_model": "gpt-5.2", "judge_max_output_tokens": 512,
                         "judge_response_model": "gpt-5.2-2025-12-11"},
        }
        manifest = {
            "identity": identity, "identity_sha256": content_hash(identity),
            "expected_result_rows": len(rows), "status": "generated",
            "results_sha256": runner.sha(directory / "results.jsonl"),
        }
        runner.save(directory / "manifest.json", manifest)
        config = {"workers": 3, "rpm": 100}
        monkeypatch.setattr(runner, "load_run", lambda _: (
            directory, config, runner.read(directory / "manifest.json"), inputs, {},
        ))

        def key(cid, answer):
            return content_hash([
                cid, inputs[cid]["question"], targets[cid], answer, "gpt-5.2", "locomo",
            ])

        def parent_cache(cid, answer):
            digest = key(cid, answer)
            value = judge_value()
            record = {
                "run_sha256": "parent_identity", "key": digest, "value": value,
                "value_sha256": content_hash(value),
            }
            path = source_output / "score_checkpoints" / f"{digest}.json"
            runner.save(path, record)
            frozen_rows = list(runner.read_rows(source_output / "scores.jsonl"))
            frozen_rows.append({
                "case_id": cid, "answer_sha256": content_hash(answer), **copy.deepcopy(value),
            })
            runner.write_rows(source_output / "scores.jsonl", frozen_rows)
            return path, record

        return SimpleNamespace(
            args=SimpleNamespace(directory=directory), directory=directory, rows=rows,
            source_data=source_data, source_output=source_output, inputs=inputs, targets=targets,
            key=key, parent_cache=parent_cache, requests=requests, bound_stages=bound_stages,
            failures=failures,
        )

    return prepare


def test_same_case_answer_is_judged_once_across_four_arms(runner, study):
    s = study()
    assert runner.score(s.args) == 0
    scores = list(runner.read_rows(s.directory / "scores.jsonl"))
    assert len(s.requests) == 1 and len(s.bound_stages) == 1
    assert len(scores) == 4 and [r["arm"] for r in scores] == runner.ARMS
    assert len({r["score_key"] for r in scores}) == 1
    manifest = runner.read(s.directory / "manifest.json")
    assert manifest["status"] == "judged" and manifest["unique_judgements"] == 1
    assert manifest["score_provenance_counts"] == {"new_judge_request": 1}
    assert runner.score(s.args) == 0
    assert len(s.requests) == 1  # Local checkpoint replay does not repeat judging.


def test_different_answers_and_cases_are_not_over_deduplicated(runner, study):
    s = study(answers=["Alpha", "Beta", "Alpha", "Beta"], cases=("case_a", "case_b"))
    assert runner.score(s.args) == 0
    scores = list(runner.read_rows(s.directory / "scores.jsonl"))
    assert len(s.requests) == 4 and len(scores) == 8
    assert len({row["score_key"] for row in scores}) == 4
    assert [(r["case_id"], r["arm"]) for r in scores] == [
        (r["case_id"], r["arm"]) for r in s.rows
    ]


def test_parent_same_answer_cache_is_reused_with_file_provenance(runner, study):
    s = study()
    path, _ = s.parent_cache("case_one", "Alpha")
    original_hash = runner.sha(path)
    assert runner.score(s.args) == 0
    assert not s.requests and not s.bound_stages
    scores = list(runner.read_rows(s.directory / "scores.jsonl"))
    expected = {"kind": "historical_same_answer", "source": str(path), "sha256": original_hash}
    assert all(r["score_provenance"] == expected for r in scores)
    assert runner.sha(path) == original_hash
    manifest = runner.read(s.directory / "manifest.json")
    assert manifest["score_provenance_counts"] == {"historical_same_answer": 1}


@pytest.mark.parametrize("field", ["run_sha256", "key", "value_sha256"])
def test_corrupt_parent_cache_is_rejected_without_a_fallback_judge(runner, study, field):
    s = study()
    path, record = s.parent_cache("case_one", "Alpha")
    record[field] = "incorrect"
    runner.save(path, record)
    with pytest.raises(RuntimeError, match="Incomplete scoring"):
        runner.score(s.args)
    assert not s.requests and not list((s.directory / "score_checkpoints").glob("*.json"))
    assert list(runner.read_rows(s.directory / "scores.jsonl")) == []
    manifest = runner.read(s.directory / "manifest.json")
    assert manifest["status"] == "partial" and manifest["completed_score_rows"] == 0
    assert manifest["scoring_errors"] == [
        {"score_key": s.key("case_one", "Alpha"), "error_type": "ValueError"},
    ]


@pytest.mark.parametrize("field", ["metrics", "reference_abstains", "explanation", "protocol"])
def test_self_consistent_parent_cache_cannot_change_frozen_score(runner, study, field):
    s = study()
    path, record = s.parent_cache("case_one", "Alpha")
    record["value"][field] = {
        "metrics": {"f1": 0, "judge_accuracy": 0, "judge_relevance": 0,
                    "judge_completeness": 0},
        "reference_abstains": True, "explanation": "Changed explanation",
        "protocol": {"benchmark": "changed"},
    }[field]
    record["value_sha256"] = content_hash(record["value"])
    runner.save(path, record)
    with pytest.raises(RuntimeError, match="Incomplete scoring"):
        runner.score(s.args)
    assert not s.requests
    assert list(runner.read_rows(s.directory / "scores.jsonl")) == []
    assert runner.read(s.directory / "manifest.json")["scoring_errors"][0]["error_type"] == (
        "ValueError"
    )


@pytest.mark.parametrize("field", ["metrics", "reference_abstains", "explanation", "protocol"])
def test_self_consistent_local_cache_cannot_change_frozen_score(runner, study, field):
    s = study()
    s.parent_cache("case_one", "Alpha")
    assert runner.score(s.args) == 0 and not s.requests
    path = s.directory / "score_checkpoints" / f"{s.key('case_one', 'Alpha')}.json"
    record = runner.read(path)
    record["value"][field] = {
        "metrics": {"f1": 0, "judge_accuracy": 0, "judge_relevance": 0,
                    "judge_completeness": 0},
        "reference_abstains": True, "explanation": "Changed explanation",
        "protocol": {"benchmark": "changed"},
    }[field]
    record["value_sha256"] = content_hash(record["value"])
    runner.save(path, record)
    with pytest.raises(RuntimeError, match="Incomplete scoring"):
        runner.score(s.args)
    assert not s.requests
    assert list(runner.read_rows(s.directory / "scores.jsonl")) == []
    assert runner.read(s.directory / "manifest.json")["status"] == "partial"


def test_frozen_score_without_source_checkpoint_is_not_rejudged(runner, study):
    s = study()
    path, _ = s.parent_cache("case_one", "Alpha")
    path.unlink()
    with pytest.raises(RuntimeError, match="Incomplete scoring"):
        runner.score(s.args)
    assert not s.requests and list(runner.read_rows(s.directory / "scores.jsonl")) == []


def test_orphan_parent_checkpoint_is_ignored_and_answer_is_judged(runner, study):
    s = study()
    path, record = s.parent_cache("case_one", "Alpha")
    record["value"]["metrics"]["judge_accuracy"] = 0
    record["value_sha256"] = content_hash(record["value"])
    runner.save(path, record)
    runner.write_rows(s.source_output / "scores.jsonl", [])
    assert runner.score(s.args) == 0 and len(s.requests) == 1
    scores = list(runner.read_rows(s.directory / "scores.jsonl"))
    assert all(row["metrics"]["judge_accuracy"] == 1 for row in scores)
    assert all(row["score_provenance"]["kind"] == "new_judge_request" for row in scores)


@pytest.mark.parametrize("reference", [2, 2.5])
def test_numeric_reference_becomes_text_without_changing_actual_judge_prompt(
    runner, study, reference,
):
    answer = str(reference)
    s = study(answers=[answer] * 4, reference=reference)
    original_hash = runner.sha(s.source_data / "targets.jsonl")
    assert runner.score(s.args) == 0
    assert len(s.requests) == 1
    expected = JUDGE_PROMPT.format(
        query=s.inputs["case_one"]["question"], expected=reference, retrieved=answer,
    )
    assert s.requests[0]["messages"] == [{"role": "user", "content": expected}]
    assert runner.sha(s.source_data / "targets.jsonl") == original_hash
    saved_reference = next(runner.read_rows(s.source_data / "targets.jsonl"))["reference"]
    assert type(saved_reference) is type(reference)


def test_numeric_parent_cache_key_uses_original_target_type(runner, study):
    s = study(answers=["2"] * 4, reference=2)
    path, _ = s.parent_cache("case_one", "2")
    assert runner.score(s.args) == 0 and not s.requests
    assert all(row["score_key"] == path.stem
               for row in runner.read_rows(s.directory / "scores.jsonl"))


def test_failed_judge_leaves_missing_rows_and_resume_only_scores_failed_answer(runner, study):
    s = study(answers=["Alpha", "FAILED_ANSWER", "Alpha", "FAILED_ANSWER"])
    s.failures.add("FAILED_ANSWER")
    with pytest.raises(RuntimeError, match="failed requests are not assigned zero"):
        runner.score(s.args)
    partial = list(runner.read_rows(s.directory / "scores.jsonl"))
    assert len(s.requests) == 2 and len(partial) == 2
    assert {r["arm"] for r in partial} == {"FULL", "VCR_DIRECT"}
    assert all(r["metrics"]["judge_accuracy"] == 1 for r in partial)
    failed_path = s.directory / "score_checkpoints" / f"{s.key('case_one', 'FAILED_ANSWER')}.json"
    assert not failed_path.exists()
    manifest = runner.read(s.directory / "manifest.json")
    assert manifest["status"] == "partial" and manifest["completed_score_rows"] == 2
    assert manifest["scoring_errors"][0]["error_type"] == "TimeoutError"
    s.failures.clear()
    assert runner.score(s.args) == 0
    assert len(s.requests) == 3
    final = list(runner.read_rows(s.directory / "scores.jsonl"))
    assert len(final) == 4 and [r["arm"] for r in final] == runner.ARMS
    assert runner.read(s.directory / "manifest.json")["scoring_errors"] == []


def test_modified_generated_answers_fail_before_judge(runner, study):
    s = study()
    rows = copy.deepcopy(s.rows)
    rows[0]["answer"] = "changed"
    runner.write_rows(s.directory / "results.jsonl", rows)
    with pytest.raises(ValueError, match="Generated answers changed"):
        runner.score(s.args)
    assert not s.requests


def usage(calls=3, input_tokens=1000, output_tokens=100, reasoning_tokens=10,
          elapsed_seconds=20.0, usage_complete=True):
    return {
        "calls": calls, "input_tokens": input_tokens, "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens, "elapsed_seconds": elapsed_seconds,
        "usage_complete": usage_complete,
    }


def test_direct_and_generic_counterfactual_costs_replace_only_original_verifier(runner):
    original = usage()
    removed = usage(1, 300, 20, 4, 5.0)
    added = usage(1, 250, 10, 2, 3.0)
    before = copy.deepcopy((original, removed, added))
    assert runner.replace_usage(original, removed) == usage(2, 700, 80, 6, 15.0)
    assert runner.replace_usage(original, removed, added) == usage(3, 950, 90, 8, 18.0)
    assert (original, removed, added) == before
    zero = usage(0, 0, 0, 0, 0.0)
    assert runner.replace_usage(original, zero) == original


@pytest.mark.parametrize("unknown", ["original", "removed", "added"])
def test_missing_cost_information_remains_unknown(runner, unknown):
    costs = {"original": usage(), "removed": usage(1, 300, 20, 4, 5.0),
             "added": usage(1, 250, 10, 2, 3.0)}
    costs[unknown]["usage_complete"] = False
    result = runner.replace_usage(costs["original"], costs["removed"], costs["added"])
    assert result["usage_complete"] is False
    assert result["calls"] == 3 and result["input_tokens"] == 950


@pytest.mark.parametrize("field", ["calls", "input_tokens", "output_tokens", "reasoning_tokens",
                                   "elapsed_seconds"])
def test_impossible_cost_subtraction_fails(runner, field):
    original, removed = usage(), usage(0, 0, 0, 0, 0.0)
    removed[field] = original[field] + 1
    with pytest.raises(ValueError, match="subtraction became negative"):
        runner.replace_usage(original, removed)
