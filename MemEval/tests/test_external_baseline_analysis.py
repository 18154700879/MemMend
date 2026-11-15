"""Offline report tests: weighting, incomplete coverage, and score identity."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory.checkpoint import content_hash

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("native", "source_reader", "source_evimem", "source_ungated")
CASE_GROUPS = {"a1": "conversation-a", "a2": "conversation-a",
               "a3": "conversation-a", "b1": "conversation-b"}


@pytest.fixture(scope="module")
def analysis():
    path = ROOT / "scripts" / "analyze_external_baselines_20261114.py"
    spec = importlib.util.spec_from_file_location("external_baseline_analysis_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path, value, *, sealed=False):
    payload = copy.deepcopy(value)
    if sealed:
        payload["record_sha256"] = content_hash(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n")


def write_scores(run, rows):
    (run / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def metrics(value):
    return {"f1": float(value), "judge_accuracy": value, "judge_relevance": value,
            "judge_completeness": value, "judge_mean": float(value)}


def scored_answer(value):
    return {
        "metrics": {key: item for key, item in metrics(value).items() if key != "judge_mean"},
        "reference_abstains": False,
        "explanation": "Offline scoring fixture",
        "protocol": {
            "benchmark": "locomo", "rubric": "locomo_three_dimensional",
            "f1_definition": "evaluation.compute_f1 word-set F1",
            "prompt_source": "evaluation.JUDGE_PROMPT",
            "judge_model": "gpt-5.2", "reasoning_effort": "none",
            "max_output_tokens": 512, "judge_called": True,
            "output_rule": "strict JSON with three binary dimensions",
            "empty_reference_rule": "evaluation._is_refusal shortcut",
        },
    }


def build_run(tmp_path, *, sealed=False):
    run = tmp_path / "run"
    run.mkdir()
    protocol = {
        "schema_version": 1,
        "systems": ["mem0"], "arms": list(ARMS),
        "case_manifest": [{"case_id": cid, "conversation_id": group}
                          for cid, group in CASE_GROUPS.items()],
        "reader_model": "gpt-5.6-sol", "reader_response_model": "gpt-5.6-sol-2026-07-09",
        "reasoning_effort": "low", "max_output_tokens": 2400,
        "judge_model": "gpt-5.2", "judge_response_model": "gpt-5.2-2025-12-11",
        "judge_reasoning_effort": "none", "judge_max_output_tokens": 512,
    }
    write_json(run / "protocol.json", protocol, sealed=sealed)
    cases, rows = {}, []
    for cid, group in CASE_GROUPS.items():
        case = {"case_id": cid, "system": "mem0", "conversation_id": group,
                "question": f"Offline question {cid}?", "answers": {}}
        for arm in ARMS:
            value = int(cid.startswith("a"))
            if arm == "native":
                value = 1 - value
            elif arm == "source_evimem":
                value = 1
            answer = f"{arm} answer for {cid}"
            case["answers"][arm] = {"answer": answer, "generation": {"status": "complete"}}
            rows.append({"system": "mem0", "case_id": cid, "arm": arm, "answer": answer,
                         "answer_sha256": content_hash(answer), "score": scored_answer(value),
                         "provenance": {"kind": "offline_fixture"}})
        cases[cid] = case
        write_json(run / "cases" / "mem0" / f"{cid}.json", case, sealed=sealed)
    write_scores(run, rows)
    return run, protocol, cases, rows


def report(analysis, run):
    return analysis.analyze_run(run, bootstrap_draws=1024, seed=71)


@pytest.mark.parametrize("sealed", [False, True])
def test_report_uses_conversation_macro_f1_and_question_mean_judge(tmp_path, analysis, sealed):
    run, _, _, _ = build_run(tmp_path, sealed=sealed)
    system = report(analysis, run)["systems"]["mem0"]
    arm = system["arms"]["source_reader"]
    assert (arm["expected_cases"], arm["generated_cases"], arm["scored_cases"]) == (4, 4, 4)
    assert arm["metrics"]["f1"]["value_percent"] == pytest.approx(50)
    assert arm["metrics"]["judge_mean"]["value_percent"] == pytest.approx(75)
    assert arm["metrics"]["judge_accuracy"]["value_percent"] == pytest.approx(75)
    contrast = system["contrasts"]["source_evimem__minus__source_reader"]
    assert (contrast["n_pairs"], contrast["n_conversations"]) == (4, 2)
    assert contrast["metrics"]["f1"]["delta_pp"] == pytest.approx(50)
    assert contrast["metrics"]["judge_mean"]["delta_pp"] == pytest.approx(25)


def test_paired_metrics_resample_whole_conversations_with_correct_estimands(analysis):
    left, right = {}, {}
    for cid, group in CASE_GROUPS.items():
        left[cid] = {"conversation_id": group, "metrics": metrics(int(cid.startswith("b")))}
        right[cid] = {"conversation_id": group, "metrics": metrics(int(cid.startswith("a")))}
    value = analysis.paired_metrics(left, right, draws=1024, seed=71)
    assert (value["n_pairs"], value["n_conversations"]) == (4, 2)
    assert value["metrics"]["f1"]["delta_pp"] == pytest.approx(0)
    assert value["metrics"]["judge_mean"]["delta_pp"] == pytest.approx(50)
    # With two homogeneous, opposite groups, whole-group draws include both
    # all-positive and all-negative samples. Question resampling would narrow
    # the lower tail because the positive group contains three questions.
    for name in ("f1", "judge_mean"):
        assert value["metrics"][name]["ci95_pp"] == pytest.approx([-100, 100])
    assert value == analysis.paired_metrics(left, right, draws=1024, seed=71)


def test_one_conversation_has_no_bootstrap_interval(analysis):
    left = {"one": {"conversation_id": "only", "metrics": metrics(0)}}
    right = {"one": {"conversation_id": "only", "metrics": metrics(1)}}
    value = analysis.paired_metrics(left, right, draws=128, seed=71)
    assert value["n_conversations"] == value["n_pairs"] == 1
    assert value["metrics"]["f1"]["delta_pp"] == pytest.approx(100)
    assert value["metrics"]["f1"]["ci95_pp"] is None
    assert value["metrics"]["judge_mean"]["ci95_pp"] is None


def test_missing_generation_and_scores_are_not_zero_scores(tmp_path, analysis):
    run, _, cases, rows = build_run(tmp_path)
    del cases["a1"]["answers"]["source_evimem"]
    write_json(run / "cases" / "mem0" / "a1.json", cases["a1"])
    rows = [row for row in rows if not (
        row["arm"] == "source_evimem" and row["case_id"] in {"a1", "a2"})]
    write_scores(run, rows)
    value = report(analysis, run)["systems"]["mem0"]
    arm = value["arms"]["source_evimem"]
    assert (arm["expected_cases"], arm["generated_cases"], arm["scored_cases"]) == (4, 3, 2)
    assert "a1" in arm["missing_generation"]
    assert "a2" in arm["missing_scores"]
    assert arm["metrics"]["f1"]["value_percent"] == pytest.approx(100)
    assert arm["metrics"]["judge_mean"]["value_percent"] == pytest.approx(100)
    assert value["contrasts"]["source_evimem__minus__source_reader"]["n_pairs"] == 2


def test_identical_score_duplicates_are_deduplicated(tmp_path, analysis):
    run, _, _, rows = build_run(tmp_path)
    write_scores(run, [*rows, copy.deepcopy(rows[0])])
    arm = report(analysis, run)["systems"]["mem0"]["arms"]["native"]
    assert arm["scored_cases"] == 4
    assert arm["metrics"]["judge_mean"]["value_percent"] == pytest.approx(25)


def test_conflicting_score_duplicates_are_rejected(tmp_path, analysis):
    run, _, _, rows = build_run(tmp_path)
    conflicting = copy.deepcopy(rows[0])
    conflicting["score"]["metrics"]["f1"] = 0.5
    write_scores(run, [*rows, conflicting])
    with pytest.raises(ValueError):
        report(analysis, run)


def test_valid_old_answer_score_is_stale_and_excluded(tmp_path, analysis):
    run, _, cases, _ = build_run(tmp_path)
    cases["a1"]["answers"]["source_reader"]["answer"] = "A newly generated different answer"
    write_json(run / "cases" / "mem0" / "a1.json", cases["a1"])
    arm = report(analysis, run)["systems"]["mem0"]["arms"]["source_reader"]
    assert arm["generated_cases"] == 4 and arm["scored_cases"] == 3
    assert "a1" in arm["missing_scores"]


def test_corrupt_score_answer_hash_is_rejected(tmp_path, analysis):
    run, _, _, rows = build_run(tmp_path)
    rows[0]["answer_sha256"] = "0" * 64
    write_scores(run, rows)
    with pytest.raises(ValueError):
        report(analysis, run)


@pytest.mark.parametrize("field", ["system", "case_id", "conversation_id"])
def test_case_scope_identity_must_match_path_and_manifest(tmp_path, analysis, field):
    run, _, cases, _ = build_run(tmp_path)
    cases["a1"][field] = "unexpected-scope"
    write_json(run / "cases" / "mem0" / "a1.json", cases["a1"])
    with pytest.raises(ValueError):
        report(analysis, run)


@pytest.mark.parametrize("target", ["protocol.json", "cases/mem0/a1.json"])
def test_existing_record_seals_are_validated(tmp_path, analysis, target):
    run, _, _, _ = build_run(tmp_path, sealed=True)
    path = run / target
    value = json.loads(path.read_text())
    value["tampered_field"] = True
    write_json(path, value)
    with pytest.raises(ValueError):
        report(analysis, run)


def test_cost_report_matches_shared_transport_and_retains_invalidated_costs(
    tmp_path, analysis, monkeypatch,
):
    from agents_memory import external_baseline_transport as transport

    response = {
        "id": "offline", "object": "chat.completion", "created": 1,
        "model": "gpt-5.6-sol-2026-07-09",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "offline answer"}}],
        "usage": {"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20,
                  "completion_tokens_details": {"reasoning_tokens": 1}},
    }
    client = SimpleNamespace(max_retries=0, chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kwargs: copy.deepcopy(response))))
    monkeypatch.setattr(transport, "make_client", lambda *args, **kwargs: client)
    gateway = transport.SharedGateway(tmp_path / "transport", {})
    monkeypatch.setattr(gateway.pacer, "wait", lambda: None)
    scoped = gateway.scoped("mem0", "conversation-a")
    for _ in range(2):
        scoped.complete([{"role": "user", "content": "offline"}],
                        stage="mem0/ingestion", request_id="one", max_output_tokens=8192)
    scoped.invalidate(["one"])
    scoped.complete([{"role": "user", "content": "offline"}],
                    stage="mem0/ingestion", request_id="one", max_output_tokens=8192)
    expected = gateway.usage_summary()
    costs = analysis.transport_costs(tmp_path / "transport")
    for kind in ("physical", "logical_invocations", "logical_unique_successes",
                 "logical_invalidated_successes"):
        for key in ("calls", "input_tokens", "output_tokens", "reasoning_tokens"):
            assert costs[kind][key] == expected[kind][key]
    assert costs["cache_hits"] == expected["cache_hits"] == 1
    assert costs["by_phase"]["ingestion"]["physical"]["calls"] == 2


def test_cli_exports_readable_report_and_keeps_historical_protocol_separate(tmp_path, analysis):
    run, _, _, _ = build_run(tmp_path)
    assert analysis.main([str(run), "--bootstrap-draws", "128"]) == 0
    saved = json.loads((run / "analysis" / "summary.json").read_text())
    markdown = (run / "analysis" / "SUMMARY.md").read_text()
    assert saved["status"] == "complete"
    assert "source_evimem" in markdown and "New transport cost records are unavailable" in markdown
    historical = saved["historical_evimem_reference"]
    assert historical["included_in_matched_contrasts"] is False
    assert historical["n_questions"] == 1986
    assert historical["metrics_percent"]["f1"] == pytest.approx(67.17056887148904)
    frozen = saved["frozen_propmem_ingestion"]
    assert frozen["extraction_cached_calls"] == 272
    assert frozen["historical_physical_attempts"] is None
