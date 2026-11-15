"""Offline end-to-end tests: gold isolation, resumability, scoring and budgets."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory import evimem_validation_transport as transport
from agents_memory.evimem_validation_analysis import analyze_run
from agents_memory.evimem_validation_data import file_sha, write_bundle

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "validation_runner", ROOT / "scripts/run_evimem_validation.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def bundle(tmp_path, *, upstream=False):
    protocol_path = ROOT / "experiments/evimem_validation_gpt5_v1.json"
    inputs, targets = [], []
    for index in range(2):
        inputs.append(
            {
                "case_id": f"case_{index}",
                "group_id": f"group_{index}",
                "question": "Where does Maya live?",
                "question_date": "2026-01-01",
                "conversation": {
                    "speaker_a": "Maya",
                    "speaker_b": "Max",
                    "session_1": [
                        {"speaker": "Maya", "text": "I live in Paris.", "dia_id": "D1:1"}
                    ],
                    "session_1_date_time": "2025-12-01",
                },
                "upstream": {"SC": "Paris", "PG": "Paris"} if upstream else {},
            }
        )
        targets.append(
            {
                "case_id": f"case_{index}",
                "reference": "PRIVATE_GOLD Paris",
                "category": 1,
                "native_id": f"native-{index}",
            }
        )
    manifest = {
        "mode": "raw-locomo",
        "input_count": 2,
        "group_count": 2,
        "protocol_sha256": file_sha(protocol_path),
        "freshness": "development",
        "freshness_gate_passed": False,
        "frozen_upstream": None,
    }
    path = tmp_path / "data"
    write_bundle(path, inputs, targets, manifest)
    return path, protocol_path


def args_for(data, protocol, output=None):
    return SimpleNamespace(
        data=data,
        protocol=protocol,
        output=output,
        limit=None,
        budgets=[1, 3, 7],
        arms=None,
        workers=1,
        rpm=60,
        require_fresh=False,
    )


def client_spy():
    calls = []

    def create(**request):
        calls.append(request)
        prompt = request["messages"][0]["content"]
        if "You are evaluating a memory retrieval system" in prompt:
            payload = {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "supported"}
        elif "Critique the current answer against" in prompt:
            payload = {"critique": "The current answer is supported."}
        else:
            payload = {
                "answer": "Paris",
                "decision": "KEEP",
                "action": "KEEP",
                "reason": "supported",
                "source_ids": [],
            }
        return ChatCompletion.model_validate(
            {
                "id": f"offline-{len(calls)}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.2-2025-12-11",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(payload)},
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }
        )

    client = SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return client, calls


def test_plan_and_generation_never_open_targets(tmp_path, monkeypatch):
    data, protocol = bundle(tmp_path)
    client, calls = client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    original_open = Path.open

    def no_gold(path, *a, **k):
        if path.name == "targets.jsonl":
            pytest.fail("Generation opened scoring labels")
        return original_open(path, *a, **k)

    monkeypatch.setattr(Path, "open", no_gold)
    args = args_for(data, protocol, tmp_path / "run")
    args.output = None
    report = runner.plan(args)
    assert report["status"] == "plan_only_no_api_calls" and not calls
    args.output = tmp_path / "run"
    result = runner.generate(args)
    assert result["status"] == "generated"
    assert all("PRIVATE_GOLD" not in json.dumps(request) for request in calls)
    assert all(request["reasoning_effort"] == "none" for request in calls)
    assert all("temperature" not in request and "max_tokens" not in request for request in calls)


def test_full_campaign_resume_score_and_analysis(tmp_path, monkeypatch):
    data, protocol = bundle(tmp_path)
    client, calls = client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    args = args_for(data, protocol, tmp_path / "run")
    runner.generate(args)
    generated_call_count = len(calls)
    runner.generate(args)
    assert len(calls) == generated_call_count
    rows = runner.read_jsonl(args.output / "results.jsonl")
    assert len(rows) == 2 * 8 * 3
    for row in rows:
        assert row["reader_usage"]["calls"] <= row["budget_calls"]
        if row["arm"] in {"SC", "PG"}:
            assert row["reader_usage"]["calls"] == 0
        assert row["upstream_usage"]["usage_complete"]
    runner.score(args)
    judged_call_count = len(calls)
    runner.score(args)
    assert len(calls) == judged_call_count
    assert judged_call_count - generated_call_count == 2  # one identical answer per case
    report = analyze_run(args.output, bootstrap_draws=20)
    assert report["status"] == "complete"
    assert report["coverage"]["complete_rows"] == 48


def test_unique_answer_scores_run_in_parallel_and_replay_in_result_order(
    tmp_path, monkeypatch, capsys
):
    data, protocol = bundle(tmp_path)
    client, calls = client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    args = args_for(data, protocol, tmp_path / "run")
    args.budgets = [1, 3]
    runner.generate(args)
    generated_calls = len(calls)
    physical_before = json.loads((args.output / "physical_usage.json").read_text())
    original_create = client.chat.completions.create
    both_judges_started = threading.Barrier(2, timeout=5)

    def concurrent_create(**request):
        if "You are evaluating a memory retrieval system" in request["messages"][0]["content"]:
            both_judges_started.wait()
        return original_create(**request)

    client.chat.completions.create = concurrent_create
    args.workers = 2
    capsys.readouterr()
    manifest = runner.score(args)
    progress = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert progress[-1] == {
        "completed_unique_scores": 2,
        "total_unique_scores": 2,
        "failed_unique_scores": 0,
    }
    assert all(set(row) == set(progress[-1]) for row in progress)
    assert not both_judges_started.broken
    assert len(calls) - generated_calls == 2
    results = runner.read_jsonl(args.output / "results.jsonl")
    scores = runner.read_jsonl(args.output / "scores.jsonl")
    assert [(r["case_id"], r["arm"], r["budget_calls"]) for r in scores] == [
        (r["case_id"], r["arm"], r["budget_calls"]) for r in results
    ]
    assert len(scores) == 2 * 8 * 2
    assert file_sha(args.output / "scores.jsonl") == manifest["scores_sha256"]
    checkpoints = list((args.output / "score_checkpoints").glob("*.json"))
    assert len(checkpoints) == 2
    for path in checkpoints:
        saved = json.loads(path.read_text())
        assert saved["value_sha256"] == runner.content_hash(saved["value"])
        assert saved["run_sha256"] == manifest["identity_sha256"]
    physical_after = json.loads((args.output / "physical_usage.json").read_text())
    assert physical_after["calls"] == physical_before["calls"] + 2
    scores_sha = file_sha(args.output / "scores.jsonl")
    physical_sha = file_sha(args.output / "physical_usage.json")
    runner.score(args)
    assert len(calls) - generated_calls == 2
    assert file_sha(args.output / "scores.jsonl") == scores_sha
    assert file_sha(args.output / "physical_usage.json") == physical_sha


def test_parallel_score_failure_is_shared_and_resume_only_retries_failed_answer(
    tmp_path, monkeypatch
):
    data, protocol = bundle(tmp_path)
    client, _ = client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    args = args_for(data, protocol, tmp_path / "run")
    args.budgets = [1]
    runner.generate(args)
    original_create = client.chat.completions.create
    judge_attempts = []
    attempt_lock = threading.Lock()

    def fail_first_judge(**request):
        if "You are evaluating a memory retrieval system" in request["messages"][0]["content"]:
            with attempt_lock:
                judge_attempts.append(request)
                first = len(judge_attempts) == 1
            if first:
                raise TimeoutError("synthetic offline Judge failure")
        return original_create(**request)

    client.chat.completions.create = fail_first_judge
    args.workers = 2
    with pytest.raises(RuntimeError, match="Scoring incomplete"):
        runner.score(args)
    partial = json.loads((args.output / "manifest.json").read_text())
    assert partial["status"] == "partial"
    assert partial["completed_score_rows"] == 8
    assert len(partial["scoring_errors"]) == 8
    assert len({row["case_id"] for row in partial["scoring_errors"]}) == 1
    assert len(list((args.output / "score_checkpoints").glob("*.json"))) == 1
    traces = [
        json.loads(path.read_text()) for path in (args.output / "physical_traces").rglob("*.json")
    ]
    judge_traces = [r for r in traces if r["metadata"]["stage"].startswith("JUDGE/")]
    assert sorted(r["status"] for r in judge_traces) == ["complete", "error"]
    assert len(judge_attempts) == 2

    resumed = runner.score(args)
    assert resumed["status"] == "judged"
    assert len(judge_attempts) == 3
    assert len(list((args.output / "score_checkpoints").glob("*.json"))) == 2
    assert len(runner.read_jsonl(args.output / "scores.jsonl")) == 16
    assert json.loads((args.output / "physical_usage.json").read_text())["failed_calls"] == 1
    scores_sha = file_sha(args.output / "scores.jsonl")
    runner.score(args)
    assert len(judge_attempts) == 3
    assert file_sha(args.output / "scores.jsonl") == scores_sha


def test_stage_cache_binds_inputs_and_rejects_tampering(tmp_path):
    store = runner.checked_stage(tmp_path, "run", "case")
    value = {"answer": "Paris", "diagnostics": {"status": "complete"}}
    assert store("VAR", {"candidate": "Paris"}, lambda: value) == value
    with pytest.raises(ValueError, match="mismatch"):
        store("VAR", {"candidate": "Berlin"}, lambda: value)
    path = next(tmp_path.glob("*.json"))
    saved = json.loads(path.read_text())
    saved["value"]["answer"] = "Tampered"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="mismatch"):
        store("VAR", {"candidate": "Paris"}, lambda: value)


def test_request_error_is_not_finalized_as_keep(tmp_path):
    store = runner.checked_stage(tmp_path, "run", "case")
    value = {"answer": "Paris", "diagnostics": {"status": "request_error"}}
    assert store("VAR", {}, lambda: value) == value
    assert not list(tmp_path.glob("*.json"))


def test_fresh_gate_and_wrong_upstream_model_fail_before_api(tmp_path, monkeypatch):
    data, protocol = bundle(tmp_path)
    monkeypatch.setattr(
        transport, "make_client", lambda *a, **k: pytest.fail("No API client allowed")
    )
    args = args_for(data, protocol, tmp_path / "run")
    args.require_fresh = True
    with pytest.raises(ValueError, match="first-use"):
        runner.generate(args)
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["frozen_upstream"] = {"model": "gpt-4.1-mini"}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Reader differs"):
        runner.load_inputs(data, protocol)


def test_rebind_preserves_original_and_clears_freshness_declaration(tmp_path):
    data, protocol = bundle(tmp_path)
    original_hash = file_sha(data / "manifest.json")
    changed = json.loads(protocol.read_text())
    changed["reader_model"] = "gpt-5.6-sol"
    alternate = tmp_path / "alternate.json"
    alternate.write_text(json.dumps(changed))
    args = args_for(data, alternate, tmp_path / "rebound")
    runner.rebind(args)
    assert file_sha(data / "manifest.json") == original_hash
    manifest, _, rows = runner.load_inputs(args.output, alternate)
    assert len(rows) == 2 and manifest["freshness_gate_passed"] is False


def test_score_rejects_modified_generated_answers(tmp_path, monkeypatch):
    data, protocol = bundle(tmp_path)
    client, _ = client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    args = args_for(data, protocol, tmp_path / "run")
    args.budgets = [1]
    runner.generate(args)
    path = args.output / "results.jsonl"
    records = runner.read_jsonl(path)
    records[0]["answer"] = "Tampered"
    runner.write_jsonl(path, records)
    with pytest.raises(ValueError, match="results changed"):
        runner.score(args)


def test_resumed_stage_without_cost_ledger_is_marked_unknown(tmp_path, monkeypatch):
    data, protocol = bundle(tmp_path)
    client, calls = client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    args = args_for(data, protocol, tmp_path / "run")
    args.budgets = [1]
    runner.generate(args)
    call_count = len(calls)
    (args.output / "logical_traces").rename(args.output / "archived_logical_traces")
    runner.generate(args)
    assert len(calls) == call_count
    rows = runner.read_jsonl(args.output / "results.jsonl")
    charged = [row for row in rows if row["reader_usage"]["calls"] > 0]
    assert charged and all(not row["reader_usage"]["usage_complete"] for row in charged)
