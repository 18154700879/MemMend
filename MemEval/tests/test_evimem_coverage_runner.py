"""Coverage study integration: isolation, full arm coverage, accounting and resume."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion
from test_evimem_selected_runner import ROOT, _accept, _args, _bundle, _edit, _sha, runner

from agents_memory import evimem_validation_transport as transport
from agents_memory.checkpoint import content_hash
from agents_memory.evimem_coverage_revision import DEFAULT_ARMS, PLANNER_INSTRUCTIONS
from agents_memory.evimem_validation_analysis import _validate_manifest, analyze_run
from agents_memory.evimem_validation_data import write_bundle
from agents_memory.propmem_quality import RESTORE_VERIFY


def setup_bundle(tmp_path):
    config = json.loads((ROOT / "experiments/evimem_validation_gpt5_v1.json").read_text())
    config.update(study="coverage_revision_ablation_v1", arms=list(DEFAULT_ARMS), budgets=[3])
    protocol = tmp_path / "coverage.json"
    protocol.write_text(json.dumps(config))
    data = _bundle(tmp_path, protocol)
    manifest = json.loads((data / "manifest.json").read_text())
    rows = runner.read_jsonl(data / "inputs.jsonl")
    for row in rows:
        row["upstream"] = {}
    fresh = tmp_path / "fresh"
    write_bundle(fresh, rows, runner.read_jsonl(data / "targets.jsonl"), manifest)
    return protocol, fresh


def test_coverage_registration_and_fresh_input_enforcement(tmp_path, monkeypatch):
    protocol, data = setup_bundle(tmp_path)
    monkeypatch.setattr(
        transport, "make_client", lambda *a, **k: pytest.fail("offline plan used API")
    )
    args = _args(data, protocol)
    plan = runner.plan(args)
    assert plan["arms"] == list(DEFAULT_ARMS)
    assert plan["conservative_reader_call_upper_bound"] == 2 * (6 + 16)
    assert plan["judge_call_upper_bound"] == 16
    manifest, config, rows = runner.load_inputs(data, protocol)
    identity = runner.make_identity(manifest, config, rows, args)
    assert _validate_manifest({"identity": identity})["final_arm"] == "COVERAGE"
    args.arms = list(DEFAULT_ARMS[:-1])
    with pytest.raises(ValueError, match="all declared arms"):
        runner.make_identity(manifest, config, rows, args)
    args.arms, args.budgets = None, [1]
    with pytest.raises(ValueError, match="frozen budget three"):
        runner.make_identity(manifest, config, rows, args)
    rows[0]["upstream"] = {"SC": "Alpha", "PG": "None"}
    invalid = tmp_path / "invalid_frozen"
    write_bundle(invalid, rows, runner.read_jsonl(data / "targets.jsonl"), manifest)
    with pytest.raises(ValueError, match="freshly generated"):
        runner.load_inputs(invalid, protocol)


def test_generate_score_resume_and_shared_stage_costs(tmp_path, monkeypatch):
    protocol, data = setup_bundle(tmp_path)
    output = tmp_path / "evaluation"
    args = _args(data, protocol, output)
    requests, upstream_calls = [], []

    def upstream(system, question, *a, **k):
        upstream_calls.append(question)
        return {"SC": "Alpha", "PG": "None", "review_session_ids": list(system.raw_sessions)}

    def create(**request):
        requests.append(request)
        prompt = request["messages"][0]["content"]
        if "You are evaluating a memory retrieval system" in prompt:
            payload = {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "supported"}
        elif PLANNER_INSTRUCTIONS in prompt:
            payload = {"facets": [{"id": "F1", "requirement": "All books Alice wrote",
                "status": "supported", "evidence_ids": ["D1:1"], "summary": "Alpha and Beta"}]}
        elif RESTORE_VERIFY in prompt:
            payload = _accept()
        elif "frozen_PG_answer" in prompt:
            payload = {"answer": "Alpha, Beta", "reason": "Both are present"}
        else:
            source = json.loads(prompt.split("\n\nINPUT\n")[-1])
            current = source.get("current_answer", source.get("candidate", "Alpha"))
            payload = _edit()
            payload["edits"][0]["old"] = current
            if current == "None":
                payload["issue"] = "unsupported_abstention"
        return ChatCompletion.model_validate({
            "id": f"offline-{len(requests)}", "object": "chat.completion", "created": 1,
            "model": "gpt-5.2-2025-12-11",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30,
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        })

    client = SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(runner, "generate_upstream", upstream)
    original_open = Path.open

    def no_gold(path, *a, **k):
        if path.name == "targets.jsonl":
            pytest.fail("Inference opened scoring references")
        return original_open(path, *a, **k)

    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", no_gold)
        assert runner.generate(args)["status"] == "generated"
    assert len(upstream_calls) == 2
    assert all("PRIVATE_GOLD" not in json.dumps(request) for request in requests)
    rows = runner.read_jsonl(output / "results.jsonl")
    assert len(rows) == 16
    expected_calls = dict(zip(DEFAULT_ARMS, [0, 0, 3, 2, 3, 2, 2, 3]))
    for row in rows:
        assert row["reader_usage"]["calls"] == expected_calls[row["arm"]]
        assert row["reader_usage"]["usage_complete"]
        if row["arm"] not in {"SC", "PG"}:
            assert row["answer"] == "Alpha, Beta"
    # One AR and one plan are shared across component arms in each question.
    assert sum(PLANNER_INSTRUCTIONS in r["messages"][0]["content"] for r in requests) == 2
    for cid in {row["case_id"] for row in rows}:
        group = {row["arm"]: row for row in rows if row["case_id"] == cid}
        plans = [group[a]["diagnostics"]["stage_diagnostics"]["COVERAGE/PLAN"]
                 for a in ("COVERAGE", "COVERAGE_NO_SOURCE_TEXT", "COVERAGE_NO_AR")]
        assert len({content_hash(p) for p in plans}) == 1
    inference_count = len(requests)
    runner.generate(args)
    assert len(requests) == inference_count and len(upstream_calls) == 2
    runner.score(args)
    report = analyze_run(output, bootstrap_draws=51, seed=9)
    assert report["status"] == "complete"
    assert report["coverage"]["complete_rows"] == 16
    comparisons = report["by_budget"]["3"]["final_vs_baselines"]
    assert set(comparisons) == set(DEFAULT_ARMS) - {"COVERAGE"}
    assert all(r["candidate"] == "COVERAGE" for r in comparisons.values())
    total_count = len(requests)
    scores_sha = _sha(output / "scores.jsonl")
    runner.generate(args)
    runner.score(args)
    assert len(requests) == total_count
    assert _sha(output / "scores.jsonl") == scores_sha
