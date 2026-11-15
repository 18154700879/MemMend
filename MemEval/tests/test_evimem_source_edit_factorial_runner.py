"""Source/edit factorial registration, frozen runtime, isolation and recovery."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion
from test_evimem_coverage_runner import setup_bundle
from test_evimem_selected_runner import ROOT, _accept, _args, _sha, runner

from agents_memory import evimem_validation_transport as transport
from agents_memory.checkpoint import content_hash
from agents_memory.evimem_source_edit_factorial import DEFAULT_ARMS, policy_manifest
from agents_memory.evimem_validation_analysis import _validate_manifest, analyze_run
from agents_memory.evimem_validation_data import write_bundle
from agents_memory.propmem_quality import RESTORE_VERIFY


def factorial_bundle(tmp_path):
    protocol, data = setup_bundle(tmp_path)
    design = tmp_path / "design.json"
    design.write_text(json.dumps({"study": "source_edit_factorial_v1", "frozen": True}))
    config = json.loads(protocol.read_text())
    config.update(
        study="source_edit_factorial_v1",
        arms=list(DEFAULT_ARMS),
        reader_model="gpt-5.6-sol",
        reader_response_model="gpt-5.6-sol-2026-07-09",
        reasoning_effort="low",
        max_output_tokens=2400,
        judge_reasoning_effort="none",
        judge_response_model="gpt-5.2-2025-12-11",
        source_edit_factorial={
            "design_record": str(design),
            "design_record_sha256": _sha(design),
        },
    )
    protocol.write_text(json.dumps(config))
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["protocol_sha256"] = _sha(protocol)
    path.write_text(json.dumps(manifest))
    return protocol, data


def test_factorial_plan_registers_six_arms_and_enforces_fresh_budget_three(tmp_path, monkeypatch):
    protocol, data = factorial_bundle(tmp_path)
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: pytest.fail("plan used API"))
    args = _args(data, protocol)
    plan = runner.plan(args)
    assert plan["arms"] == list(DEFAULT_ARMS)
    assert plan["reader_call_bound_without_sharing_per_case_by_budget"] == {"3": 12}
    assert plan["conservative_reader_call_upper_bound"] == 36
    assert plan["judge_call_upper_bound"] == 12
    assert plan["reader_response_model"] == "gpt-5.6-sol-2026-07-09"
    manifest, config, rows = runner.load_inputs(data, protocol)
    identity = runner.make_identity(manifest, config, rows, args)
    assert content_hash(identity["method"]) == content_hash(policy_manifest())
    assert "src/agents_memory/evimem_source_edit_factorial.py" in identity["code_sha256"]
    assert identity["freshness"] == "development" and not identity["freshness_gate_passed"]
    assert _validate_manifest({"identity": identity})["final_arm"] == "SOURCE_PATCH"
    parsed = runner.parser().parse_args([
        "plan", "--data", str(data), "--arms", *DEFAULT_ARMS,
    ])
    assert parsed.arms == list(DEFAULT_ARMS)
    args.arms = list(DEFAULT_ARMS[:-1])
    with pytest.raises(ValueError, match="all declared arms"):
        runner.make_identity(manifest, config, rows, args)
    args.arms, args.budgets = None, [1]
    with pytest.raises(ValueError, match="frozen budget three"):
        runner.make_identity(manifest, config, rows, args)
    with pytest.raises(ValueError, match="all six arms and budget three"):
        runner.registered_arms({**config, "arms": list(DEFAULT_ARMS[:-1])})
    with pytest.raises(ValueError, match="all six arms and budget three"):
        runner.registered_arms({**config, "budgets": [1]})
    with pytest.raises(ValueError, match="frozen budget three"):
        _validate_manifest({"identity": {**identity, "budgets": [1]}})
    rows[0]["upstream"] = {"SC": "Alpha", "PG": "None"}
    frozen = tmp_path / "invalid_frozen"
    write_bundle(frozen, rows, runner.read_jsonl(data / "targets.jsonl"), manifest)
    with pytest.raises(ValueError, match="freshly generated"):
        runner.load_inputs(frozen, protocol)


def test_factorial_generation_scoring_and_transient_failure_resume(tmp_path, monkeypatch):
    protocol, data = factorial_bundle(tmp_path)
    args = _args(data, protocol, tmp_path / "evaluation")
    args.rpm, args.workers = 100, 4
    requests, client_settings, upstream_calls = [], [], []
    fail_once = {"remaining": True}

    def upstream(system, question, *a, **k):
        upstream_calls.append(question)
        return {"SC": "Alpha", "PG": "None", "review_session_ids": list(system.raw_sessions)}

    def create(**request):
        requests.append(request)
        prompt = request["messages"][0]["content"]
        if "You are evaluating a memory retrieval system" in prompt:
            payload = {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "supported"}
            snapshot = "gpt-5.2-2025-12-11"
        else:
            if fail_once["remaining"]:
                fail_once["remaining"] = False
                raise TimeoutError("offline transient failure")
            snapshot = "gpt-5.6-sol-2026-07-09"
            payload = _accept() if RESTORE_VERIFY in prompt else {
                "decision": "KEEP", "reason": "The candidate remains supported.",
            }
        return ChatCompletion.model_validate({
            "id": f"offline-{len(requests)}", "object": "chat.completion", "created": 1,
            "model": snapshot,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30,
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        })

    client = SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )

    def make_client(role, model, **settings):
        client_settings.append((role, model, settings))
        return client

    monkeypatch.setattr(transport, "make_client", make_client)
    monkeypatch.setattr(runner, "generate_upstream", upstream)
    original_open = Path.open

    def no_gold(path, *a, **k):
        if path.name == "targets.jsonl":
            pytest.fail("Factorial inference opened scoring references")
        return original_open(path, *a, **k)

    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", no_gold)
        with pytest.raises(RuntimeError, match="incomplete"):
            runner.generate(args)
        assert runner.generate(args)["status"] == "generated"
    assert len(upstream_calls) == 2
    assert all("PRIVATE_GOLD" not in json.dumps(request) for request in requests)
    rows = runner.read_jsonl(args.output / "results.jsonl")
    assert len(rows) == 12 and {row["arm"] for row in rows} == set(DEFAULT_ARMS)
    assert all(row["reader_usage"]["calls"] <= 3 for row in rows)
    assert all(row["reader_usage"]["usage_complete"] for row in rows)
    for cid in {row["case_id"] for row in rows}:
        group = [row for row in rows if row["case_id"] == cid and row["arm"] not in {"SC", "PG"}]
        assert len({row["stages"][0] for row in group}) == 1
    reader_requests = len(requests)
    assert runner.generate(args)["status"] == "generated"
    assert len(requests) == reader_requests and len(upstream_calls) == 2
    assert runner.score(args)["status"] == "judged"
    report = analyze_run(args.output, bootstrap_draws=51, seed=9)
    assert report["status"] == "complete" and report["coverage"]["complete_rows"] == 12
    comparisons = report["by_budget"]["3"]["final_vs_baselines"]
    assert set(comparisons) == set(DEFAULT_ARMS) - {"SOURCE_PATCH"}
    assert all(value["candidate"] == "SOURCE_PATCH" for value in comparisons.values())
    physical = json.loads((args.output / "physical_usage.json").read_text())
    assert physical["failed_calls"] == 1
    assert set(physical["observed_response_models"]) == {
        "gpt-5.6-sol-2026-07-09", "gpt-5.2-2025-12-11",
    }
    assert all(settings[2] == {"requests_per_minute": 100} for settings in client_settings)
    for request in requests:
        reader = request["model"] == "gpt-5.6-sol"
        assert request["reasoning_effort"] == ("low" if reader else "none")
        assert request["max_completion_tokens"] == (2400 if reader else 512)
    scored_calls, score_sha = len(requests), _sha(args.output / "scores.jsonl")
    runner.score(args)
    assert len(requests) == scored_calls and _sha(args.output / "scores.jsonl") == score_sha
    identity = json.loads((args.output / "manifest.json").read_text())["identity"]
    assert identity["protocol"]["study"] == "source_edit_factorial_v1"
    assert content_hash(identity["method"]) == content_hash(policy_manifest())
    assert content_hash(identity) == json.loads(
        (args.output / "manifest.json").read_text(),
    )["identity_sha256"]


def test_factorial_campaign_freezes_design_protocol_and_runtime(tmp_path, monkeypatch):
    protocol, data = factorial_bundle(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "factorial_selected_campaign", ROOT / "scripts/evimem_selected_campaign.py",
    )
    assert spec is not None and spec.loader is not None
    campaign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    directory = tmp_path / "campaign"
    args = SimpleNamespace(
        directory=directory, data=data, protocol=protocol,
        workers=4, rpm=100, kind="smoke", limit=None,
    )
    assert campaign.prepare(args) == 0
    config = campaign.verify(directory)
    assert config["study"] == "source_edit_factorial_v1"
    assert config["jobs"][0]["workers"] == 4 and config["jobs"][0]["rpm"] == 100
    assert config["protocol_sha256"] == _sha(protocol)
    assert config["selection_sha256"] == _sha(directory / "study_provenance.json")
    runtime = Path(config["runtime"])
    hashes = json.loads((runtime / "source_hashes.json").read_text())
    method_path = "src/agents_memory/evimem_source_edit_factorial.py"
    assert hashes[method_path] == _sha(ROOT / method_path)
    assert _sha(runtime / method_path) == hashes[method_path]
    plan = json.loads((directory / "plan.json").read_text())
    assert plan["questions"] == 2 and plan["arms"] == list(DEFAULT_ARMS)
    (directory / "study_provenance.json").write_text("{}")
    with pytest.raises(ValueError, match="Frozen study provenance changed"):
        campaign.verify(directory)
