"""End-to-end direct-ablation registration, sharing, cost and gold isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agents_memory.evimem_direct_ablation import DEFAULT_ARMS
from test_evimem_coverage_runner import setup_bundle
from test_evimem_selected_runner import _args, _client_spy, _sha, runner

from agents_memory import evimem_validation_transport as transport
from agents_memory.checkpoint import content_hash
from agents_memory.evimem_validation_analysis import _validate_manifest, analyze_run


def direct_bundle(tmp_path):
    protocol, data = setup_bundle(tmp_path)
    config = json.loads(protocol.read_text())
    config.update(study="direct_revision_ablation_v1", arms=list(DEFAULT_ARMS))
    protocol.write_text(json.dumps(config))
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["protocol_sha256"] = _sha(protocol)
    path.write_text(json.dumps(manifest))
    return protocol, data


def test_nine_arm_registration_requires_fresh_inputs_and_all_components(tmp_path, monkeypatch):
    protocol, data = direct_bundle(tmp_path)
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: pytest.fail("plan used API"))
    args = _args(data, protocol)
    plan = runner.plan(args)
    assert plan["arms"] == list(DEFAULT_ARMS)
    assert plan["judge_call_upper_bound"] == 18
    assert plan["reader_call_bound_without_sharing_per_case_by_budget"] == {"3": 20}
    manifest, config, rows = runner.load_inputs(data, protocol)
    identity = runner.make_identity(manifest, config, rows, args)
    assert _validate_manifest({"identity": identity})["final_arm"] == "NO_VAR_DIRECT"
    args.arms = list(DEFAULT_ARMS[:-1])
    with pytest.raises(ValueError, match="all declared arms"):
        runner.make_identity(manifest, config, rows, args)
    config["arms"] = config["arms"][:-1]
    with pytest.raises(ValueError, match="all nine arms"):
        runner.registered_arms(config)


def test_direct_fresh_generation_shared_identical_edits_and_full_scoring(tmp_path, monkeypatch):
    protocol, data = direct_bundle(tmp_path)
    args = _args(data, protocol, tmp_path / "evaluation")
    client, requests = _client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(runner, "generate_upstream", lambda system, *a, **k: {
        "SC": "Alpha", "PG": "Alpha", "review_session_ids": list(system.raw_sessions),
    })
    original_open = Path.open

    def no_gold(path, *a, **k):
        if path.name == "targets.jsonl":
            pytest.fail("Direct inference opened scoring references")
        return original_open(path, *a, **k)

    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", no_gold)
        assert runner.generate(args)["status"] == "generated"
    assert all("PRIVATE_GOLD" not in json.dumps(r) for r in requests)
    rows = runner.read_jsonl(args.output / "results.jsonl")
    assert len(rows) == 18
    assert all(r["reader_usage"]["calls"] <= 3 for r in rows)
    assert all(r["reader_usage"]["usage_complete"] for r in rows)
    for cid in {r["case_id"] for r in rows}:
        group = {r["arm"]: r for r in rows if r["case_id"] == cid}
        for arm in ("NO_VAR_DIRECT", "DIRECT_NO_AR", "DIRECT_NO_ROUTE", "DIRECT_NO_BOUNDS"):
            assert group[arm]["answer"] == "Alpha, Beta"
            assert group[arm]["reader_usage"]["calls"] == 1
        # Main and both unchanged-input deletions use the same real request.
        def called_stages(arm):
            return {k: v for k, v in group[arm]["diagnostics"]["stage_diagnostics"].items()
                    if v["logical_calls"]}
        main = called_stages("NO_VAR_DIRECT")
        assert content_hash(main) == content_hash(called_stages("DIRECT_NO_AR"))
        assert content_hash(main) == content_hash(called_stages("DIRECT_NO_ROUTE"))
        assert set(main).isdisjoint(called_stages("DIRECT_NO_BOUNDS"))
    generated_calls = len(requests)
    runner.generate(args)
    assert len(requests) == generated_calls
    runner.score(args)
    report = analyze_run(args.output, bootstrap_draws=51, seed=9)
    assert report["status"] == "complete" and report["coverage"]["complete_rows"] == 18
    comparisons = report["by_budget"]["3"]["final_vs_baselines"]
    assert set(comparisons) == set(DEFAULT_ARMS) - {"NO_VAR_DIRECT"}
    assert all(c["candidate"] == "NO_VAR_DIRECT" for c in comparisons.values())
    scored_calls, score_sha = len(requests), _sha(args.output / "scores.jsonl")
    runner.score(args)
    assert len(requests) == scored_calls and _sha(args.output / "scores.jsonl") == score_sha
