"""Independent factorial estimands, paired resampling and honest cost accounting."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "factorial_summary",
    ROOT / "scripts/summarize_evimem_source_edit_factorial.py",
)
assert SPEC is not None and SPEC.loader is not None
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


def score(value):
    return {"metrics": dict.fromkeys(summary.METRICS[:-1], value)}


def test_estimands_and_all_seven_contrast_signs_are_preserved():
    groups = {"a": "small", "b": "large", "c": "large", "d": "large"}
    scores = {}
    for cid in groups:
        values = (0.2, 0.1, 1, 0, 0.4, 0.3) if cid == "a" else (0.1, 0.2, 0, 1, 0.5, 0.5)
        scores.update(
            {(cid, arm, 3): score(value) for arm, value in zip(summary.ARMS, values, strict=True)}
        )
    result = summary.effect(
        groups, scores, list(groups), summary.CONTRASTS["source_given_patch"], draws=101
    )
    assert result["metrics"]["f1"]["delta_pp"] == 0
    assert result["metrics"]["judge_mean"]["delta_pp"] == -50
    assert result["metrics"]["f1"]["question_contrast_sign_counts"] == {
        "positive": 1,
        "zero": 0,
        "negative": 3,
    }
    assert len(summary.CONTRASTS) == 7
    points = {
        name: summary.effect(groups, scores, list(groups), weights, draws=101)
        for name, weights in summary.CONTRASTS.items()
    }
    assert any(value["metrics"]["f1"]["delta_pp"] < 0 for value in points.values())
    assert any(value["metrics"]["f1"]["delta_pp"] > 0 for value in points.values())
    assert any(value["metrics"]["f1"]["delta_pp"] == 0 for value in points.values())
    assert points["source_marginal"]["coefficients"] == {
        "SOURCE_PATCH": 0.5,
        "NO_SOURCE_PATCH": -0.5,
        "SOURCE_REWRITE": 0.5,
        "NO_SOURCE_REWRITE": -0.5,
    }


@pytest.mark.parametrize("metric", ["f1", "judge_accuracy"])
def test_frequency_bootstrap_matches_direct_whole_group_resampling(metric):
    groups = ["A", "B", "B", "C", "C", "C"]
    values = [1, 0, 0, 0.5, -1, 0]
    draws, seed = 501, 20261111
    result = summary.common.weighted_bootstrap(groups, values, metric, draws, seed)
    grouped = {
        name: [value for group, value in zip(groups, values, strict=True) if group == name]
        for name in sorted(set(groups))
    }
    names = list(grouped)
    sampled = np.random.default_rng(seed).integers(
        0, len(names), size=(draws, len(names)), dtype=np.int32
    )
    direct = []
    for indices in sampled:
        selected = [grouped[names[index]] for index in indices]
        direct.append(
            np.mean([np.mean(group) for group in selected])
            if metric == "f1"
            else np.mean([value for group in selected for value in group])
        )
    assert result == pytest.approx((np.quantile(direct, [0.025, 0.975]) * 100).tolist())


def test_empty_splits_and_single_group_have_no_invented_interval():
    empty = summary.effect({}, {}, [], summary.CONTRASTS["interaction"], draws=11)
    assert empty["n_cases"] == empty["n_groups"] == 0
    assert all(
        item["delta_pp"] is None and item["ci95_pp"] is None for item in empty["metrics"].values()
    )
    scores = {("a", arm, 3): score(0.5) for arm in summary.ARMS}
    single = summary.effect({"a": "G"}, scores, ["a"], summary.CONTRASTS["interaction"], draws=11)
    assert all(
        item["delta_pp"] == 0 and item["ci95_pp"] is None for item in single["metrics"].values()
    )


def test_failed_attempt_missing_usage_is_unknown_with_observed_sums_separate():
    good = {
        "usage": {
            "input_tokens": 20,
            "output_tokens": 10,
            "reasoning_tokens": 3,
            "usage_complete": True,
        },
        "elapsed_seconds": 2,
    }
    missing = {
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "usage_complete": False,
        },
        "elapsed_seconds": 3,
    }
    value = summary.safe_usage([good, missing])
    assert value["calls"] == 2 and value["elapsed_seconds"] == 5
    assert value["requests_without_complete_usage"] == 1
    assert all(value[key] is None for key in summary.common.COUNTS)
    assert value["observed_partial_token_sums"] == {
        "input_tokens": 20,
        "output_tokens": 10,
        "reasoning_tokens": 3,
    }
    assert summary.safe_usage([])["calls"] == 0
    assert summary.safe_usage([])["usage_complete"] is True


def test_attempted_pipeline_costs_allocate_shared_and_per_arm_attempts_only():
    def trace(pid, stage, known=True):
        return {
            "attempt_id": pid, "metadata": {"case_id": "case", "stage": stage},
            "status": "complete" if known else "error",
            "usage": {"input_tokens": 10 if known else 0,
                      "output_tokens": 4 if known else 0,
                      "reasoning_tokens": 1 if known else 0, "usage_complete": known},
            "elapsed_seconds": 1,
        }

    upstream_old = trace("old-schema-invalid", "UPSTREAM_RSR/call_1")
    upstream_new = trace("valid", "UPSTREAM_RSR/call_1")
    shared_ar = trace("ar", "budget_3/AR/call_1")
    source_edit = trace("source", "budget_3/SOURCE_PATCH/EDIT/call_1")
    rewrite_edit = trace("rewrite", "budget_3/SOURCE_REWRITE/EDIT/call_1")
    rewrite_error = trace("rewrite-error", "budget_3/SOURCE_REWRITE/EDIT/call_1", False)
    judge = trace("judge", "JUDGE/call")
    allocated = {"SC": [], "SOURCE_PATCH": [shared_ar, source_edit],
                 "SOURCE_REWRITE": [shared_ar, rewrite_edit]}
    costs = summary.attempted_pipeline_costs(
        [upstream_old, upstream_new, shared_ar, source_edit, rewrite_edit, rewrite_error, judge],
        allocated,
    )
    assert costs["SC"]["calls"] == 2
    assert costs["SOURCE_PATCH"]["calls"] == 4
    assert costs["SOURCE_PATCH"]["input_tokens"] == 40
    assert costs["SOURCE_REWRITE"]["calls"] == 5
    assert costs["SOURCE_REWRITE"]["input_tokens"] is None
    assert costs["SOURCE_REWRITE"]["observed_partial_token_sums"]["input_tokens"] == 40
    assert costs["SOURCE_REWRITE"]["requests_without_complete_usage"] == 1


def test_interruption_never_treats_complete_recorded_usage_as_the_full_bill():
    observed = summary.safe_usage([{
        "usage": {"input_tokens": 10, "output_tokens": 4,
                  "reasoning_tokens": 1, "usage_complete": True},
        "elapsed_seconds": 2,
    }])
    before = json.loads(json.dumps(observed))
    result = summary.account_for_interruption(observed, {
        "unrecorded_attempt_exposure": True, "unrecorded_call_bound": [0, 4],
    })
    assert result["calls"] is None and result["usage_complete"] is False
    assert result["elapsed_seconds"] is None
    assert all(result[key] is None for key in summary.common.COUNTS)
    assert result["observed_usage"] == observed == before
    assert result["observed_calls"] == 1 and result["observed_usage_complete"] is True
    assert result["observed_token_lower_bounds"] == {
        "input_tokens": 10, "output_tokens": 4, "reasoning_tokens": 1,
    }
    assert result["call_count_bound"] == [1, 5]
    assert result["unrecorded_call_bound"] == [0, 4]
    assert result["token_upper_bounds"] is None
    assert summary.account_for_interruption(
        observed, {"unrecorded_attempt_exposure": False}
    ) is observed


def interruption_fixture(tmp_path, monkeypatch):
    """Build offline transport bytes and a pinned supervisor stop snapshot."""
    from test_evimem_reader_schema_recovery import fixture, write_json

    campaign, output, _, _, _ = fixture(tmp_path)
    config = summary.common.read(campaign / "campaign.json")
    config["jobs"][0].update(name="evaluation", workers=4, rpm=100)
    write_json(campaign / "campaign.json", config)
    manifest = summary.common.read(output / "manifest.json")
    run_sha = manifest["identity_sha256"]
    physical_path = next((output / "physical_traces").rglob("*.json"))
    record = summary.common.read(physical_path)
    record.pop("record_sha256")
    stop = datetime.fromisoformat(record["recorded_at"]) + timedelta(seconds=1)
    captured = stop + timedelta(seconds=1)
    status = {
        "status": "failed", "finished_at": stop.isoformat(),
        "jobs": {"evaluation": {
            "status": "failed", "stage": "run",
            "circuit_breaker": "insufficient_disk_space", "returncode": -15,
            "updated_at": stop.isoformat(), "progress": {"completed": 1, "total": 2},
        }},
    }
    evidence_root = tmp_path / "interruption"
    fixed = {}
    for name, value in (("status.json", status), ("campaign.json", config),
                        ("evaluation/manifest.json", manifest)):
        path = evidence_root / name.replace("/", "__")
        write_json(path, value)
        fixed[name] = {"snapshot": path.name, "sha256": summary.common.file_digest(path)}
    inventory = [{
        "path": str(physical_path.relative_to(campaign)),
        "sha256": summary.common.file_digest(physical_path),
        "attempt_id": record["attempt_id"], "recorded_at": record["recorded_at"],
        "case_id": record["metadata"]["case_id"], "stage": record["metadata"]["stage"],
        "status": record["status"],
    }]
    inventory_path = evidence_root / "physical_inventory.json"
    write_json(inventory_path, inventory)
    evidence = {
        "schema_version": 1, "study": "source_edit_disk_interruption_evidence_v1",
        "campaign": str(campaign), "created_at": captured.isoformat(),
        "stop_reason": "insufficient_disk_space", "stop_time": stop.isoformat(),
        "child_returncode": -15, "fixed_files": fixed,
        "recorded_physical_attempts": len(inventory),
        "physical_inventory_sha256": summary.common.file_digest(inventory_path),
        "unrecorded_physical_calls": None, "unrecorded_call_bound": [0, 4],
        "complete_physical_token_total": None,
    }
    evidence_path = evidence_root / "evidence.json"
    write_json(evidence_path, evidence)
    monkeypatch.setattr(summary, "INTERRUPTION_REGISTRY", {
        run_sha: {"path": evidence_path, "sha256": summary.common.file_digest(evidence_path)},
    })
    config["jobs"][0]["workers"] = 12
    return campaign, config, run_sha, [record], evidence_path, physical_path


def test_interruption_audit_preserves_all_original_bytes_and_rejects_config_drift(
    tmp_path, monkeypatch
):
    from test_evimem_reader_schema_recovery import snapshot

    campaign, config, run_sha, records, _, _ = interruption_fixture(tmp_path, monkeypatch)
    before = snapshot(tmp_path)
    audit = summary.common.Audit()
    result = summary.audit_interruption_evidence(campaign, config, run_sha, records, audit)
    assert audit.failures == [] and result["status"] == "verified"
    assert result["preserved_pre_stop_attempts"] == 1
    assert result["unrecorded_call_bound"] == [0, 4]
    assert result["complete_physical_token_total"] is None
    assert result["reader_model"] == "gpt-5.6-sol"
    assert snapshot(tmp_path) == before
    config["jobs"][0]["rpm"] = 101
    with pytest.raises(ValueError, match="campaign_preserved_except_validated_workers"):
        summary.audit_interruption_evidence(campaign, config, run_sha, records, audit)


@pytest.mark.parametrize("mutation", ["alter_original", "missing_original", "alter_evidence",
                                     "alter_inventory", "missing_loaded_record"])
def test_interruption_audit_rejects_missing_or_changed_pinned_evidence(
    tmp_path, monkeypatch, mutation
):
    campaign, config, run_sha, records, evidence, physical = interruption_fixture(
        tmp_path, monkeypatch
    )
    if mutation == "alter_original":
        physical.write_bytes(physical.read_bytes() + b" ")
    elif mutation == "missing_original":
        physical.unlink()
    elif mutation == "alter_evidence":
        evidence.write_bytes(evidence.read_bytes() + b" ")
    elif mutation == "alter_inventory":
        (evidence.parent / "physical_inventory.json").write_text("[]")
    else:
        records.clear()
    audit = summary.common.Audit()
    with pytest.raises(ValueError, match="Interruption evidence integrity failure"):
        summary.audit_interruption_evidence(campaign, config, run_sha, records, audit)
    assert audit.failures


def test_interruption_audit_rejects_uninventoried_old_physical_record(tmp_path, monkeypatch):
    campaign, config, run_sha, records, _, _ = interruption_fixture(tmp_path, monkeypatch)
    extra = json.loads(json.dumps(records[0]))
    extra["attempt_id"] = "unlisted-old-attempt"
    records.append(extra)
    with pytest.raises(ValueError, match="all_pre_snapshot_records_retained"):
        summary.audit_interruption_evidence(
            campaign, config, run_sha, records, summary.common.Audit()
        )


def test_unregistered_run_has_no_interruption_exposure(tmp_path):
    assert summary.audit_interruption_evidence(
        tmp_path, {}, "unregistered-offline-run", [], summary.common.Audit()
    ) == {"status": "not_recorded", "unrecorded_attempt_exposure": False,
          "unrecorded_call_bound": [0, 0]}


def read_recovery_audit(campaign, output):
    config = summary.common.read(campaign / "campaign.json")
    protocol = summary.common.read(campaign / "runtime/protocol.json")
    run_sha = summary.common.read(output / "manifest.json")["identity_sha256"]
    audit = summary.common.Audit()
    physical, logical, requests = summary.load_traces(
        output, run_sha, {"offline_case"}, protocol, audit
    )
    result = summary.audit_schema_recovery(
        campaign, output, config, run_sha, physical, logical, requests, audit
    )
    return result, audit, physical, logical


@pytest.mark.parametrize(
    "responses,invalid_count,known",
    [(['{"answer":"None"}'], 1, True),
     (['{"answer":null}', '{"answer":"A: valid"}'], 2, True),
     ([RuntimeError("offline transport error"), '{"answer":"valid"}'], 1, False)],
)
def test_schema_recovery_archive_audit_accepts_exact_retries_and_all_costs(
    tmp_path, responses, invalid_count, known
):
    from test_evimem_reader_schema_recovery import factory, fixture, recovery, snapshot

    campaign, output, key, _, observed = fixture(tmp_path)
    recovery.recover(campaign, key, invoke_factory=factory(responses, observed))
    before = snapshot(tmp_path)
    result, audit, physical, logical = read_recovery_audit(campaign, output)
    assert audit.failures == [] and result["status"] == "complete"
    assert snapshot(tmp_path) == before
    assert result["schema_invalid_attempts"]["calls"] == invalid_count
    assert result["additional_operational_attempts"]["calls"] == len(observed) - 1
    assert len(physical) == len(observed) and len(logical) == 1
    attempted = summary.attempted_pipeline_costs(physical, {"SC": []})["SC"]
    assert attempted["calls"] == len(observed)
    assert attempted["usage_complete"] is known
    if not known:
        assert attempted["input_tokens"] is None
        assert attempted["observed_partial_token_sums"]["input_tokens"] == 20


def test_schema_recovery_audit_rejects_stale_logical_response_with_same_request_key(tmp_path):
    from test_evimem_reader_schema_recovery import factory, fixture, recovery

    campaign, output, key, _, observed = fixture(tmp_path)
    recovery.recover(campaign, key, invoke_factory=factory(['{"answer":"valid"}'], observed))
    archived = next((campaign / "schema_recovery_v1").glob("*/archives/*/logical.json"))
    next((output / "logical_traces").rglob("*.json")).write_bytes(archived.read_bytes())
    config = summary.common.read(campaign / "campaign.json")
    run_sha = summary.common.read(output / "manifest.json")["identity_sha256"]
    audit = summary.common.Audit()
    summary.load_traces(output, run_sha, {"offline_case"},
                        summary.common.read(Path(config["runtime"]) / "protocol.json"), audit)
    assert any(row["check"] == "request_logical_binding" for row in audit.failures)


def test_schema_recovery_audit_rejects_modified_archive_bytes(tmp_path):
    from test_evimem_reader_schema_recovery import factory, fixture, recovery

    campaign, output, key, _, observed = fixture(tmp_path)
    recovery.recover(campaign, key, invoke_factory=factory(['{"answer":"valid"}'], observed))
    archived = next((campaign / "schema_recovery_v1").glob("*/archives/*/request.json.gz"))
    archived.write_bytes(archived.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="archive_bytes"):
        read_recovery_audit(campaign, output)


@pytest.mark.parametrize("terminal", ["exhausted", "blocked_unknown_physical_accounting"])
def test_schema_recovery_audit_requires_recovered_terminal_state(tmp_path, terminal):
    from test_evimem_reader_schema_recovery import factory, fixture, recovery

    campaign, output, key, _, observed = fixture(tmp_path)
    recovery.recover(campaign, key, invoke_factory=factory(['{"answer":"valid"}'], observed))
    status_path = campaign / "schema_recovery_v1" / key / "status.json"
    status = summary.common.read(status_path)
    status["status"] = terminal
    status["record_sha256"] = summary.common.digest({
        name: value for name, value in status.items() if name != "record_sha256"
    })
    status_path.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="recovered_terminal_status"):
        read_recovery_audit(campaign, output)


def test_workers_override_audit_accepts_only_verified_byte_exact_chain(tmp_path):
    from test_evimem_workers_override import fixture, snapshot, workers

    campaign = fixture(tmp_path)
    run_sha = summary.common.read(campaign / "evaluation/manifest.json")["identity_sha256"]
    audit = summary.common.Audit()
    baseline = summary.audit_workers_override(
        campaign, summary.common.read(campaign / "campaign.json"), run_sha, audit
    )
    assert baseline == {"status": "not_used", "workers": 4, "rpm": 100}
    workers.apply(campaign, snapshot_factory=lambda: [])
    before = snapshot(tmp_path)
    result = summary.audit_workers_override(
        campaign, summary.common.read(campaign / "campaign.json"), run_sha, audit
    )
    assert result["status"] == "verified" and result["workers"] == 12
    assert audit.failures == [] and snapshot(tmp_path) == before


@pytest.mark.parametrize("change", ["campaign", "before_snapshot", "timestamp", "frozen_source"])
def test_workers_override_audit_rejects_other_changes_and_bad_order(tmp_path, change):
    from test_evimem_workers_override import fixture, workers

    campaign = fixture(tmp_path)
    workers.apply(campaign, snapshot_factory=lambda: [])
    root = campaign / workers.SIDECAR
    if change == "campaign":
        path = campaign / "campaign.json"
        path.write_bytes(path.read_bytes().replace(b'"max_attempts": 3', b'"max_attempts": 4'))
    elif change == "before_snapshot":
        path = root / "campaign.before.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "frozen_source":
        (campaign / "runtime/frozen.py").write_text("# changed runtime\n")
    else:
        path = root / "manifest.json"
        value = summary.common.read(path)
        value["applied_at"] = "2000-01-01T00:00:00+00:00"
        value["record_sha256"] = summary.common.digest({
            k: v for k, v in value.items() if k != "record_sha256"
        })
        path.write_text(json.dumps(value))
    run_sha = summary.common.read(campaign / "evaluation/manifest.json")["identity_sha256"]
    with pytest.raises(ValueError):
        summary.audit_workers_override(
            campaign, summary.common.read(campaign / "campaign.json"),
            run_sha, summary.common.Audit()
        )


def test_workers_twelve_without_sidecar_cannot_pass_audit(tmp_path):
    from test_evimem_workers_override import fixture

    campaign = fixture(tmp_path)
    path = campaign / "campaign.json"
    path.write_bytes(path.read_bytes().replace(b'"workers": 4', b'"workers": 12'))
    run_sha = summary.common.read(campaign / "evaluation/manifest.json")["identity_sha256"]
    with pytest.raises(FileNotFoundError):
        summary.audit_workers_override(
            campaign, summary.common.read(path), run_sha, summary.common.Audit()
        )


def test_independent_validator_checks_locality_sources_and_common_guards():
    catalog = {"D1:1": {"source_id": "session_1:turn=0"}}
    rules = {
        "issue_whitelist": ["missing_qualifier", "time_precision", "unsupported_abstention"],
        "new_word_limits": {"missing_qualifier": 2},
    }
    proposal = {
        "decision": "EDIT",
        "reason": "Missing qualifier.",
        "issue": "missing_qualifier",
        "edits": [{"old": "Alpha", "new": "Alpha one two three"}],
        "answer": "Alpha one two three",
    }
    _, errors = summary.validate_edit(proposal, "Alpha", catalog, True, True, rules)
    assert "evidence_ids_must_have_1_to_12_coordinates" in errors
    assert "repair_only_the_missing_phrase_at_most_2_new_words" in errors
    answer, errors = summary.validate_edit(proposal, "Alpha", catalog, False, False, rules)
    assert answer == proposal["answer"] and errors == []
    proposal["answer"] = "None"
    assert (
        "use_abstain_not_edit_for_rejection"
        in summary.validate_edit(proposal, "Alpha", catalog, False, False, rules)[1]
    )
    proposal.update(answer="January 1, 2024", issue="time_precision")
    assert (
        "already_exact_calendar_day_not_a_precision_repair"
        in summary.validate_edit(proposal, "2024-01-01", catalog, False, False, rules)[1]
    )


def test_outputs_cannot_write_inside_frozen_campaign(tmp_path):
    with pytest.raises(SystemExit):
        summary.main([str(tmp_path), "--output-dir", str(tmp_path / "summary")])
    assert list(tmp_path.iterdir()) == []


def test_outputs_cannot_write_inside_frozen_data_bundle(tmp_path):
    campaign, data = tmp_path / "campaign", tmp_path / "data"
    campaign.mkdir()
    data.mkdir()
    (campaign / "campaign.json").write_text(
        json.dumps(
            {
                "runtime": str(campaign / "runtime"),
                "jobs": [{"data": str(data)}],
            }
        )
    )
    with pytest.raises(SystemExit):
        summary.main([str(campaign), "--output-dir", str(data / "summary")])
    assert list(data.iterdir()) == []


def test_source_report_ci_tampering_is_detected():
    groups = {"a": "A", "b": "B"}
    scores = {
        (cid, arm, 3): score(index / 10) for cid in groups for index, arm in enumerate(summary.ARMS)
    }
    statistics = summary.arm_scores(groups, scores, list(groups))
    budget = {
        "arms": {
            arm: {"metrics": {metric: {"value_percent": value} for metric, value in values.items()}}
            for arm, values in statistics.items()
        }
    }
    for section, base in (("comparisons_vs_pg", "PG"), ("final_vs_baselines", "SOURCE_PATCH")):
        budget[section] = {}
        for arm in summary.ARMS:
            if arm == base:
                continue
            baseline, candidate = (base, arm) if section == "comparisons_vs_pg" else (arm, base)
            metrics = {}
            for metric in summary.METRICS:
                delta = statistics[candidate][metric] - statistics[baseline][metric]
                metrics[metric] = {
                    "delta_pp": delta,
                    "baseline_percent": statistics[baseline][metric],
                    "candidate_percent": statistics[candidate][metric],
                    "ci95_pp": [delta, delta],
                }
            budget[section][arm] = {
                "baseline": baseline,
                "candidate": candidate,
                "metrics": metrics,
                "n_complete_pairs": 2,
            }
    report = {
        "by_budget": {"3": budget},
        "protocol": {"bootstrap": {"seed": 20261104, "draws": 11}},
    }
    audit = summary.common.Audit()
    summary.independent_report_statistics(audit, report, groups, scores, list(groups))
    assert audit.failures == []
    report = json.loads(json.dumps(report))
    report["by_budget"]["3"]["comparisons_vs_pg"]["SC"]["metrics"]["f1"]["ci95_pp"] = [0, 99]
    audit = summary.common.Audit()
    summary.independent_report_statistics(audit, report, groups, scores, list(groups))
    assert any(row["check"] == "independent_report_bootstrap" for row in audit.failures)


@pytest.mark.parametrize(
    "sources,local", [(True, True), (False, True), (True, False), (False, False)]
)
@pytest.mark.parametrize(
    "candidate,proposal",
    [
        ("Alpha", {"decision": "EDIT"}),
        ("Alpha", {"decision": "KEEP", "reason": "Keep."}),
        (
            "Alpha",
            {
                "decision": "EDIT",
                "reason": "Repair.",
                "issue": "unknown",
                "edits": [],
                "answer": "Alpha",
                "evidence_ids": [],
            },
        ),
        (
            "None",
            {
                "decision": "EDIT",
                "reason": "Repair.",
                "issue": "unsupported_abstention",
                "edits": [{"old": "None", "new": "None"}],
                "answer": "None",
                "evidence_ids": ["D1:1"],
            },
        ),
        (
            "2024-01-01",
            {
                "decision": "EDIT",
                "reason": "Repair.",
                "issue": "time_precision",
                "edits": [{"old": "2024-01-01", "new": "January 1, 2024"}],
                "answer": "January 1, 2024",
                "evidence_ids": ["D1:1"],
            },
        ),
    ],
)
def test_independent_validator_agrees_with_frozen_method_boundaries(
    sources, local, candidate, proposal
):
    from agents_memory import evimem_source_edit_factorial as method

    catalog = {"D1:1": {"source_id": "session_1:turn=0", "text": "Original fact."}}
    expected = method.validate_proposal(
        proposal,
        candidate,
        candidate,
        ["EDIT"],
        catalog,
        require_sources=sources,
        local_edits=local,
    )
    answer, errors = summary.validate_edit(
        proposal,
        candidate,
        catalog,
        sources,
        local,
        method.edit_rules(sources, local),
    )
    assert errors == expected["errors"]
    if expected["valid"]:
        assert answer == expected["answer"]


def test_complete_campaign_audit_with_real_edits_invalid_proposal_and_score_binding(
    tmp_path, monkeypatch
):
    import evimem_selected_campaign as campaign
    from test_evimem_selected_runner import _accept, _args, _edit, _sha, runner
    from test_evimem_source_edit_factorial_runner import factorial_bundle

    from agents_memory import evimem_validation_transport as transport
    from agents_memory.propmem_quality import RESTORE_VERIFY

    protocol, data = factorial_bundle(tmp_path)
    design = ROOT / "experiments/evimem_source_edit_factorial_design_20261111.json"
    config = json.loads(protocol.read_text())
    config["source_edit_factorial"].update(
        design_record=str(design), design_record_sha256=_sha(design)
    )
    protocol.write_text(json.dumps(config))
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["protocol_sha256"] = _sha(protocol)
    (data / "manifest.json").write_text(json.dumps(manifest))
    directory = tmp_path / "campaign"
    campaign.prepare(
        SimpleNamespace(
            directory=directory,
            data=data,
            protocol=protocol,
            workers=4,
            rpm=100,
            kind="smoke",
            limit=2,
        )
    )
    observed, invalid_once = [], {"remaining": True}

    def create(**request):
        observed.append(request)
        prompt = request["messages"][0]["content"]
        if request["model"] == "gpt-5.2":
            payload, model = (
                {
                    "relevant": 1,
                    "accurate": 1,
                    "complete": 1,
                    "explanation": "Supported.",
                },
                "gpt-5.2-2025-12-11",
            )
        else:
            model = "gpt-5.6-sol-2026-07-09"
            if prompt == "Return JSON for the upstream test answer.":
                payload = {"answer": "Alpha"}
            elif RESTORE_VERIFY in prompt:
                payload = _accept()
            else:
                instructions = prompt.split("REVIEW INSTRUCTIONS", 1)[1].split("\n\nINPUT\n", 1)[0]
                payload = _edit()
                if "exact UNIQUE substring" not in instructions:
                    payload.pop("edits")
                    payload["answer"] = "Beta and Alpha"
                if "evidence_ids" not in instructions:
                    payload.pop("evidence_ids")
                elif invalid_once["remaining"]:
                    invalid_once["remaining"] = False
                    payload.pop("evidence_ids")
        return ChatCompletion.model_validate(
            {
                "id": f"offline-{len(observed)}",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(payload),
                        },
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
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)

    def upstream(system, question, bound, model, behavior, **kwargs):
        bound("UPSTREAM_RSR/call_1").chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Return JSON for the upstream test answer."}],
            max_completion_tokens=2400,
            response_format={"type": "json_object"},
        )
        return {"SC": "Alpha", "PG": "None", "review_session_ids": list(system.raw_sessions)}

    monkeypatch.setattr(runner, "generate_upstream", upstream)
    output = directory / "evaluation"
    args = _args(data, protocol, output)
    args.limit, args.workers, args.rpm = 2, 4, 100
    runner.generate(args)
    runner.score(args)
    report = summary.analysis.analyze_run(output, bootstrap_draws=2000)
    (output / "report.json").write_text(json.dumps(report))
    result, audit = summary.summarize(directory)
    assert audit["failures"] == []
    assert result["status"] == audit["status"] == "complete"
    assert len(result["factorial_effects"]) == 7 and len(result["pipeline_control_effects"]) == 8
    assert result["mechanisms"]["SOURCE_PATCH"]["invalid_attempts"] == 1
    assert all(result["mechanisms"][arm]["accepted_edit"] == 2 for arm in summary.CELLS)
    assert all(result["splits"][str(category)]["n_cases"] == 0 for category in range(2, 6))
    assert result["costs"]["shared_ar_once"]["calls"] == 2
    with monkeypatch.context() as patch:
        patch.setattr(summary, "audit_interruption_evidence", lambda *args: {
            "status": "verified", "unrecorded_attempt_exposure": True,
            "unrecorded_call_bound": [0, 4], "reader_model": "gpt-5.6-sol",
            "scope": "Offline interruption accounting integration test.",
        })
        interrupted, interrupted_audit = summary.summarize(directory)
    assert interrupted_audit["failures"] == []
    for field in ("arm_scores_percent", "factorial_effects", "pipeline_control_effects",
                  "mechanisms", "splits"):
        assert interrupted[field] == result[field]
    for arm in summary.ARMS:
        costs = interrupted["costs"]["arms"][arm]
        original_costs = result["costs"]["arms"][arm]
        for field in ("incremental_logical", "fixed_common_upstream_pipeline"):
            assert costs[field] == original_costs[field]
        attempt = costs["attempt_inclusive_pipeline"]
        assert attempt["calls"] is None and attempt["usage_complete"] is False
        assert attempt["unrecorded_call_bound"] == [0, 4]
        assert attempt["observed_usage"] == original_costs["attempt_inclusive_pipeline"]
        assert "shared, not additive" in attempt["attribution"]
    assert interrupted["costs"]["physical_all_attempts"]["calls"] is None
    assert interrupted["costs"]["physical_all_attempts"]["unrecorded_call_bound"] == [0, 4]
    assert interrupted["costs"]["observed_physical_all_attempts"] == (
        result["costs"]["physical_all_attempts"]
    )
    for model, costs in interrupted["costs"]["physical_by_model"].items():
        if model == "gpt-5.6-sol":
            assert costs["calls"] is None
        else:
            assert costs == result["costs"]["physical_by_model"][model]
    report["by_budget"]["3"]["arms"]["SOURCE_PATCH"]["metrics"]["f1"]["value_percent"] += 1
    (output / "report.json").write_text(json.dumps(report))
    _, bad_audit = summary.summarize(directory)
    assert any(
        value["check"] == "independent_report_point_estimate" for value in bad_audit["failures"]
    )
