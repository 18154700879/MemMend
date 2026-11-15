"""Offline checks for Gemini transfer and frozen canary/resume identity."""

import copy
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_propmem_cross_model as shared


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "gemini_runner_test", scripts / "run_propmem_gemini.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def context(runner, directory):
    args, identity, expected, systems, navigation, behavior, qid = shared.context(runner, directory)
    args.model = runner.REQUESTED_MODEL
    identity.update(run_id="offline_gemini", model=args.model)
    return args, identity, expected, systems, navigation, behavior, qid


def make_campaign(runner, directory, values):
    args, identity, expected, systems, navigation, behavior, qid = context(runner, directory)
    client, calls = shared.fake_client(values)
    create = client.chat.completions.create

    def mapped_response(**kwargs):
        response = create(**kwargs)
        if kwargs["model"] == runner.REQUESTED_MODEL:
            response.model = runner.OBSERVED_RESPONSE_MODEL
        return response

    client.chat.completions.create = mapped_response
    return (
        runner.Campaign(args, identity, expected, systems, navigation, behavior, client),
        qid,
        calls,
    )


def test_gemini_pipeline_keeps_fresh_answers_same_proposal_and_frozen_judge(runner, tmp_path):
    campaign, qid, calls = make_campaign(runner, tmp_path, shared.responses())
    rows = campaign.run_question(qid)
    assert rows["PG"]["predicted"] == rows["Full_VAR"]["predicted"] == "Alpha, Beta"
    assert rows["VAR_NoVerifier"]["predicted"] == "None"
    assert rows["VAR_NoVerifier"]["experiment_origin"] == runner.NO_VERIFIER_ORIGIN
    assert rows["PG"]["answer_diagnostics"]["fresh_upstream_answers"] == {
        "RSR": "Alpha",
        "LR": "Alpha, Beta",
        "SC": "Alpha, Beta",
        "PG": "Alpha, Beta",
    }
    full = rows["Full_VAR"]["answer_diagnostics"]["quality_review"]
    without = rows["VAR_NoVerifier"]["answer_diagnostics"]["quality_review"]
    assert full["status"] == "vetoed"
    assert without["proposal"] == full["proposal"]
    assert without["proposal_validation"] == full["proposal_validation"]
    assert without["calls"] == []
    assert without["mechanism"]["reused_proposal_calls"] == full["calls"][:1]
    reader = [r for r in calls if r["model"] == runner.REQUESTED_MODEL]
    judge = [r for r in calls if r["model"] == "gpt-5.2"]
    assert len(reader) == 6 and len(judge) == 2
    assert all("REFERENCE_ONLY_NOT_FOR_READER" not in str(r) for r in reader)
    assert all("REFERENCE_ONLY_NOT_FOR_READER" in str(r) for r in judge)
    assert all(r["max_tokens"] == 16384 for r in reader)
    assert all(r["reasoning_effort"] == "low" and "extra_body" not in r for r in reader)
    assert all("max_completion_tokens" not in r for r in reader)
    assert all(r["max_completion_tokens"] == 512 and "extra_body" not in r for r in judge)
    assert {r["response"]["model"] for r in shared.trace_records(tmp_path / "reader_traces")} == {
        runner.OBSERVED_RESPONSE_MODEL
    }
    assert campaign.run_question(qid) == rows
    assert len(calls) == 8
    records = runner.load_records(tmp_path, campaign.identity_sha, campaign.expected)
    assert records["VAR_NoVerifier"][qid]["experiment_origin"] == runner.NO_VERIFIER_ORIGIN


def test_gemini_verifier_retry_preserves_upstream_requests_and_rejected_proposal(
    runner, tmp_path
):
    campaign, qid, calls = make_campaign(runner, tmp_path, shared.responses(verifier_failure=True))
    with pytest.raises(RuntimeError, match="request error"):
        campaign.run_question(qid)
    assert len(calls) == 6
    rows = campaign.run_question(qid)
    assert rows["Full_VAR"]["predicted"] == "Alpha, Beta"
    assert rows["VAR_NoVerifier"]["predicted"] == "None"
    assert len(calls) == 9 and calls[5] == calls[6]
    assert len(shared.trace_records(tmp_path / "reader_traces/errors")) == 1


def test_foreign_reader_checkpoint_is_rejected_before_request(runner, tmp_path):
    campaign, qid, calls = make_campaign(runner, tmp_path, [])
    path = tmp_path / "stage_checkpoints/RSR" / f"{runner.sha_bytes(qid)}.json"
    runner.checkpoints.checkpoint(
        path, "foreign-sol-identity", qid, {"answer": "OLD ANSWER", "diagnostics": {}}
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        campaign.run_question(qid)
    assert not calls


def test_interrupted_base_checkpoint_provenance_is_corrected_on_resume(runner, tmp_path):
    campaign, qid, calls = make_campaign(runner, tmp_path, shared.responses())
    row = campaign.run_question(qid)["VAR_NoVerifier"]
    row["experiment_origin"] = "fixed_proposal_counterfactual_from_same_sol_run"
    path = tmp_path / "VAR_NoVerifier/result_checkpoints" / f"{runner.sha_bytes(qid)}.json"
    runner.checkpoints.checkpoint(path, campaign.identity_sha, qid, row)
    records = runner.load_records(tmp_path, campaign.identity_sha, campaign.expected)
    assert records["VAR_NoVerifier"][qid]["experiment_origin"] == runner.NO_VERIFIER_ORIGIN
    persisted = runner.checkpoints.checked_checkpoint(path, campaign.identity_sha, qid)
    assert persisted["experiment_origin"] == runner.NO_VERIFIER_ORIGIN
    assert persisted["predicted"] == "None"
    assert len(calls) == 8


@pytest.mark.parametrize("appid,index", [("other", 0), ("2037136333164175449", 1)])
def test_unapproved_credentials_fail_before_bootstrap(runner, tmp_path, monkeypatch, appid, index):
    def forbidden(*args, **kwargs):
        pytest.fail("Must not source credentials for an unapproved selector")

    monkeypatch.setattr(runner.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="explicitly authorized"):
        runner.load_authorized_key(tmp_path / "keys.sh", appid, index)


def test_key_selection_has_exact_appid_boundary_and_uses_singleton(runner, tmp_path, monkeypatch):
    path = tmp_path / "keys.sh"
    path.write_text("unused offline bootstrap")
    key = "offline_2037136333164175449_private"
    output = ("OPENAI_API_KEYS=" + key + ",unselected_private\0").encode()
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=output)
    )
    monkeypatch.setenv("GEMINI_RUN_API_KEYS", "previous")
    monkeypatch.setenv("GEMINI_RUN_API_KEY", "previous")
    _, digest = runner.load_authorized_key(path, runner.EXPECTED_APPID, 0)
    assert digest == runner.sha_bytes(key)
    assert runner.os.environ["GEMINI_RUN_API_KEYS"] == key
    output = ("OPENAI_API_KEYS=offline_20371363331641754490_private\0").encode()
    with pytest.raises(ValueError, match="exactly the first"):
        runner.load_authorized_key(path, runner.EXPECTED_APPID, 0)


def test_main_canary_resume_and_identity_rejection(runner, tmp_path, monkeypatch):
    args, _, expected, systems, navigation, behavior, first_qid = context(runner, tmp_path / "run")
    second_qid = first_qid + "_second"
    expected[second_qid] = {**expected[first_qid], "question_id": second_qid}
    navigation["questions"][second_qid] = copy.deepcopy(navigation["questions"][first_qid])
    data = [{"sample_id": "conversation", "qa": [expected[first_qid]]}]
    monkeypatch.setattr(
        runner, "prepare_sources", lambda *a: (data, navigation, expected, systems, behavior)
    )
    monkeypatch.setattr(runner, "audit_historical_evidence", lambda *a: {"matched_questions": 2})
    monkeypatch.setattr(
        runner, "load_authorized_key", lambda *a: ("https://offline.example/v1", "test-fingerprint")
    )
    waits = []

    class Pacer:
        def wait(self):
            waits.append("request")

        def public_dict(self):
            return {"fixed_rpm": 98}

    monkeypatch.setattr(runner, "make_pacer", lambda *a: Pacer())
    clients = []

    def make_client(config):
        assert config.requests_per_minute == 0 and config.pool_size == 1
        client, calls = shared.fake_client(shared.responses())
        client._client = SimpleNamespace(event_hooks={"request": []})
        client.close = lambda: None
        create = client.chat.completions.create

        def request(**kwargs):
            for hook in client._client.event_hooks["request"]:
                hook(object())
            response = create(**kwargs)
            if kwargs["model"] == runner.REQUESTED_MODEL:
                response.model = runner.OBSERVED_RESPONSE_MODEL
            return response

        client.chat.completions.create = request
        clients.append((client, calls))
        return client

    monkeypatch.setattr(runner, "create_openai_client", make_client)
    common = ["--output-dir", str(args.output_dir), "--workers", "1"]
    runner.main([*common, "--max-new-questions", "1"])
    manifest = json.loads((args.output_dir / "manifest.json").read_text())
    assert manifest["status"] == "canary_complete"
    assert len(waits) == 8
    identity = manifest["identity"]
    assert identity["model"] == runner.REQUESTED_MODEL
    assert identity["observed_response_model"] == runner.OBSERVED_RESPONSE_MODEL
    assert identity["reasoning_effort"] == "low"
    assert identity["max_tokens"] == 16384
    assert identity["judge_max_completion_tokens"] == 512
    assert "scripts/run_propmem_gemini.py" in identity["code_sha256"]
    assert "src/agents_memory/gemini_cross_model_transport.py" in identity["code_sha256"]
    runner.main([*common, "--resume"])
    resumed = json.loads((args.output_dir / "manifest.json").read_text())
    assert resumed["identity"] == identity
    assert resumed["status"] == "complete"
    assert resumed["progress"]["n_complete_all_arms"] == 2
    assert len(waits) == 16
    assert (args.output_dir / "runtime_code/scripts/run_propmem_gemini.py").exists()
    saved = json.loads((args.output_dir / "VAR_NoVerifier/VAR_NoVerifier_results.json").read_text())
    assert saved["experiment_metadata"]["experiment_type"] == runner.NO_VERIFIER_ORIGIN
    assert all(row["experiment_origin"] == runner.NO_VERIFIER_ORIGIN for row in saved["results"])
    with pytest.raises(ValueError, match="identical frozen identity"):
        runner.main([*common, "--resume", "--max-output-tokens", "8192"])
    assert len(clients) == 2 and len(waits) == 16


def test_pacer_is_fixed_at_98_and_shares_intervals_without_competitor(
    runner, tmp_path, monkeypatch
):
    args = runner.parse_args(["--output-dir", str(tmp_path / "gemini")])
    pacer = runner.make_pacer(args)
    assert pacer.public_dict() == {
        "scope": "Reader, Judge and all physical HTTP retries share one gate",
        "requests_per_minute": 98,
        "authorized_model_rpm": 100,
        "mode": "fixed",
        "competing_run_dependency": False,
    }
    now = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(runner.time, "sleep", sleep)
    pacer.wait()
    assert not sleeps
    pacer.wait()
    pacer.wait()
    assert sleeps == pytest.approx([60 / 98, 60 / 98])
    now[0] += 2
    pacer.wait()
    assert len(sleeps) == 2


@pytest.mark.parametrize("rpm", [0, -1, 101, float("nan"), float("inf")])
def test_invalid_rpm_rejected_before_loading_credentials(runner, tmp_path, monkeypatch, rpm):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid budget must fail before credential loading")

    monkeypatch.setattr(runner, "load_authorized_key", forbidden)
    with pytest.raises(ValueError, match="pacing configuration"):
        runner.main(["--output-dir", str(tmp_path), "--request-rpm", str(rpm)])


def test_result_artifacts_preserve_full_denominator_and_support_existing_analysis(runner, tmp_path):
    campaign, qid, calls = make_campaign(runner, tmp_path, shared.responses())
    rows = campaign.run_question(qid)
    analysis = runner.paired  # Same standard runner aggregate.
    expected = list(campaign.expected.values())
    missing = {**expected[0], "question_id": "conversation:1:missing"}
    summary = analysis.summarize([rows["PG"]], [*expected, missing])
    assert summary["n_questions"] == 2 and summary["n_recorded"] == 1
    assert summary["failure_zero_judge_mean"] == 0.5
    scorer = runner.ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
    spec = importlib.util.spec_from_file_location("gemini_analysis_test", scorer)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    audit_expected = {
        qid: {k: rows["PG"][k] for k in ("sample_id", "question", "category", "ground_truth")}
    }
    for arm, row in rows.items():
        accepted, audit = module.audit_rows([row], audit_expected)
        assert accepted == [row] and audit["status"] == "complete"
        origin = module.execution_origins([row])
        assert sum(origin["answer_origins"].values()) == 1
    runner.persist_results(
        tmp_path,
        campaign.identity,
        {arm: {qid: row} for arm, row in rows.items()},
        campaign.expected,
        "answers_complete",
        {},
        time.monotonic(),
    )
    dataset_path = tmp_path / "source.json"
    qa = {k: campaign.expected[qid][k] for k in ("question", "answer", "category")}
    dataset_path.write_text(json.dumps([{"sample_id": "conversation", "qa": [qa]}]))
    output = tmp_path / "analysis"
    module.main(
        [
            "--baseline",
            f"PG={tmp_path / 'PG/PG_results.json'}",
            "--run",
            f"VAR_NoVerifier={tmp_path / 'VAR_NoVerifier/VAR_NoVerifier_results.json'}",
            "--run",
            f"Full_VAR={tmp_path / 'Full_VAR/Full_VAR_results.json'}",
            "--output-dir",
            str(output),
            "--data-file",
            str(dataset_path),
            "--bootstrap-samples",
            "100",
            "--seed",
            "20260917",
        ]
    )
    report = json.loads((output / "metric_summary.json").read_text())
    assert report["status"] == "complete"
    assert set(report["variants"]) == {"PG", "VAR_NoVerifier", "Full_VAR"}
    comparison = report["paired_comparisons"]["Full_VAR_vs_VAR_NoVerifier"]
    assert comparison["metrics"]["judge_mean"]["delta"] == 1.0
    assert comparison["full_inventory_comparison"] is True
    assert len(calls) == 8
