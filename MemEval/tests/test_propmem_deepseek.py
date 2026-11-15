"""Offline checks for DeepSeek transfer and frozen canary/resume identity."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_propmem_cross_model as shared

from agents_memory.checkpoint import content_hash


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "deepseek_runner_test", scripts / "run_propmem_deepseek.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def context(runner, directory):
    args, identity, expected, systems, navigation, behavior, qid = shared.context(runner, directory)
    args.model = runner.REQUESTED_MODEL
    args.routed_model = runner.DECLARED_ROUTED_MODEL
    args.observed_response_model = runner.OBSERVED_RESPONSE_MODEL
    del args.reasoning_effort
    identity.update(run_id="offline_deepseek", model=args.model)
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


def test_deepseek_pipeline_keeps_fresh_answers_same_proposal_and_frozen_judge(runner, tmp_path):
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
    assert all(r["extra_body"] == {"thinking": {"type": "disabled"}} for r in reader)
    assert all("reasoning_effort" not in r and "max_completion_tokens" not in r for r in reader)
    assert all(r["max_completion_tokens"] == 512 and "extra_body" not in r for r in judge)
    assert {r["response"]["model"] for r in shared.trace_records(tmp_path / "reader_traces")} == {
        runner.OBSERVED_RESPONSE_MODEL
    }
    assert campaign.run_question(qid) == rows
    assert len(calls) == 8
    records = runner.load_records(tmp_path, campaign.identity_sha, campaign.expected)
    assert records["VAR_NoVerifier"][qid]["experiment_origin"] == runner.NO_VERIFIER_ORIGIN


def test_deepseek_verifier_retry_preserves_upstream_requests_and_rejected_proposal(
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
    monkeypatch.setenv("DEEPSEEK_RUN_API_KEYS", "previous")
    monkeypatch.setenv("DEEPSEEK_RUN_API_KEY", "previous")
    _, digest = runner.load_authorized_key(path, runner.EXPECTED_APPID, 0)
    assert digest == runner.sha_bytes(key)
    assert runner.os.environ["DEEPSEEK_RUN_API_KEYS"] == key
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
            return {"fixed_rpm": 28}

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
            return create(**kwargs)

        client.chat.completions.create = request
        clients.append((client, calls))
        return client

    monkeypatch.setattr(runner, "create_openai_client", make_client)
    common = ["--output-dir", str(args.output_dir), "--workers", "1", "--fixed-rate"]
    runner.main([*common, "--max-new-questions", "1"])
    manifest = json.loads((args.output_dir / "manifest.json").read_text())
    assert manifest["status"] == "canary_complete"
    assert len(waits) == 8
    identity = manifest["identity"]
    assert identity["model"] == runner.REQUESTED_MODEL
    assert identity["declared_routed_model"] == runner.DECLARED_ROUTED_MODEL
    assert identity["thinking"] == {"type": "disabled"}
    assert identity["max_tokens"] == 16384
    assert identity["judge_max_completion_tokens"] == 512
    assert "scripts/run_propmem_deepseek.py" in identity["code_sha256"]
    assert "src/agents_memory/deepseek_cross_model_transport.py" in identity["code_sha256"]
    assert "src/agents_memory/cross_model_parallel_pacer.py" in identity["code_sha256"]
    runner.main([*common, "--resume"])
    resumed = json.loads((args.output_dir / "manifest.json").read_text())
    assert resumed["identity"] == identity
    assert resumed["status"] == "complete"
    assert resumed["progress"]["n_complete_all_arms"] == 2
    assert len(waits) == 16
    assert (args.output_dir / "runtime_code/scripts/run_propmem_deepseek.py").exists()
    saved = json.loads((args.output_dir / "VAR_NoVerifier/VAR_NoVerifier_results.json").read_text())
    assert saved["experiment_metadata"]["experiment_type"] == runner.NO_VERIFIER_ORIGIN
    assert all(row["experiment_origin"] == runner.NO_VERIFIER_ORIGIN for row in saved["results"])
    with pytest.raises(ValueError, match="identical frozen identity"):
        runner.main([*common, "--resume", "--max-output-tokens", "8192"])
    assert len(clients) == 2 and len(waits) == 16


def test_make_pacer_pins_competitor_identity_and_rejects_other_app(runner, tmp_path):
    identity = {"run_id": "sol-test", "appid": runner.EXPECTED_APPID}
    progress_path = tmp_path / "progress.json"
    progress_path.write_text(json.dumps({"run_id": "sol-test", "status": "running"}))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "identity": identity,
                "identity_sha256": content_hash(identity),
            }
        )
    )
    args = runner.parse_args(
        [
            "--output-dir",
            str(tmp_path / "ds"),
            "--competing-run-progress",
            str(progress_path),
        ]
    )
    policy = runner.make_pacer(args).public_dict()
    assert content_hash(identity) in str(policy)
    assert "sol-test" in str(policy)
    identity["appid"] = "another-app"
    manifest_path.write_text(
        json.dumps(
            {
                "identity": identity,
                "identity_sha256": content_hash(identity),
            }
        )
    )
    with pytest.raises(ValueError, match="Competing run identity/appid"):
        runner.make_pacer(args)
