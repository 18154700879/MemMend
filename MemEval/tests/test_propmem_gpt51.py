"""Offline integration checks for the fixed GPT-5.1 Reader experiment."""

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_propmem_cross_model as shared

MODEL = "gpt-5.1"
NO_VERIFIER_ORIGIN = "fixed_proposal_counterfactual_from_same_gpt51_run"


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "gpt51_runner_test", scripts / "run_propmem_gpt51.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def make_campaign(runner, directory, values):
    args, identity, expected, systems, navigation, behavior, qid = shared.context(
        runner, directory
    )
    args.model = MODEL
    args.reasoning_effort = "none"
    identity.update(run_id="offline_gpt51", model=MODEL, reasoning_effort="none")
    client, calls = shared.fake_client(values)
    create = client.chat.completions.create

    def with_snapshot(**kwargs):
        response = create(**kwargs)
        if kwargs["model"] == MODEL:
            response.model = "gpt-5.1-2025-11-13"
        return response

    client.chat.completions.create = with_snapshot
    campaign = runner.Campaign(args, identity, expected, systems, navigation, behavior, client)
    return campaign, qid, calls


def test_gpt51_pipeline_uses_nonreasoning_reader_and_frozen_judge(runner, tmp_path):
    args = runner.parse_args(["--output-dir", str(tmp_path)])
    assert args.model == MODEL
    assert args.reasoning_effort == "none"
    assert args.max_output_tokens == 16384
    assert args.request_rpm == 28
    campaign, qid, calls = make_campaign(runner, tmp_path, shared.responses())
    rows = campaign.run_question(qid)
    assert rows["PG"]["predicted"] == rows["Full_VAR"]["predicted"] == "Alpha, Beta"
    assert rows["VAR_NoVerifier"]["predicted"] == "None"
    assert rows["VAR_NoVerifier"]["experiment_origin"] == NO_VERIFIER_ORIGIN
    assert rows["PG"]["answer_diagnostics"]["fresh_upstream_answers"] == {
        "RSR": "Alpha", "LR": "Alpha, Beta", "SC": "Alpha, Beta", "PG": "Alpha, Beta",
    }
    full = rows["Full_VAR"]["answer_diagnostics"]["quality_review"]
    without = rows["VAR_NoVerifier"]["answer_diagnostics"]["quality_review"]
    assert full["status"] == "vetoed"
    assert without["proposal"] == full["proposal"]
    assert without["proposal_validation"] == full["proposal_validation"]
    assert without["calls"] == []
    assert without["mechanism"]["reused_proposal_calls"] == full["calls"][:1]
    reader = [call for call in calls if call["model"] == MODEL]
    judge = [call for call in calls if call["model"] == "gpt-5.2"]
    assert len(reader) == 6 and len(judge) == 2
    assert all(call["max_completion_tokens"] == 16384 for call in reader)
    assert all("max_tokens" not in call and "temperature" not in call for call in reader)
    assert all(call["reasoning_effort"] == "none" and "extra_body" not in call for call in reader)
    assert all("REFERENCE_ONLY_NOT_FOR_READER" not in str(call) for call in reader)
    assert all(call["max_completion_tokens"] == 512 for call in judge)
    assert all("reasoning_effort" not in call for call in judge)
    assert all("REFERENCE_ONLY_NOT_FOR_READER" in str(call) for call in judge)
    traces = shared.trace_records(tmp_path / "reader_traces")
    assert len(traces) == 6
    assert {trace["response"]["model"] for trace in traces} == {"gpt-5.1-2025-11-13"}


def test_fresh_campaign_replays_disk_checkpoints_without_requests_and_keeps_origin(
    runner, tmp_path
):
    campaign, qid, calls = make_campaign(runner, tmp_path, shared.responses())
    rows = campaign.run_question(qid)
    resumed, resumed_qid, resumed_calls = make_campaign(runner, tmp_path, [])
    assert resumed_qid == qid
    assert resumed.run_question(qid) == rows
    assert len(calls) == 8 and resumed_calls == []
    records = runner.load_records(tmp_path, resumed.identity_sha, resumed.expected)
    assert records["VAR_NoVerifier"][qid]["experiment_origin"] == NO_VERIFIER_ORIGIN
    runner.persist_results(
        tmp_path, resumed.identity, records, resumed.expected,
        "answers_complete", {}, time.monotonic(),
    )
    artifact = json.loads((tmp_path / "VAR_NoVerifier/VAR_NoVerifier_results.json").read_text())
    assert artifact["experiment_metadata"]["experiment_type"] == NO_VERIFIER_ORIGIN
    assert [row["experiment_origin"] for row in artifact["results"]] == [NO_VERIFIER_ORIGIN]
    assert artifact["results"][0]["predicted"] == "None"
    assert resumed_calls == []


def test_verifier_interruption_resume_reuses_successful_upstream_and_proposal(
    runner, tmp_path
):
    responses = shared.responses(verifier_failure=True)
    interrupted, qid, first_calls = make_campaign(runner, tmp_path, responses)
    with pytest.raises(RuntimeError, match="request error"):
        interrupted.run_question(qid)
    assert len(first_calls) == 6
    resumed, _, retry_calls = make_campaign(runner, tmp_path, responses)
    rows = resumed.run_question(qid)
    assert len(retry_calls) == 3  # Only the failed verifier and two Judge requests.
    assert retry_calls[0] == first_calls[5]
    assert rows["Full_VAR"]["predicted"] == "Alpha, Beta"
    assert rows["VAR_NoVerifier"]["predicted"] == "None"
    assert rows["VAR_NoVerifier"]["experiment_origin"] == NO_VERIFIER_ORIGIN
    assert len(shared.trace_records(tmp_path / "reader_traces")) == 6
    assert len(shared.trace_records(tmp_path / "reader_traces/errors")) == 1


@pytest.mark.parametrize("appid,index", [("another-appid", 0), ("2037136333164175449", 1)])
def test_other_credential_selectors_fail_before_bootstrap(
    runner, tmp_path, monkeypatch, appid, index
):
    def forbidden(*args, **kwargs):
        pytest.fail("Unauthorized selectors must not source any credentials")

    monkeypatch.setattr(runner.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="explicitly authorized first"):
        runner.load_authorized_key(tmp_path / "keys.sh", appid, index)


def test_only_first_matching_key_enters_isolated_gpt51_environment(
    runner, tmp_path, monkeypatch
):
    bootstrap = tmp_path / "keys.sh"
    bootstrap.write_text("Not executed: subprocess is mocked")
    first = "offline_2037136333164175449_private"
    output = ("OPENAI_API_KEYS=" + first + ",unselected_offline_key\0").encode()
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=output,
        ),
    )
    monkeypatch.setenv("GPT51_RUN_API_KEYS", "previous")
    monkeypatch.setenv("GPT51_RUN_API_KEY", "previous")
    monkeypatch.setenv("GPT4O_RUN_API_KEY", "separate_gpt4o_sentinel")
    _, fingerprint = runner.load_authorized_key(bootstrap, runner.EXPECTED_APPID, 0)
    assert fingerprint == runner.sha_bytes(first)
    assert runner.os.environ["GPT51_RUN_API_KEYS"] == first
    assert runner.os.environ["GPT51_RUN_API_KEY"] == first
    assert runner.os.environ["GPT4O_RUN_API_KEY"] == "separate_gpt4o_sentinel"
    output = ("OPENAI_API_KEYS=" + first + "," + first + "\0").encode()
    with pytest.raises(ValueError, match="exactly the first"):
        runner.load_authorized_key(bootstrap, runner.EXPECTED_APPID, 0)
