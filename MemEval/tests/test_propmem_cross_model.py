"""Offline integration checks for the actual frozen Reader/review pipeline."""

import copy
import gzip
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_profiles import CompletionBehavior
from agents_memory.propmem_retrieval import A3_RAW_SESSIONS_ADJACENT_RETRIEVAL


@pytest.fixture(scope="module")
def runner():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "cross_model_runner_test", scripts / "run_propmem_cross_model.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def context(runner, directory, *, initial_answer="Alpha"):
    qa = {
        "question": "Which books has Alice written?",
        "answer": "REFERENCE_ONLY_NOT_FOR_READER",
        "category": 4,
    }
    qid = f"conversation:0:{content_hash(qa)}"
    expected = {qid: {"sample_id": "conversation", "question_id": qid, **qa}}
    behavior = CompletionBehavior(500, True, None, retry_delays=(0,), require_json_answer=True)
    system = PropMemSystem(
        embedding_client=object(),
        use_propositions=False,
        use_clustering=False,
        answer_behavior=behavior,
        retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL,
    )
    system.entity_names = ["Alice", "Bob"]
    source = RawSession(
        "session_1",
        0,
        "1 January, 2024",
        (RawTurn(0, "Alice", "I wrote Alpha and Beta.", "D1:1"),),
    )
    system.raw_sessions = {source.session_id: source}
    navigation = {
        "questions": {
            qid: {
                "sample_id": "conversation",
                "question": qa["question"],
                "selected_session_ids": ["session_1"],
                "seed_session_ids": ["session_1"],
            }
        }
    }
    args = SimpleNamespace(
        output_dir=directory,
        model="gpt-5.6-sol",
        judge_model="gpt-5.2",
        reasoning_effort="low",
        max_output_tokens=16384,
    )
    identity = {"run_id": "offline_fresh_sol", "model": args.model, "source": "frozen"}
    return args, identity, expected, {"conversation": system}, navigation, behavior, qid


def responses(*, verifier_failure=False):
    values = [
        {"answer": "Alpha", "reasoning": "The source states this."},
        {
            "answer": "Alpha, Beta",
            "decision": "update",
            "reason": "Restore the second item.",
            "changes": [{"item": "Beta", "source_ids": ["D1:1"]}],
        },
        {"answer": "Alpha, Beta", "decision": "keep", "support": [], "reason": "Both books fit."},
        {"decision": "KEEP", "status": "INSUFFICIENT", "reason": "No established conflict."},
        {
            "decision": "ABSTAIN",
            "issue": "false_premise",
            "evidence_ids": ["D1:1"],
            "reason": "A proposal for independent checking.",
        },
    ]
    if verifier_failure:
        values.append(TimeoutError("offline simulated interruption"))
    values.extend(
        [
            {"verdict": "REJECT", "reason": "The original source supports the answer."},
            {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "Offline Judge."},
            {"relevant": 0, "complete": 0, "accurate": 0, "explanation": "Offline refusal grade."},
        ]
    )
    return values


def fake_client(values):
    calls = []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if not values:
            pytest.fail("Unexpected model request after exhausting the frozen fake responses")
        value = values.pop(0)
        if isinstance(value, Exception):
            raise value
        return ChatCompletion.model_validate(
            {
                "id": f"offline-{len(calls)}",
                "object": "chat.completion",
                "created": 1,
                "model": kwargs["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(value)},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def trace_records(path):
    records = []
    for item in path.glob("*.json.gz"):
        with gzip.open(item, "rt", encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def make_campaign(runner, tmp_path, values):
    args, identity, expected, systems, navigation, behavior, qid = context(runner, tmp_path)
    client, calls = fake_client(values)
    campaign = runner.Campaign(args, identity, expected, systems, navigation, behavior, client)
    return campaign, qid, calls


def test_full_pipeline_uses_fresh_upstream_answers_and_same_frozen_proposal(runner, tmp_path):
    campaign, qid, calls = make_campaign(runner, tmp_path, responses())
    rows = campaign.run_question(qid)
    assert rows["PG"]["predicted"] == rows["Full_VAR"]["predicted"] == "Alpha, Beta"
    assert rows["VAR_NoVerifier"]["predicted"] == "None"
    upstream = rows["PG"]["answer_diagnostics"]["fresh_upstream_answers"]
    assert upstream == {
        "RSR": "Alpha",
        "LR": "Alpha, Beta",
        "SC": "Alpha, Beta",
        "PG": "Alpha, Beta",
    }
    assert 'Existing answer: "Alpha"' in calls[1]["messages"][0]["content"]
    assert 'Earlier draft: "Alpha"' in calls[2]["messages"][0]["content"]
    assert 'Current answer: "Alpha, Beta"' in calls[2]["messages"][0]["content"]
    assert '"candidate": "Alpha, Beta"' in calls[3]["messages"][0]["content"]
    assert '"candidate": "Alpha, Beta"' in calls[4]["messages"][0]["content"]
    full = rows["Full_VAR"]["answer_diagnostics"]["quality_review"]
    without = rows["VAR_NoVerifier"]["answer_diagnostics"]["quality_review"]
    assert full["status"] == "vetoed"
    assert without["proposal"] == full["proposal"]
    assert without["proposal_validation"] == full["proposal_validation"]
    assert without["calls"] == []
    assert without["mechanism"]["reused_proposal_calls"] == full["calls"][:1]
    reader = [r for r in calls if r["model"] == "gpt-5.6-sol"]
    judge = [r for r in calls if r["model"] == "gpt-5.2"]
    assert len(reader) == 6 and len(judge) == 2  # Identical PG/VAR share a Judge request.
    assert all("REFERENCE_ONLY_NOT_FOR_READER" not in str(r) for r in reader)
    assert all("REFERENCE_ONLY_NOT_FOR_READER" in str(r) for r in judge)
    assert all(
        r["max_completion_tokens"] == 16384 and r["reasoning_effort"] == "low" for r in reader
    )
    assert all(r["max_completion_tokens"] == 512 and "reasoning_effort" not in r for r in judge)
    assert len(trace_records(tmp_path / "reader_traces")) == 6
    assert len(trace_records(tmp_path / "judge_traces")) == 2
    assert campaign.run_question(qid) == rows
    assert len(calls) == 8


def test_verifier_transport_retry_preserves_successful_proposal_and_all_upstream_answers(
    runner, tmp_path
):
    campaign, qid, calls = make_campaign(runner, tmp_path, responses(verifier_failure=True))
    with pytest.raises(RuntimeError, match="request error"):
        campaign.run_question(qid)
    assert len(calls) == 6
    stem = runner.sha_bytes(qid)
    assert (tmp_path / "stage_checkpoints/PG" / f"{stem}.json").exists()
    assert not (tmp_path / "stage_checkpoints/Full_VAR" / f"{stem}.json").exists()
    rows = campaign.run_question(qid)
    assert rows["Full_VAR"]["predicted"] == "Alpha, Beta"
    assert rows["VAR_NoVerifier"]["predicted"] == "None"
    assert len(calls) == 9  # Only failed verifier retried; no second proposal/Reader pass.
    assert calls[5] == calls[6]
    assert len(trace_records(tmp_path / "reader_traces")) == 6
    assert len(trace_records(tmp_path / "reader_traces/errors")) == 1


def test_existing_reader_refusal_protects_list_route_without_old_answer_injection(runner, tmp_path):
    campaign, qid, calls = make_campaign(
        runner,
        tmp_path,
        [
            {"answer": "None", "reasoning": "Insufficient source."},
            {"relevant": 0, "complete": 0, "accurate": 0, "explanation": "Offline refusal grade."},
        ],
    )
    rows = campaign.run_question(qid)
    assert {r["predicted"] for r in rows.values()} == {"None"}
    assert len(calls) == 2
    assert rows["PG"]["answer_diagnostics"]["targeted_route"] is None
    assert rows["Full_VAR"]["answer_diagnostics"]["quality_review"]["calls"] == []


def test_foreign_generation_checkpoint_fails_before_new_model_request(runner, tmp_path):
    campaign, qid, calls = make_campaign(runner, tmp_path, [])
    path = tmp_path / "stage_checkpoints/RSR" / f"{runner.sha_bytes(qid)}.json"
    runner.checkpoints.checkpoint(
        path, "old-gpt-mini-identity", qid, {"answer": "OLD_READER_ANSWER", "diagnostics": {}}
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        campaign.run_question(qid)
    assert calls == []


def test_result_artifacts_preserve_full_denominator_and_support_existing_analysis(runner, tmp_path):
    campaign, qid, calls = make_campaign(runner, tmp_path, responses())
    rows = campaign.run_question(qid)
    analysis = runner.mechanism.a20.a19.paired  # Same standard runner aggregate.
    expected = list(campaign.expected.values())
    missing = {**expected[0], "question_id": "conversation:1:missing"}
    summary = analysis.summarize([rows["PG"]], [*expected, missing])
    assert summary["n_questions"] == 2 and summary["n_recorded"] == 1
    assert summary["failure_zero_judge_mean"] == 0.5
    scorer = runner.mechanism.a20.a19.ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
    spec = importlib.util.spec_from_file_location("cross_model_analysis_test", scorer)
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
