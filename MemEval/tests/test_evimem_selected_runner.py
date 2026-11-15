"""Offline selected-study runner checks, including fresh Reader trace accounting."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openai.types.chat import ChatCompletion

from agents_memory import evimem_validation_transport as transport
from agents_memory.checkpoint import content_hash
from agents_memory.evimem_selected_revision import DEFAULT_ARMS as SELECTED_ARMS
from agents_memory.evimem_validation_analysis import _validate_manifest, analyze_run
from agents_memory.evimem_validation_chain import ARMS as LEGACY_ARMS
from agents_memory.evimem_validation_data import write_bundle
from agents_memory.propmem_quality import RESTORE_VERIFY, VERIFY

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "selected_validation_runner", ROOT / "scripts/run_evimem_validation.py"
)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protocol(tmp_path: Path, *, selected: bool) -> Path:
    source = ROOT / "experiments/evimem_validation_gpt5_v1.json"
    if not selected:
        return source
    value = json.loads(source.read_text(encoding="utf-8"))
    value.update(
        study="selected_revision_confirmation_v1",
        name="offline_selected_study_test",
        arms=list(SELECTED_ARMS),
        budgets=[3],
    )
    path = tmp_path / "selected_protocol.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _bundle(tmp_path: Path, protocol: Path) -> Path:
    inputs: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    for index in range(2):
        inputs.append({
            "case_id": f"case_{index}",
            "group_id": f"conversation_{index}",
            "question": "Which books has Alice written?",
            "question_date": "2026-01-01",
            "conversation": {
                "speaker_a": "Alice",
                "speaker_b": "Bob",
                "session_1": [
                    {"speaker": "Alice", "text": "I wrote Alpha and Beta.", "dia_id": "D1:1"},
                    {"speaker": "Bob", "text": "I have never written a book.", "dia_id": "D1:2"},
                ],
                "session_1_date_time": "2025-12-01",
            },
            "upstream": {"SC": "Alpha", "PG": "None"},
        })
        targets.append({
            "case_id": f"case_{index}",
            "reference": "PRIVATE_GOLD Alpha and Beta",
            "category": 1,
            "native_id": f"native-{index}",
        })
    manifest = {
        "mode": "raw-locomo",
        "input_count": 2,
        "group_count": 2,
        "protocol_sha256": _sha(protocol),
        "freshness": "development",
        "freshness_gate_passed": False,
        "frozen_upstream": None,
    }
    path = tmp_path / "data"
    write_bundle(path, inputs, targets, manifest)  # type: ignore[no-untyped-call]
    return path


def _args(data: Path, protocol: Path, output: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        data=data,
        protocol=protocol,
        output=output,
        limit=None,
        budgets=None,
        arms=None,
        workers=1,
        rpm=60,
        require_fresh=False,
    )


def _edit() -> dict[str, Any]:
    return {
        "decision": "EDIT",
        "reason": "Add the missing book.",
        "issue": "incomplete_set",
        "evidence_ids": ["D1:1"],
        "edits": [{"old": "Alpha", "new": "Alpha, Beta"}],
    }


def _accept() -> dict[str, Any]:
    return {
        "verdict": "ACCEPT",
        "premise": "SUPPORTED",
        "reason": "Alice states both books.",
        "evidence_ids": ["D1:1"],
        "checks": dict.fromkeys((
            "evidence_supports_answer", "answers_required_information",
            "preserves_supported_information", "no_unnecessary_additions",
            "substantive_repair",
        ), True),
        "comparison": {
            "original_already_answers": False,
            "question_requires": "Alice's books",
            "missing_or_wrong_in_original": "Beta",
            "revision_repairs": "Both books",
        },
    }


def _client_spy() -> tuple[Any, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []

    def create(**request: Any) -> ChatCompletion:
        requests.append(request)
        prompt = request["messages"][0]["content"]
        if "You are evaluating a memory retrieval system" in prompt:
            payload: dict[str, Any] = {
                "relevant": 1, "complete": 1, "accurate": 1, "explanation": "supported",
            }
        elif "Critique the current answer against" in prompt:
            payload = {"critique": "The answer should include both books."}
        elif RESTORE_VERIFY in prompt or VERIFY in prompt:
            payload = _accept()
        elif "frozen_PG_answer" in prompt:
            payload = {"answer": "Alpha, Beta", "reason": "Both books are in the source."}
        else:
            payload = _edit()
        return ChatCompletion.model_validate({
            "id": f"offline-{len(requests)}",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.2-2025-12-11",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(payload)},
            }],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        })

    client = SimpleNamespace(
        max_retries=0,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    return client, requests


def test_plan_has_zero_api_calls_and_legacy_study_stays_eight_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected_protocol = _protocol(tmp_path, selected=True)
    selected_data = _bundle(tmp_path, selected_protocol)
    monkeypatch.setattr(
        transport, "make_client", lambda *a, **k: pytest.fail("plan constructed an API client")
    )
    selected_args = _args(selected_data, selected_protocol)
    selected_plan = runner.plan(selected_args)
    assert selected_plan["status"] == "plan_only_no_api_calls"
    assert selected_plan["arms"] == list(SELECTED_ARMS)
    assert selected_plan["budgets"] == [3]
    assert selected_plan["judge_call_upper_bound"] == 2 * 6
    assert selected_plan["reader_call_bound_without_sharing_per_case_by_budget"] == {"3": 12}

    legacy_protocol = _protocol(tmp_path, selected=False)
    legacy_data = _bundle(tmp_path / "legacy", legacy_protocol)
    legacy_plan = runner.plan(_args(legacy_data, legacy_protocol))
    assert legacy_plan["arms"] == list(LEGACY_ARMS)
    assert legacy_plan["budgets"] == [1, 3, 7]
    assert legacy_plan["judge_call_upper_bound"] == 2 * 8 * 3

    selected_manifest, selected_config, selected_rows = runner.load_inputs(
        selected_data, selected_protocol
    )
    selected_identity = runner.make_identity(
        selected_manifest, selected_config, selected_rows, selected_args
    )
    assert _validate_manifest({
        "identity": selected_identity,
        "identity_sha256": content_hash(selected_identity),
    })["final_arm"] == "NO_VAR_DIRECT"
    selected_identity["arms"] = list(LEGACY_ARMS)
    with pytest.raises(ValueError, match="identity.arms must contain exactly"):
        _validate_manifest({"identity": selected_identity,
                            "identity_sha256": content_hash(selected_identity)})

    legacy_manifest, legacy_config, legacy_rows = runner.load_inputs(
        legacy_data, legacy_protocol
    )
    legacy_identity = runner.make_identity(
        legacy_manifest, legacy_config, legacy_rows,
        _args(legacy_data, legacy_protocol),
    )
    assert _validate_manifest({
        "identity": legacy_identity,
        "identity_sha256": content_hash(legacy_identity),
    })["final_arm"] == "VAR_AR_VCR"
    legacy_identity["arms"] = list(SELECTED_ARMS)
    with pytest.raises(ValueError, match="identity.arms must contain exactly"):
        _validate_manifest({"identity": legacy_identity,
                            "identity_sha256": content_hash(legacy_identity)})


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"arms": [arm for arm in SELECTED_ARMS if arm != "VAR_AR_VCR"]},
         "all declared arms"),
        ({"arms": [arm for arm in SELECTED_ARMS if arm != "PG"]},
         "shared SC and PG"),
        ({"budgets": [1]}, "frozen budget three"),
        ({"budgets": [1, 3]}, "frozen budget three"),
        ({"arms": list(SELECTED_ARMS) + ["VAR"]}, "Invalid or duplicate"),
    ],
)
def test_selected_overrides_cannot_drop_baselines_or_change_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    override: dict[str, Any], message: str,
) -> None:
    protocol = _protocol(tmp_path, selected=True)
    data = _bundle(tmp_path, protocol)
    monkeypatch.setattr(
        transport, "make_client", lambda *a, **k: pytest.fail("invalid plan used API")
    )
    args = _args(data, protocol)
    for key, value in override.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        runner.plan(args)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"arms": list(SELECTED_ARMS[:-1])}, "all six arms"),
        ({"budgets": [1, 3]}, "budget three"),
        ({"study": "unregistered"}, "Unregistered experiment study"),
    ],
)
def test_protocol_registration_rejects_changed_selected_study(
    tmp_path: Path, change: dict[str, Any], message: str,
) -> None:
    path = _protocol(tmp_path, selected=True)
    protocol = json.loads(path.read_text())
    protocol.update(change)
    with pytest.raises(ValueError, match=message):
        runner.registered_arms(protocol)


def test_mock_generate_score_analysis_resume_and_gold_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = _protocol(tmp_path, selected=True)
    data = _bundle(tmp_path, protocol)
    output = tmp_path / "run"
    args = _args(data, protocol, output)
    client, calls = _client_spy()
    monkeypatch.setattr(transport, "make_client", lambda *a, **k: client)
    original_open = Path.open

    def no_gold(path: Path, *a: Any, **k: Any) -> Any:
        if path.name == "targets.jsonl":
            pytest.fail("Generation opened private scoring labels")
        return original_open(path, *a, **k)

    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", no_gold)
        generated = runner.generate(args)
    assert generated["status"] == "generated"
    inference_calls = len(calls)
    assert inference_calls > 0
    assert all("PRIVATE_GOLD" not in json.dumps(request) for request in calls)

    rows = runner.read_jsonl(output / "results.jsonl")
    assert len(rows) == 2 * len(SELECTED_ARMS)
    assert {row["arm"] for row in rows} == set(SELECTED_ARMS)
    assert all(row["budget_calls"] == 3 for row in rows)
    selected_rows = [row for row in rows if row["arm"] == "NO_VAR_DIRECT"]
    assert len(selected_rows) == 2
    assert all(row["answer"] == "Alpha, Beta" for row in selected_rows)
    assert all(row["reader_usage"]["calls"] == 2 for row in selected_rows)
    assert all(row["reader_usage"]["usage_complete"] for row in selected_rows)
    for row in selected_rows:
        case_id = row["case_id"]
        assert all(stage.startswith("NO_VAR_DIRECT/") for stage in row["stages"])
        assert all(stage.startswith("NO_VAR_DIRECT/")
                   for stage in row["diagnostics"]["stage_diagnostics"])
        records = [record for stage in row["diagnostics"]["stage_diagnostics"].values()
                   for record in stage["request_records"]]
        assert len(records) == row["reader_usage"]["calls"]
        assert all(record["stage"].startswith("NO_VAR_DIRECT/") for record in records)
        trace = transport.usage_for_stages(  # type: ignore[no-untyped-call]
            output, case_id, ["budget_3/NO_VAR_DIRECT/"]
        )
        assert trace["calls"] == row["reader_usage"]["calls"]
        assert trace["usage_complete"]
        assert trace["input_tokens"] == 20 * row["reader_usage"]["calls"]
    all_trace_stages = [
        json.loads(path.read_text())["metadata"]["stage"]
        for path in (output / "physical_traces").rglob("*.json")
    ]
    assert any(stage.startswith("budget_3/NO_VAR_DIRECT/") for stage in all_trace_stages)
    assert any(stage.startswith("budget_3/AR_AFTER_VAR/") for stage in all_trace_stages)
    assert len(all_trace_stages) == inference_calls

    runner.generate(args)
    assert len(calls) == inference_calls
    runner.score(args)
    judged_calls = len(calls)
    assert judged_calls > inference_calls
    report = analyze_run(output, bootstrap_draws=51, seed=9)
    assert report["status"] == "complete"
    assert report["coverage"]["complete_rows"] == 12
    assert report["identity"]["arms"] == list(SELECTED_ARMS)
    comparisons = report["by_budget"]["3"]["final_vs_baselines"]
    assert set(comparisons) == set(SELECTED_ARMS) - {"NO_VAR_DIRECT"}
    assert all(value["candidate"] == "NO_VAR_DIRECT" for value in comparisons.values())
    scores_hash = _sha(output / "scores.jsonl")
    physical_hash = _sha(output / "physical_usage.json")
    runner.score(args)
    runner.generate(args)
    assert len(calls) == judged_calls
    assert _sha(output / "scores.jsonl") == scores_hash
    assert _sha(output / "physical_usage.json") == physical_hash
