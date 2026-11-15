"""Offline native evidence, shared-stage, budget and transport integrity tests."""

from __future__ import annotations

import base64
import copy
import fcntl
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agents_memory import evimem_trajectory_transfer as method  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "trajectory_transfer_runner_test",
    ROOT / "scripts/run_evimem_trajectory_transfer.py",
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def protocol():
    return {
        "study": method.STUDY,
        "reader_model": "gpt-5.6-sol",
        "reader_response_model": "gpt-5.6-sol-2026-07-09",
        "reasoning_effort": "low",
        "max_output_tokens": 2400,
        "max_additional_calls": 2,
        "baseline_max_format_retries": 1,
        "arms": list(method.ARMS),
    }


def packet(question="Which names are shown?"):
    image = b"synthetic-image-bytes-only"
    text = "State 0 (step 0)\n- URL: example.test\n- Action: click\n- AXTree:\nAlpha Beta"
    messages = [
        {"role": "system", "content": "Native trajectory question format."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64," + base64.b64encode(image).decode(),
                    },
                },
                {"type": "text", "text": question},
                {"type": "text", "text": "## Unverified Retrieval-Agent Analysis\nHint."},
            ],
        },
    ]
    return {
        "case_id": "web:fixture",
        "domain": "web",
        "question": question,
        "messages": messages,
        "native_messages_sha256": method.content_hash(messages),
        "source_catalog": {
            "trajectory:t:state=0": {
                "source_id": "trajectory:t:state=0",
                "trajectory_id": "t",
                "state_index": 0,
                "text": text,
                "message_index": 1,
                "content_indices": [0, 1],
                "image_sha256s": [hashlib.sha256(image).hexdigest()],
            }
        },
    }


def completion(text, finish="stop"):
    return {"text": text, "finish_reason": finish, "refusal": None}


def proposal(local=True, bad_anchor=False):
    value = {
        "decision": "EDIT",
        "reason": "A requested member is absent.",
        "issue": "incomplete_set",
        "evidence_ids": ["trajectory:t:state=0"],
    }
    if local:
        value["edits"] = [{"old": "absent" if bad_anchor else "Alpha", "new": "Alpha and Beta"}]
    else:
        value["answer"] = "Alpha and Beta"
    return json.dumps({"proposal": value})


def scripted(stage, request, *, baseline="Alpha", invalid_first=False):
    if stage.startswith(method.PREFIX + "BASE/"):
        return completion(method.canonical_response(baseline))
    if "/PATCH/" in stage:
        return completion(proposal(bad_anchor=invalid_first and stage.endswith("proposal_1")))
    if "/SELECTIVE_REWRITE/" in stage:
        return completion(proposal(False))
    if stage.endswith("/critique"):
        return completion("The second displayed name is omitted.")
    return completion(method.canonical_response("Alpha and Beta"))


def test_all_requests_preserve_every_original_multimodal_part():
    p = packet()
    saved = copy.deepcopy(p)
    for local in (None, True, False):
        request = method.build_request(
            p, protocol(), "New instruction", {"answer": "Alpha"}, local_edits=local
        )
        assert request["messages"][: len(p["messages"])] == p["messages"]
        assert request["reasoning_effort"] == "low" and request["max_completion_tokens"] == 2400
        assert "temperature" not in request
        assert ("response_format" in request) == (local is not None)
    assert p == saved


def test_routed_shared_patch_and_generic_intermediate_charge_each_arm():
    observed = []

    def execute(stage, request):
        observed.append(stage)
        return scripted(stage, request)

    results = method.run_case(packet(), protocol(), execute)
    assert list(results) == list(method.ARMS)
    assert len(observed) == len(set(observed)) == 7
    assert results["SELECTIVE_PATCH"]["stages"] == results["ALL_PATCH"]["stages"]
    assert results["GENERIC_1"]["stages"] == results["GENERIC_2"]["stages"][:1]
    assert {arm: r["additional_logical_calls"] for arm, r in results.items()} == {
        "BASE": 0,
        "SELECTIVE_PATCH": 1,
        "ALL_PATCH": 1,
        "SELECTIVE_REWRITE": 1,
        "GENERIC_1": 1,
        "GENERIC_2": 2,
        "CRITIQUE_REWRITE": 2,
    }
    assert all(
        r["canonical_response"] == method.canonical_response(r["answer"]) for r in results.values()
    )


def test_unrouted_selective_arms_are_exact_zero_call_baseline():
    observed = []

    def execute(stage, request):
        observed.append(stage)
        return scripted(stage, request)

    results = method.run_case(packet("What is the first name?"), protocol(), execute)
    for arm in ("SELECTIVE_PATCH", "SELECTIVE_REWRITE"):
        assert results[arm]["answer"] == results["BASE"]["answer"] == "Alpha"
        assert results[arm]["stages"] == [] and results[arm]["operation_status"] == "unrouted"
    assert not any("SELECTIVE_REWRITE" in stage for stage in observed)
    assert any("/PATCH/" in stage for stage in observed)


def test_one_invalid_proposal_retry_then_first_valid_stopping():
    calls = []

    def execute(stage, request):
        calls.append((stage, request))
        return scripted(stage, request, invalid_first=True)

    results = method.run_case(packet(), protocol(), execute)
    assert results["SELECTIVE_PATCH"]["additional_logical_calls"] == 2
    second = next(request for stage, request in calls if stage.endswith("PATCH/proposal_2"))
    feedback = json.loads(second["messages"][-1]["content"])["validation_feedback"]
    assert feedback == ["edit_anchor_must_occur_once_and_change"]
    assert all(r["additional_logical_calls"] <= 2 for r in results.values())


def test_native_unknown_route_and_refusal_guards():
    assert method.repair.route_vcr("What color?", "UNKNOWN")
    catalog = packet()["source_catalog"]
    value = json.loads(proposal())
    value["proposal"].update(issue="wrong_fact", edits=[{"old": "UNKNOWN", "new": "Red"}])
    _, checked = method.parse_proposal(completion(json.dumps(value)), "UNKNOWN", catalog, True)
    assert "existing_refusal_needs_actual_answer_not_explanation" in checked["errors"]
    value["proposal"].update(issue="unsupported_abstention")
    _, checked = method.parse_proposal(completion(json.dumps(value)), "UNKNOWN", catalog, True)
    assert checked["valid"] and checked["answer"] == "Red"
    value["proposal"].update(edits=[{"old": "Alpha", "new": "UNKNOWN"}])
    _, checked = method.parse_proposal(completion(json.dumps(value)), "Alpha", catalog, True)
    assert "use_abstain_not_edit_for_rejection" in checked["errors"]


def test_native_sources_only_and_patch_guards_retained():
    p = packet()
    value = json.loads(proposal())
    value["proposal"]["evidence_ids"] = ["retrieval-analysis"]
    _, checked = method.parse_proposal(
        completion(json.dumps(value)), "Alpha", p["source_catalog"], True
    )
    assert "unknown_source_coordinate" in checked["errors"]
    value["proposal"]["evidence_ids"] = ["trajectory:t:state=0"]
    value["proposal"]["issue"] = "missing_qualifier"
    value["proposal"]["edits"][0]["new"] = "Alpha one two three four five six seven"
    _, checked = method.parse_proposal(
        completion(json.dumps(value)), "Alpha", p["source_catalog"], True
    )
    assert "repair_only_the_missing_phrase_at_most_6_new_words" in checked["errors"]


def test_empty_evidence_remains_case_and_cannot_accept_uncited_edit():
    p = packet()
    p["source_catalog"] = {}
    runner._check_packet(p)
    _, checked = method.parse_proposal(completion(proposal()), "Alpha", {}, True)
    assert "unknown_source_coordinate" in checked["errors"]


def test_transport_failure_is_pending_and_does_not_abort_other_controls():
    def execute(stage, request):
        if "/PATCH/" in stage:
            raise method.RequestPendingError("offline")
        return scripted(stage, request)

    results = method.run_case(packet(), protocol(), execute)
    assert results["ALL_PATCH"]["status"] == results["SELECTIVE_PATCH"]["status"] == "pending"
    assert results["GENERIC_2"]["status"] == results["CRITIQUE_REWRITE"]["status"] == "complete"


def _bundle(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    p = packet()
    (data / "inputs.jsonl").write_text(json.dumps(p) + "\n")
    (data / "manifest.json").write_text(
        json.dumps(
            {
                "inputs_sha256": runner.file_sha(data / "inputs.jsonl"),
                "input_count": 1,
            }
        )
    )
    (data / "targets.jsonl").write_text("DO_NOT_READ")
    proto = tmp_path / "protocol.json"
    proto.write_text(json.dumps(protocol()))
    return data, proto, p


def _fake_client(calls):
    def create(**request):
        calls.append(copy.deepcopy(request))
        fmt = request.get("response_format", {}).get("json_schema", {}).get("name")
        instruction = request["messages"][-2 if request["messages"][-1]["role"] == "user" else -1][
            "content"
        ]
        if fmt == "trajectory_patch":
            text = proposal()
        elif fmt == "trajectory_rewrite":
            text = proposal(False)
        elif "Return only the critique" in instruction:
            text = "Add the omitted name."
        else:
            text = r"\boxed{Alpha}"
        return ChatCompletion.model_validate(
            {
                "id": f"offline-{len(calls)}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.6-sol-2026-07-09",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                },
            }
        )

    return SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def test_runner_exact_cache_resume_export_costs_and_no_target_access(tmp_path, monkeypatch):
    data, proto, p = _bundle(tmp_path)
    output = tmp_path / "run"
    calls = []
    monkeypatch.setattr(runner, "make_client", lambda *a, **kw: _fake_client(calls))
    original_open = Path.open

    def safe_open(path, *args, **kwargs):
        if path.name == "targets.jsonl":
            pytest.fail("Inference runner opened targets")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", safe_open)
    assert runner.prepare(data, output, proto)["cases"] == 1
    result = runner.run(output, workers=1)
    assert result["status"] == "complete" and result["result_rows"] == 7
    assert len(calls) == 7
    assert runner.run(output, workers=1)["status"] == "complete" and len(calls) == 7
    rows = runner.read_jsonl(output / "results.jsonl")
    assert all(row["usage"]["calls"] == row["additional_logical_calls"] for row in rows)
    assert all(row["baseline_usage"]["calls"] == 1 for row in rows)
    assert all(request["messages"][:2] == p["messages"] for request in calls)
    assert len(list((output / "physical_traces").rglob("*.json"))) == 7
    next((output / "logical_traces").rglob("*.json")).unlink()
    assert runner.run(output, workers=1)["status"] == "complete" and len(calls) == 7
    assert len(list((output / "logical_traces").rglob("*.json"))) == 7


def test_lock_before_client_and_packet_image_hash_guard(tmp_path, monkeypatch):
    data, proto, p = _bundle(tmp_path)
    output = tmp_path / "run"
    runner.prepare(data, output, proto)
    monkeypatch.setattr(runner, "make_client", lambda *a, **kw: pytest.fail("Premature client"))
    with (output / ".run.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            runner.run(output, bootstrap_gateway=True)
    p["source_catalog"]["trajectory:t:state=0"]["image_sha256s"] = ["wrong"]
    with pytest.raises(ValueError, match="text/image bytes"):
        runner._check_packet(p)


def test_unknown_usage_is_nullable_recursively():
    raw = {
        "usage_complete": True,
        "input_tokens": 3,
        "failed_attempt_usage": {
            "usage_complete": False,
            "calls": 1,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
        },
    }
    guarded = runner._nullable_usage(raw)
    assert guarded["input_tokens"] == 3
    assert guarded["failed_attempt_usage"]["input_tokens"] is None
    assert guarded["failed_attempt_usage"]["observed_partial_token_sums"]["input_tokens"] == 0


def test_baseline_cached_nonusable_final_gets_one_bounded_same_request_retry():
    calls = []

    def execute(stage, request):
        calls.append((stage, request))
        if stage.endswith("BASE/attempt_1"):
            return completion("x" * 8001)
        return scripted(stage, request)

    results = method.run_case(packet(), protocol(), execute)
    baseline = [(stage, req) for stage, req in calls if "/BASE/" in stage]
    assert len(baseline) == 2 and baseline[0][1] == baseline[1][1]
    assert len(results["BASE"]["baseline_stages"]) == 2
    calls.clear()

    def unusable(stage, request):
        calls.append(stage)
        return completion("x" * 8001)

    with pytest.raises(method.RequestPendingError):
        method.run_case(packet(), protocol(), unusable)
    assert calls == [method.PREFIX + "BASE/attempt_1", method.PREFIX + "BASE/attempt_2"]
