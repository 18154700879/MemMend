"""Offline native transfer: exact inputs, guards, cap, replay and score isolation."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion
from test_evimem_direct_ablation import BEHAVIOR, KEEP, MODEL, QUESTION, edit
from test_evimem_direct_ablation import system as direct_system

from agents_memory import evimem_source_edit_factorial as factorial
from agents_memory import native_editor_20261115 as native
from agents_memory import sol_improvement as repair
from agents_memory.checkpoint import content_hash

PATH = Path(__file__).resolve().parents[1] / "scripts/run_native_editor_20261115.py"
SPEC = importlib.util.spec_from_file_location("native_runner_under_test", PATH)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
system = direct_system


def factory(responses):
    queue, requests = list(responses), []

    def bind(stage):
        def create(**request):
            requests.append((stage, copy.deepcopy(request)))
            assert queue, "Unexpected request beyond fixed proposals"
            value = queue.pop(0)
            if isinstance(value, Exception):
                raise value
            return ChatCompletion.model_validate(
                {
                    "id": "offline",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-5.6-sol-2026-07-09",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": json.dumps(value)},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 3,
                        "total_tokens": 14,
                        "completion_tokens_details": {"reasoning_tokens": 1},
                    },
                }
            )

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, requests


def run(system, client, candidate="Alpha", **kwargs):
    return native.run_native_edit_arms(
        system, kwargs.pop("question", QUESTION), candidate, client, MODEL, BEHAVIOR, **kwargs
    )


def rewrite(answer="Alpha, Beta", source="D1:1", issue="incomplete_set"):
    return {
        "decision": "EDIT",
        "reason": "Missing book",
        "issue": issue,
        "evidence_ids": [source],
        "answer": answer,
    }


def test_four_arms_share_exact_native_pool_without_ar_or_verification(system, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("AR must never be invoked, even as a zero-call no-op")

    monkeypatch.setattr(repair, "run_ar", forbidden)
    client, requests = factory([edit(), rewrite()])
    result = run(system, client)
    assert tuple(result) == native.ARMS
    assert len(requests) == 2  # Selected/ungated patch share their actual draw.
    assert result["native"]["answer"] == "Alpha"
    for arm in native.EDIT_ARMS:
        assert result[arm]["answer"] == "Alpha, Beta"
        assert result[arm]["diagnostics"]["ar_calls"] == 0
        assert result[arm]["diagnostics"]["verifier_calls"] == 0
        assert result[arm]["diagnostics"]["logical_calls"] == 1
    assert result[native.ARMS[1]]["stages"] == result[native.ARMS[2]]["stages"]
    contexts = []
    for stage, request in requests:
        assert "AR" not in stage and "VERIFY" not in stage
        assert request["max_completion_tokens"] == 2400
        text = request["messages"][0]["content"]
        payload = json.loads(text.split("\n\nINPUT\n")[1])
        assert payload["candidate"] == payload["previous_candidate"] == "Alpha"
        assert payload["enabled_operations"] == ["EDIT"]
        contexts.append(text.split("\n\nREVIEW INSTRUCTIONS")[0])
    assert contexts[0] == contexts[1]


@pytest.mark.parametrize(
    "candidate,question,expected_calls",
    [
        ("Alice", "Who wrote Alpha?", 1),  # Ungated only.
        ("No.", QUESTION, 0),  # Explicit negative remains protected.
        ("None", QUESTION, 2),  # Same abstention route for patch and rewrite.
        ("Alpha", QUESTION, 2),
    ],
)
def test_gate_and_explicit_negative_guards(system, candidate, question, expected_calls):
    client, requests = factory([KEEP] * expected_calls)
    result = run(system, client, candidate=candidate, question=question)
    assert len(requests) == expected_calls
    assert all(x["answer"] == candidate for x in result.values())


def test_patch_exactly_matches_frozen_direct_payload(system):
    old_client, old_requests = factory([edit()])
    answer, _ = repair.run_vcr(
        system,
        QUESTION,
        "Alpha",
        "Alpha",
        old_client("old"),
        MODEL,
        BEHAVIOR,
        verify_edit=False,
        apply_route=True,
        enforce_edit_addition_limits=True,
    )
    client, requests = factory([edit()])
    result = run(system, client, arms=("native_selective_patch",))
    assert result["native_selective_patch"]["answer"] == answer
    assert [x[1] for x in requests] == [x[1] for x in old_requests]


def test_rewrite_exactly_matches_frozen_factorial_payload(system):
    old_client, old_requests = factory([rewrite()])
    answer, _ = factorial.run_factorial_edit(
        system,
        QUESTION,
        "Alpha",
        "Alpha",
        old_client("old"),
        MODEL,
        BEHAVIOR,
        require_sources=True,
        local_edits=False,
    )
    client, requests = factory([rewrite()])
    result = run(system, client, arms=("native_selective_rewrite",))
    assert result["native_selective_rewrite"]["answer"] == answer
    assert [x[1] for x in requests] == [x[1] for x in old_requests]


@pytest.mark.parametrize(
    "arm,bad",
    [
        ("native_selective_patch", edit(source="missing")),
        ("native_selective_patch", edit(old="not-present")),
        (
            "native_selective_patch",
            edit(
                new="Alpha one two three four five six seven eight nine", issue="missing_qualifier"
            ),
        ),
        ("native_selective_rewrite", rewrite(source="missing")),
        ("native_selective_rewrite", rewrite(answer="None")),
        ("native_selective_rewrite", rewrite(issue="unknown")),
    ],
)
def test_frozen_guards_reject_after_exactly_two_proposals(system, arm, bad):
    client, requests = factory([bad, bad])
    result = run(system, client, arms=(arm,))[arm]
    assert result["answer"] == "Alpha" and len(requests) == 2
    diag = next(iter(result["diagnostics"]["stage_diagnostics"].values()))
    assert diag["status"] == "invalid_proposal"


def test_rewrite_retains_factorial_locality_difference(system):
    answer = "Alpha one two three four five six seven eight nine ten"
    client, requests = factory([rewrite(answer, issue="missing_qualifier")])
    result = run(system, client, arms=("native_selective_rewrite",))
    assert result["native_selective_rewrite"]["answer"] == answer
    assert len(requests) == 1


def test_transport_error_is_incomplete_not_a_scored_keep(system, tmp_path):
    client, requests = factory([TimeoutError("SECRET")])
    with pytest.raises(native.StageIncomplete):
        run(
            system,
            client,
            arms=("native_selective_patch",),
            stage_store=runner.stage_store(tmp_path, "propmem", "case_1"),
        )
    assert len(requests) == 1
    assert not list((tmp_path / "stages").rglob("*.json"))
    failures = list((tmp_path / "failures").rglob("*.json"))
    assert len(failures) == 1 and "SECRET" not in failures[0].read_text()


def test_restart_replays_saved_payloads_and_does_not_issue_requests(system, tmp_path):
    store = runner.stage_store(tmp_path, "propmem", "case_1")
    client, requests = factory([edit(), rewrite()])
    before = run(system, client, stage_store=store)
    client2, after_requests = factory([])
    after = run(system, client2, stage_store=store)
    assert after == before and len(requests) == 2 and after_requests == []


@pytest.mark.parametrize("field", ["request_sha256", "answer", "evidence"])
def test_replay_rejects_resealed_tampering(system, tmp_path, field):
    store = runner.stage_store(tmp_path, "propmem", "case_1")
    client, _ = factory([edit()])
    run(system, client, stage_store=store, arms=("native_selective_patch",))
    path = next((tmp_path / "stages").rglob("*.json"))
    checkpoint = runner.READ(path)
    if field == "request_sha256":
        checkpoint["value"]["diagnostics"]["request_records"][0][field] = "wrong"
    elif field == "answer":
        checkpoint["value"]["answer"] = "An unrelated answer"
    else:
        checkpoint["value"]["diagnostics"]["proposal_validation"]["evidence"] = []
    runner.WRITE(path, checkpoint)
    with pytest.raises(ValueError):
        run(system, factory([])[0], stage_store=store, arms=("native_selective_patch",))


def test_case_identity_includes_exact_native_answer_and_evidence(system, tmp_path):
    store = runner.stage_store(tmp_path, "propmem", "case_1")
    run(system, factory([KEEP])[0], stage_store=store, arms=("native_selective_patch",))
    changed, requests = factory([KEEP])
    run(system, changed, candidate="Alpha ", stage_store=store, arms=("native_selective_patch",))
    assert len(requests) == 1  # Whitespace is not normalized for generation reuse.
    assert len(list((tmp_path / "stages").rglob("*.json"))) == 2


def test_native_snapshot_allowlist_excludes_source_reader_and_labels(monkeypatch):
    conversation = {
        "speaker_a": "Alice",
        "speaker_b": "Bob",
        "session_1": [{"speaker": "Alice", "text": "Alpha", "dia_id": "D1:1"}],
        "session_1_date_time": "1 January, 2024",
    }
    records = runner.old.records_from_conversation(conversation)
    view = runner.old.build_system(conversation, runner.old.BEHAVIOR)
    evidence = view._serialize_raw_sessions(
        sorted(view.raw_sessions.values(), key=lambda s: s.session_index)
    )
    item = {
        "case_id": "case_1",
        "conversation_id": "conv-1",
        "group_id": "group_1",
        "question": QUESTION,
    }
    state = {
        **item,
        "system": "propmem",
        "status": "complete",
        "answers": {
            a: {"answer": "Alpha" if a == "native" else "LEAKED_SOURCE_READER"}
            for a in runner.old.ARMS
        },
        "original_source_ids": [records[0]["source_id"]],
        "reference": "LEAKED_LABEL",
        "expanded_evidence": {
            "sha256": content_hash(evidence),
            "characters": len(evidence),
            "original_records": 1,
        },
    }
    value = runner._native_input(item, "propmem", state, records, view)
    assert value["native_answer"] == "Alpha"
    assert "LEAKED" not in json.dumps(value)
    assert set(value) == {
        *item,
        "system",
        "native_answer",
        "native_answer_sha256",
        "original_source_ids",
        "evidence_sha256",
        "evidence_characters",
    }


@pytest.mark.parametrize("field", ["case_id", "question", "answer", "target", "protocol"])
def test_score_reuse_rejects_any_full_identity_mismatch(tmp_path, field):
    protocol = {"source_run": str(tmp_path)}
    original = {
        "case_id": "case_1",
        "question": "Q",
        "answer": "A",
        "target": {"case_id": "case_1"},
        "protocol": {"prompt": "fixed"},
    }
    key = content_hash([original["case_id"], original["answer"]])
    runner.WRITE(
        tmp_path / "score_cache" / f"{key}.json",
        {"identity": original, "score": {}, "provenance": {}},
    )
    changed = copy.deepcopy(original)
    changed[field] = {"changed": True} if field in {"target", "protocol"} else "different"
    assert runner.SourceScores(protocol).lookup(changed, "conv-1") is None


def test_preceding_campaign_barrier_has_no_side_effect_or_model_call(tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(runner.completion, "campaign_snapshot", lambda path: nullcontext())
    monkeypatch.setattr(runner.completion, "completion_evidence", lambda path: None)
    with pytest.raises(native.StageIncomplete):
        runner.require_base_complete({"source_run": str(tmp_path)})
    assert list(tmp_path.iterdir()) == []


def test_lifecycle_lock_excludes_duplicate_scorer_and_generator(tmp_path):
    with runner.locked(tmp_path / ".lifecycle.lock"):
        with pytest.raises(BlockingIOError):
            with runner.locked(tmp_path / ".lifecycle.lock"):
                pass


def test_missing_prepared_status_is_read_only_and_false(tmp_path):
    assert runner.status(tmp_path) == {
        "prepared": False,
        "generation_complete": False,
        "scoring_complete": False,
        "analysis_complete": False,
        "run_dir": str(tmp_path),
        "counts": {},
        "errors": [],
    }
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def tiny_campaign(tmp_path, monkeypatch):
    """A complete two-question source fixture and real filesystem/transport cache."""
    from contextlib import nullcontext

    import evimem_gateway_runtime

    from agents_memory import external_baseline_transport as transport

    source, output = tmp_path / "source", tmp_path / "new"
    monkeypatch.setattr(runner, "EXPECTED", 2)
    monkeypatch.setattr(runner, "EXPECTED_CONVERSATIONS", 2)
    monkeypatch.setattr(runner, "EXPECTED_BINDINGS", 24)
    monkeypatch.setattr(runner, "source_files", lambda: {"offline_source": "fixed"})
    monkeypatch.setattr(evimem_gateway_runtime, "bootstrap", lambda: None)
    monkeypatch.setattr(transport._GlobalPacer, "wait", lambda self: None)
    monkeypatch.setattr(runner.completion, "campaign_snapshot", lambda path: nullcontext())
    monkeypatch.setattr(
        runner.completion,
        "completion_evidence",
        lambda path: {
            "case_files_sha256": "frozen_case_index",
            "analysis_sha256": runner.SHA(source / "analysis/summary.json"),
        },
    )
    conversations, manifest = {}, []
    targets = []
    for i in range(2):
        cid = f"conv-{i}"
        conv = {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1": [
                {"speaker": "Alice", "text": "I wrote Alpha and Beta.", "dia_id": "D1:1"}
            ],
            "session_1_date_time": "1 January, 2024",
        }
        conversations[cid] = conv
        item = {
            "case_id": f"case_{i}",
            "conversation_id": cid,
            "group_id": f"group_{i}",
            "question": QUESTION,
        }
        manifest.append(item)
        targets.append(
            {
                "case_id": item["case_id"],
                "reference": "Alpha and Beta",
                "category": 1,
                "native_id": f"native_{i}",
            }
        )
        runner.WRITE(
            source / "inputs" / f"{cid}.json", {"conversation_id": cid, "conversation": conv}
        )
        original, records = (
            runner.old.build_system(conv, runner.old.BEHAVIOR),
            runner.old.records_from_conversation(conv),
        )
        evidence = original._serialize_raw_sessions(
            sorted(original.raw_sessions.values(), key=lambda s: s.session_index)
        )
        for system_name in runner.SYSTEMS:
            runner.WRITE(
                source / "cases" / system_name / f"{item['case_id']}.json",
                {
                    **item,
                    "system": system_name,
                    "status": "complete",
                    "answers": {
                        arm: {
                            "answer": "Alpha" if arm == "native" else "DO_NOT_LEAK",
                            "request_ids": [],
                        }
                        for arm in runner.old.ARMS
                    },
                    "original_source_ids": [r["source_id"] for r in records],
                    "expanded_evidence": {
                        "sha256": content_hash(evidence),
                        "characters": len(evidence),
                        "original_records": len(records),
                    },
                },
            )
    target_path = tmp_path / "targets.jsonl"
    target_path.write_text("".join(json.dumps(x) + "\n" for x in targets))
    monkeypatch.setattr(runner.old, "TARGETS", target_path)
    protocol = {
        "case_manifest": manifest,
        "systems": list(runner.SYSTEMS),
        "transport": transport.DEFAULTS,
        "target_sha256": runner.SHA(target_path),
        "input_sha256": "offline",
        "conversation_sha256": {k: content_hash(v) for k, v in conversations.items()},
    }
    runner.WRITE(source / "protocol.json", protocol)
    runner.WRITE(
        source / "analysis/summary.json",
        {
            "frozen_propmem_ingestion": {
                "status": "recorded_cache_cost",
                "extraction_cached_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            }
        },
    )
    transport.SharedGateway(source / "transport", protocol["transport"])
    monkeypatch.setattr(runner.old, "load_protocol", lambda path: copy.deepcopy(protocol))
    calls = []

    def make_client(role, model, requests_per_minute):
        def create(**request):
            calls.append(copy.deepcopy(request))
            assert "DO_NOT_LEAK" not in json.dumps(request)
            judge = request["model"] == "gpt-5.2"
            value = (
                {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "offline"}
                if judge
                else KEEP
            )
            return ChatCompletion.model_validate(
                {
                    "id": "offline",
                    "object": "chat.completion",
                    "created": 1,
                    "model": transport.DEFAULTS[
                        "judge_response_model" if judge else "reader_response_model"
                    ],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": json.dumps(value)},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 3,
                        "total_tokens": 14,
                        "completion_tokens_details": {"reasoning_tokens": 0 if judge else 1},
                    },
                }
            )

        return SimpleNamespace(
            max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

    monkeypatch.setattr(transport, "make_client", make_client)
    return source, output, calls


def test_full_offline_prepare_run_score_resume_analyze_and_strict_status(tiny_campaign):
    source, output, calls = tiny_campaign
    assert runner.prepare(output, source)["prepared"]
    assert calls == [] and runner.status(output)["generation_complete"] is False
    generated = runner.run_generation(output, workers=2)
    assert generated["errors"] == [] and generated["generation_complete"]
    assert len(calls) == 12  # Two proposals per case/system; shared patch, separate rewrite.
    replayed = runner.run_generation(output, workers=2)
    assert replayed["generation_complete"] and len(calls) == 12
    scored = runner.score_run(output, workers=2)
    assert scored["errors"] == [] and scored["scoring_complete"] and scored["scored_bindings"] == 24
    assert len(calls) == 14  # Exact same answers are deduplicated across all systems/arms.
    assert runner.score_run(output, workers=2)["scoring_complete"] and len(calls) == 14
    report = runner.analyze_run(output)
    assert report["analysis_complete"] and runner.status(output)["analysis_complete"]
    assert len(calls) == 14
    assert runner.analyze_run(output)["analysis_complete"]
    path = output / "analysis/SUMMARY.md"
    path.write_text(path.read_text() + "tampered")
    status = runner.status(output)
    assert not status["analysis_complete"] and status["errors"]


def test_strict_status_rejects_complete_file_with_changed_answer(tiny_campaign):
    source, output, calls = tiny_campaign
    runner.prepare(output, source)
    assert runner.run_generation(output, workers=2)["generation_complete"]
    path = output / "cases/propmem/case_0.json"
    row = runner.READ(path)
    row["answers"]["native"]["answer"] = "tampered"
    runner.WRITE(path, row)
    status = runner.status(output)
    assert not status["generation_complete"] and status["errors"]


def test_reused_external_score_replays_exact_actual_wire_response(tiny_campaign):
    source, output, calls = tiny_campaign
    runner.prepare(output, source)
    runner.run_generation(output, workers=2)
    assert runner.score_run(output, workers=2)["scoring_complete"]
    protocol = runner.load_protocol(output)
    saved = runner.READ(next((output / "score_cache").glob("*.json")))
    # Simulate the preceding campaign's exact case+answer cache naming without
    # changing the wire request or score identity.
    identity = saved["identity"]
    key = content_hash([identity["case_id"], identity["answer"]])
    runner.WRITE(output / "score_cache" / f"{key}.json", saved)
    protocol["source_run"] = str(output)
    imported = runner.SourceScores(protocol).lookup(identity, "conv-" + identity["case_id"][-1])
    assert imported["score"] == saved["score"]
    assert imported["provenance"]["kind"] == "exact_completed_external_score"
    assert len(calls) == 14


@pytest.mark.parametrize(
    "failure,limit", [(ValueError("binding"), 1), (runner.TransientStageFailure("transport"), 3)]
)
def test_fail_fast_bounds_new_work_for_structural_and_consecutive_transient_errors(failure, limit):
    import threading

    stop, started, failures = threading.Event(), [], []

    def operation(item):
        started.append(item)
        raise failure

    runner.process_sequence(range(100), operation, stop, lambda *args: failures.append(args))
    assert stop.is_set() and len(started) == len(failures) == limit
    # A previously queued peer also observes the same stop flag before new work.
    runner.process_sequence(range(100), operation, stop, lambda *args: failures.append(args))
    assert len(started) == limit


def test_sparse_transient_failures_do_not_block_remaining_valid_work():
    import threading

    stop, started = threading.Event(), []

    def operation(item):
        started.append(item)
        if item % 2 == 0:
            raise runner.TransientStageFailure("transport")

    runner.process_sequence(range(20), operation, stop, lambda *args: None)
    assert not stop.is_set() and started == list(range(20))


def test_nonretryable_gateway_error_is_structural():
    from agents_memory.evimem_validation_scoring import JudgeResponseError
    from agents_memory.external_baseline_transport import ExternalGatewayError

    assert not runner.is_transient(ExternalGatewayError("cache mismatch", retryable=False))
    assert runner.is_transient(ExternalGatewayError("timeout", retryable=True))
    assert not runner.is_transient(JudgeResponseError("Corrupt saved Judge response"))


def test_generation_stops_on_first_structural_case_error(tiny_campaign, monkeypatch):
    source, output, calls = tiny_campaign
    runner.prepare(output, source)
    started = []

    def broken(*args, **kwargs):
        started.append(True)
        raise ValueError("binding corruption")

    monkeypatch.setattr(runner, "compute_case", broken)
    result = runner.run_generation(output, workers=1)
    assert len(started) == 1 and calls == []
    assert result["operational_stop"] and result["errors"] and not result["generation_complete"]


def test_native_upstream_costs_exclude_source_reader_editors_and_judge(tiny_campaign):
    source, output, calls = tiny_campaign
    runner.prepare(output, source)
    protocol = runner.load_protocol(output)
    runner.bind_inputs(output, protocol)
    stages = [
        ("propmem", "propmem/hash/answer/hash"),
        ("mem0", "mem0/hash/ingest/000000"),
        ("propmem", "source_reader"),
        ("mem0", "DIRECT/EDIT/abc/call_1"),
        ("judge", "judge/abc"),
    ]
    for i, (system_name, stage) in enumerate(stages):
        runner.WRITE(
            source / "transport/physical_traces" / f"{i}.json",
            {
                "metadata": {"system": system_name, "conversation_id": "conv-0", "stage": stage},
                "status": "complete",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "reasoning_tokens": 0,
                    "usage_complete": True,
                },
            },
        )
    costs = runner.native_upstream_costs(output, protocol)
    assert costs["total_observed_native"]["physical"]["calls"] == 2
    assert costs["total_observed_native"]["physical"]["input_tokens"] == 20
    assert costs["by_system"]["propmem"]["native_qa"]["physical"]["calls"] == 1
    assert costs["by_system"]["mem0"]["ingestion"]["physical"]["calls"] == 1
    assert calls == []


def test_empty_original_pool_preserves_native_without_new_requests(system):
    system.raw_sessions = {}
    client, requests = factory([])
    result = run(system, client)
    assert requests == [] and all(x["answer"] == "Alpha" for x in result.values())


def test_score_structural_provenance_failure_stops_before_any_judge_calls(
    tiny_campaign, monkeypatch
):
    from agents_memory.evimem_validation_scoring import JudgeResponseError

    source, output, calls = tiny_campaign
    runner.prepare(output, source)
    runner.run_generation(output, workers=2)
    attempted = []

    def corrupted(*args):
        attempted.append(True)
        raise JudgeResponseError("Malformed saved score response")

    monkeypatch.setattr(runner.SourceScores, "lookup", corrupted)
    result = runner.score_run(output, workers=1)
    assert len(attempted) == 1 and len(calls) == 12
    assert result["operational_stop"] and result["errors"] and not result["scoring_complete"]
