"""Offline, lossless cache replay checks for the audited parser override."""

import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.cross_model_transport import bind_request_client

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "scripts"


def snapshot(directory):
    return {path.relative_to(directory): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


@pytest.fixture(params=["gpt4o", "gpt51"])
def scenario(request, tmp_path):
    name = request.param
    model = "gpt-4o-2024-11-20" if name == "gpt4o" else "gpt-5.1"
    response_model = model if name == "gpt4o" else "gpt-5.1-2025-11-13"
    output = tmp_path / "run"
    output.mkdir()
    qid = "conv-48:187:offline-normalization"
    identity = {
        "model": model, "observed_response_model": response_model,
        "arms": ["RSR", "LR", "Full_VAR"],
        "run_id": ("gpt4o_2024_11_20_r1_20260918" if name == "gpt4o"
                   else "gpt51_none_r1_20260918"),
    }
    original_content = json.dumps({"answer": [" Beta ", "Å\nAlpha", " Beta "]})
    pending = [ChatCompletion.model_validate({
        "id": "offline-original-response", "object": "chat.completion", "created": 1,
        "model": response_model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": original_content}}],
        "usage": {"prompt_tokens": 123, "completion_tokens": 12, "total_tokens": 135},
    })]
    physical_calls, bound_calls, create_calls, cached_responses = [], [], [], []

    def no_network_create(**kwargs):
        if not pending:
            pytest.fail("Normalization must never make a new physical RSR request")
        physical_calls.append(copy.deepcopy(kwargs))
        return pending.pop(0)

    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=no_network_create),
    ))

    class FrozenCampaign:
        def bound(self, question_id, stage, judge=False):
            bound_calls.append((self, question_id, stage, judge))
            proxy = bind_request_client(
                self.client,
                directory=self.output / ("judge_traces" if judge else "reader_traces"),
                metadata={"question_id": question_id, "stage": stage,
                          "sample_id": question_id.split(":")[0]},
                identity_sha=self.identity_sha,
                model=self.args.judge_model if judge else self.args.model,
                reasoning_effort=None if judge else self.args.reasoning_effort,
                max_output_tokens=None if judge else self.args.max_output_tokens,
            )
            original_create = proxy.chat.completions.create

            def observed_create(**kwargs):
                create_calls.append(copy.deepcopy(kwargs))
                response = original_create(**kwargs)
                cached_responses.append(response)
                return response

            proxy.chat.completions.create = observed_create
            return proxy

    instance = FrozenCampaign()
    instance.output = output
    instance.identity_sha = content_hash(identity)
    instance.client = client
    instance.args = SimpleNamespace(
        model=model, judge_model="gpt-5.2", max_output_tokens=16384,
        reasoning_effort=None if name == "gpt4o" else "none",
    )
    instance.expected = {qid: {"sample_id": "conv-48"}}
    kwargs = {
        "model": model, "messages": [{"role": "user", "content": "frozen question"}],
        "temperature": 0.1, "max_completion_tokens": 500,
        "response_format": {"type": "json_object"},
    }
    instance.bound(qid, "RSR").chat.completions.create(**kwargs)
    physical_calls.clear()
    bound_calls.clear()
    create_calls.clear()
    cached_responses.clear()
    trace_path, = (output / "reader_traces").glob("*.json.gz")

    def set_payload(payload):
        trace = json.loads(gzip.decompress(trace_path.read_bytes()))
        trace["response"]["choices"][0]["message"]["content"] = json.dumps(
            payload, ensure_ascii=False,
        )
        trace["response_sha256"] = content_hash(trace["response"])
        trace_path.write_bytes(gzip.compress(json.dumps(trace).encode(), mtime=0))
        return trace

    progress = {
        "status": "interrupted", "n_expected": 1986, "n_complete_all_arms": 1985,
        "errors": {qid: {"type": "RuntimeError",
                         "message": "Reader JSON response has no nonempty answer"}},
    }
    atomic_write_json(output / "progress.json", progress)
    atomic_write_json(output / "manifest.json", {
        "identity": identity, "identity_sha256": content_hash(identity),
    })
    for relative in (
        ".run.lock", "execution_overrides/.resume100.launcher.lock",
        "technical_recovery/rsr_array_answer_tail_once/.recovery.lock",
    ):
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("existing experiment lock; preserve")

    def persist(output, identity, records, expected, status, errors, started):
        saved_progress = {
            "status": status, "n_expected": 1986, "n_complete_all_arms": 1986,
            "errors": errors, "analysis_completed_at": "2026-09-18T00:00:00Z",
        }
        atomic_write_json(output / "progress.json", saved_progress)
        atomic_write_json(output / "manifest.json", {
            "identity": identity, "identity_sha256": content_hash(identity),
            "progress": saved_progress,
        })
        for arm in identity["arms"]:
            atomic_write_json(output / arm / f"{arm}_results.json", {
                "variant": arm, "experiment_metadata": {"original": "retained"},
                "results": [{"question_id": qid, "predicted": "preserved output"}],
            })
        return saved_progress

    module = SimpleNamespace(
        Campaign=FrozenCampaign, persist_results=persist, ARMS=identity["arms"],
        __file__=str(SCRIPT_ROOT / f"run_propmem_{name}.py"),
    )
    return SimpleNamespace(
        name=name, output=output, qid=qid, identity=identity, progress=progress,
        instance=instance, module=module, request=kwargs, trace_path=trace_path,
        set_payload=set_payload, physical_calls=physical_calls, bound_calls=bound_calls,
        create_calls=create_calls, cached_responses=cached_responses,
        recovery=output / "technical_recovery/rsr_schema_normalization_once",
    )


@pytest.fixture
def recovery(monkeypatch, scenario):
    monkeypatch.syspath_prepend(str(SCRIPT_ROOT))
    spec = importlib.util.spec_from_file_location(
        "openai_schema_normalization_test",
        SCRIPT_ROOT / "recover_propmem_openai_schema_normalization.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def no_real_runner(*args, **kwargs):
        pytest.fail("Normalization tests must never run the real pacing campaign")

    def identity_for_fixture(runner, output, campaign):
        assert runner is scenario.module
        assert output == scenario.output
        assert campaign == scenario.name
        return scenario.identity

    real_import = module.pacing.importlib.import_module

    def import_fixture(name, *args, **kwargs):
        if name == module.pacing.CAMPAIGNS[scenario.name][0]:
            return scenario.module
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(module.pacing, "main", no_real_runner)
    monkeypatch.setattr(module.pacing, "validated_identity", identity_for_fixture)
    monkeypatch.setattr(module.pacing.importlib, "import_module", import_fixture)
    return module


@pytest.mark.parametrize("payload,accepted", [
    ({"answer": [" Beta ", "Å\nAlpha", " Beta "], "reason": "keep original"}, True),
    ({"answer": {" z ": [" Beta ", "Å\nAlpha"], "a": {"last": " kept "}}}, True),
    ({"answers": "  Original\nanswer  ", "reason": "keep original"}, True),
    ({"answer": "None", "answers": "Do not override a valid answer"}, False),
    ({"answer": None, "answers": "Do not override an existing answer key"}, False),
    ({"answer": []}, False),
    ({"answer": {}}, False),
    ({"answer": ["valid", []]}, False),
    ({"answer": {"valid": {}}}, False),
    ({"answer": {"": ["valid"]}}, False),
    ({"answer": {"valid": [" \n "]}}, False),
    ({"answer": ["valid", None]}, False),
    ({"answer": {"valid": 7}}, False),
    ({"answers": " \n "}, False),
])
def test_normalization_is_lossless_and_rejects_unaudited_shapes(recovery, payload, accepted):
    before = copy.deepcopy(payload)
    if not accepted:
        with pytest.raises(ValueError):
            recovery.normalize_payload(payload)
    else:
        normalized, rule = recovery.normalize_payload(payload)
        expected_answer = (
            json.dumps(payload["answer"], ensure_ascii=False)
            if "answer" in payload else payload["answers"]
        )
        assert normalized == {**payload, "answer": expected_answer}
        assert normalized is not payload
        assert isinstance(rule, str) and rule
        if "answer" in payload:
            assert json.loads(normalized["answer"]) == payload["answer"]
    assert payload == before


@pytest.mark.parametrize("payload", [
    {"answer": [" Beta ", "Å\nAlpha", " Beta "]},
    {"answer": {" z ": [" Beta ", "Å\nAlpha"], "a": {"last": " kept "}}},
    {"answers": "  Original\nanswer  "},
])
def test_planned_rsr_replays_the_original_cache_and_only_changes_a_deep_copy(
    recovery, scenario, payload,
):
    trace = scenario.set_payload(payload)
    entries = recovery.discover_normalizations(
        scenario.output, scenario.identity, scenario.progress,
    )
    assert len(entries) == 1
    entry = entries[0]
    original_content = trace["response"]["choices"][0]["message"]["content"]
    normalized, rule = recovery.normalize_payload(payload)
    assert entry["original_content"] == original_content
    assert json.loads(entry["normalized_content"]) == normalized
    assert entry["conversion_rule"] == rule
    for prefix in ("original", "normalized"):
        assert entry[f"{prefix}_content_sha256"] == hashlib.sha256(
            entry[f"{prefix}_content"].encode(),
        ).hexdigest()
    before = snapshot(scenario.output)
    wrapped = recovery.with_normalized_bound(
        scenario.module.Campaign.bound, scenario.output, scenario.identity, entries,
    )
    bound = wrapped(scenario.instance, scenario.qid, "RSR")
    response = bound.chat.completions.create(**scenario.request)
    cached, = scenario.cached_responses
    assert response is not cached
    assert response.choices[0] is not cached.choices[0]
    assert response.choices[0].message.content == entry["normalized_content"]
    assert cached.choices[0].message.content == original_content
    expected_response = cached.model_dump(mode="json")
    expected_response["choices"][0]["message"]["content"] = entry["normalized_content"]
    assert response.model_dump(mode="json") == expected_response
    assert len(scenario.create_calls) == 1
    assert scenario.physical_calls == []
    assert scenario.instance.client is not scenario.bound_calls[0][0].client
    assert snapshot(scenario.output) == before


@pytest.mark.parametrize("corruption", ["raw_bytes", "request", "uncached_create"])
def test_changed_cache_or_request_never_reaches_a_physical_client(
    recovery, scenario, corruption,
):
    entries = recovery.discover_normalizations(
        scenario.output, scenario.identity, scenario.progress,
    )
    assert len(entries) == 1
    original_bound = scenario.module.Campaign.bound
    if corruption == "uncached_create":
        def original_bound(instance, question_id, stage, judge=False):
            return instance.client  # Simulate an unexpected transport cache miss.
    wrapped = recovery.with_normalized_bound(
        original_bound, scenario.output, scenario.identity, entries,
    )
    bound = wrapped(scenario.instance, scenario.qid, "RSR")
    kwargs = copy.deepcopy(scenario.request)
    if corruption == "raw_bytes":
        scenario.trace_path.write_bytes(scenario.trace_path.read_bytes() + b"changed")
    elif corruption == "request":
        kwargs["messages"][0]["content"] = "changed prompt must not be sent"
    before = snapshot(scenario.output)
    with pytest.raises((ValueError, RuntimeError)):
        bound.chat.completions.create(**kwargs)
    assert scenario.physical_calls == []
    assert scenario.create_calls == []
    assert snapshot(scenario.output) == before


@pytest.mark.parametrize("selection", ["other_qid", "other_stage", "judge"])
def test_other_questions_stages_and_judges_keep_the_exact_original_bound(
    recovery, scenario, selection,
):
    entries = recovery.discover_normalizations(
        scenario.output, scenario.identity, scenario.progress,
    )
    original_proxy = object()
    calls = []

    def original_bound(instance, question_id, stage, judge=False):
        calls.append((instance, question_id, stage, judge))
        return original_proxy

    wrapped = recovery.with_normalized_bound(
        original_bound, scenario.output, scenario.identity, entries,
    )
    qid = "conv-48:188:unselected" if selection == "other_qid" else scenario.qid
    stage = "LR" if selection == "other_stage" else "RSR"
    judge = selection == "judge"
    assert wrapped(scenario.instance, qid, stage, judge=judge) is original_proxy
    assert calls == [(scenario.instance, qid, stage, judge)]
    assert scenario.physical_calls == []


@pytest.mark.parametrize("execution", [
    "complete", "exception", "uncovered_error", "uncovered_count",
])
def test_main_records_the_parser_deviation_and_commits_only_one_covered_resume(
    recovery, scenario, monkeypatch, execution,
):
    original_bound = scenario.module.Campaign.bound
    original_persist = scenario.module.persist_results
    original_trace = scenario.trace_path.read_bytes()
    marker = scenario.recovery / "resume_once.json"
    args = ["--campaign", scenario.name, "--output-dir", str(scenario.output)]
    if execution.startswith("uncovered"):
        progress = copy.deepcopy(scenario.progress)
        if execution == "uncovered_error":
            progress["errors"]["conv-48:188:unplanned"] = {"message": "unrelated failure"}
        else:
            progress["n_complete_all_arms"] -= 1
        atomic_write_json(scenario.output / "progress.json", progress)
        assert recovery.main(args) == 0  # The fixture forbids the real pacing.main.
        assert not marker.exists()
        outcome = json.loads((scenario.recovery / "outcome.json").read_text())
        assert outcome["reason"] == "pending_questions_not_fully_covered"
        assert outcome["additional_runner_invocations"] == 0
        assert scenario.trace_path.read_bytes() == original_trace
        assert scenario.module.Campaign.bound is original_bound
        assert scenario.module.persist_results is original_persist
        return

    calls = []

    def fake_pacing(invocation_args):
        calls.append(invocation_args)
        assert invocation_args == args
        committed = json.loads(marker.read_text())
        assert committed["maximum_runner_invocations"] == 1
        assert committed["new_rsr_model_requests_allowed"] == 0
        assert scenario.module.Campaign.bound is not original_bound
        assert scenario.module.persist_results is not original_persist
        bound = scenario.instance.bound(scenario.qid, "RSR")
        response = bound.chat.completions.create(**scenario.request)
        answer = json.loads(response.choices[0].message.content)["answer"]
        assert json.loads(answer) == [" Beta ", "Å\nAlpha", " Beta "]
        status = "complete" if execution == "complete" else "interrupted"
        errors = {} if execution == "complete" else scenario.progress["errors"]
        scenario.module.persist_results(
            scenario.output, scenario.identity, {}, {}, status, errors, 0,
        )
        if execution == "exception":
            raise RuntimeError("offline downstream failure")
        (scenario.output / "analysis").mkdir()

    monkeypatch.setattr(recovery.pacing, "main", fake_pacing)
    if execution == "exception":
        with pytest.raises(RuntimeError, match="offline downstream failure"):
            recovery.main(args)
    else:
        assert recovery.main(args) == 0

    assert len(calls) == 1
    assert scenario.module.Campaign.bound is original_bound
    assert scenario.module.persist_results is original_persist
    assert scenario.trace_path.read_bytes() == original_trace
    assert scenario.physical_calls == []
    plan_path = scenario.recovery / "normalization_plan.json"
    plan = json.loads(plan_path.read_text())
    assert plan["selection_uses_scores"] is False
    assert plan["new_rsr_model_requests_allowed"] == 0
    entry, = plan["normalizations"]
    assert entry["question_id"] == scenario.qid
    assert entry["trace_sha256"] == hashlib.sha256(original_trace).hexdigest()

    progress = json.loads((scenario.output / "progress.json").read_text())
    manifest = json.loads((scenario.output / "manifest.json").read_text())
    metadata = progress["parser_normalization_metadata"]
    assert "parser acceptance changed" in metadata["protocol_deviation"]
    assert metadata["original_string_text_and_container_order_preserved"] is True
    assert metadata["original_wire_body_changed"] is False
    assert metadata["selection_uses_scores"] is False
    assert metadata["independent_experimental_repeat"] is False
    assert metadata["new_rsr_model_requests_allowed"] == 0
    assert metadata["maximum_runner_invocations"] == 1
    assert metadata["applicable_question_ids"] == [scenario.qid]
    assert metadata["plan_sha256"] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
    assert manifest["parser_normalization_metadata"] == metadata
    assert manifest["progress"] == progress
    assert manifest["identity"] == scenario.identity
    assert manifest["identity_sha256"] == content_hash(scenario.identity)
    for arm in scenario.identity["arms"]:
        payload = json.loads((scenario.output / arm / f"{arm}_results.json").read_text())
        assert payload["parser_normalization_metadata"] == metadata
        assert payload["experiment_metadata"]["parser_normalization_metadata"] == metadata
        assert payload["experiment_metadata"]["original"] == "retained"
        assert payload["results"] == [
            {"question_id": scenario.qid, "predicted": "preserved output"},
        ]

    outcome = json.loads((scenario.recovery / "outcome.json").read_text())
    assert outcome["original_wire_caches_unchanged"] is True
    assert outcome["additional_runner_invocations"] == 1
    assert outcome["additional_recovery_invocations_scheduled"] == 0
    assert outcome["error_type"] == ("RuntimeError" if execution == "exception" else None)
    after_first_invocation = snapshot(scenario.output)
    assert recovery.main(args) == (1 if execution == "exception" else 0)
    assert len(calls) == 1
    assert snapshot(scenario.output) == after_first_invocation
