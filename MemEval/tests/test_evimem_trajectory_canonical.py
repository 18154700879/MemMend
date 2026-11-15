import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "canonical_driver", ROOT / "scripts/canonicalize_evimem_trajectory_scores.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def target(name="llm_abstention_checker"):
    return {
        "case_id": "web:q",
        "question": "Q?",
        "answer_gold": "None",
        "eval_name": name,
        "eval_function": name,
        "category": "static-abs",
        "question_type": "static-abs",
        "domain": "web",
        "is_abstention_problem": True,
    }


def manifest(identity="old"):
    return {
        "identity_sha256": identity,
        "identity": {
            "protocol": {
                "model": "gpt-5.2",
                "expected_response_model": "gpt-5.2-2025-12-11",
                "reasoning_effort": "medium",
                "max_output_tokens": 2048,
            }
        },
    }


def fake_client(requests, reply='{"label":1,"reason":"correct"}'):
    def create(**request):
        requests.append(request)
        return ChatCompletion.model_validate(
            {
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.2-2025-12-11",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": reply},
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                },
            }
        )

    return SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


@pytest.fixture
def prior(tmp_path):
    requests = []
    sm, t = manifest(), target()
    row = {"case_id": "web:q", "answer": "None", "correct": True}
    key = driver.original.score_key(row, t, sm)
    row["score_key"] = key
    directory = tmp_path / "evaluation"
    driver.original.run_job(directory, sm, key, row, t, fake_client(requests))
    context = {
        "run": tmp_path,
        "sm": sm,
        "targets": {"web:q": t},
        "previous": {("web:q", "None"): row},
    }
    p = {
        "case_id": "web:q",
        "graded_answer": "None",
        "graded_answer_sha256": driver.content_hash("None"),
        "target_sha256": driver.content_hash(t),
        "kind": "equivalent_prior_judgment",
        "prior_score_key": key,
        "prior_checkpoint_sha256": driver.generation.file_sha(
            driver.original.checkpoint_path(directory, key)
        ),
    }
    return context, p, requests


def test_native_extraction_once_and_rule_parity():
    native = driver.native_scoring.native_module()
    raw = r"\boxed{Trash}"
    assert native.extract_boxed_answer(raw) == "Trash"
    assert native.eval_from_spec("norm_phrase_set_match", raw, "Trash") is False
    t = {**target("norm_phrase_set_match"), "answer_gold": "Trash"}
    p = {
        "case_id": "web:q",
        "graded_answer": native.extract_boxed_answer(raw),
        "kind": "native_rules_recomputed",
    }
    result, origin = driver.compute({"targets": {"web:q": t}}, {}, "key", p)
    assert result["correct"] is True
    assert result["canonical_response"] == raw and origin["requests"] == []
    # Preserve the native last-box rule and do not strip other LaTeX commands.
    assert native.extract_boxed_answer(r"\boxed{\text{answer}} trailing text") == r"\text{answer}"


def test_normalized_answer_dedup_and_deterministic_plan():
    t = target()
    context = {
        "normalized": {("web:q", "BASE"): "None", ("web:q", "ALL_PATCH"): "None"},
        "targets": {"web:q": t},
        "previous": {},
    }
    p = driver.plans(context)
    assert len(p) == 1 and next(iter(p.values()))["kind"] == "new_judgment"
    one = driver.jobs(context, manifest("new"), p)
    assert len(one) == 1
    assert set(one) != set(driver.jobs(context, manifest("other"), p))
    changed = {
        **context,
        "normalized": {**context["normalized"], ("web:q", "SELECTIVE_REWRITE"): "Different"},
    }
    assert len(driver.plans(changed)) == 2


def test_verified_reuse_is_read_only_and_has_physical_origin(prior):
    context, p, requests = prior
    paths = list(context["run"].rglob("*"))
    before = {str(path): driver.generation.file_sha(path) for path in paths if path.is_file()}
    result, origin = driver.verified_prior(context, p)
    after = {
        str(path): driver.generation.file_sha(path)
        for path in context["run"].rglob("*")
        if path.is_file()
    }
    assert before == after and len(requests) == 1
    assert result["correct"] and origin["kind"] == "equivalent_prior_judgment"
    assert len(origin["requests"]) == 1
    assert origin["requests"][0]["physical_attempt_id"]
    assert origin["requests"][0]["request_sha256"]


def test_rehashed_label_tamper_cannot_be_reused(prior):
    context, p, _ = prior
    path = driver.original.checkpoint_path(context["run"] / "evaluation", p["prior_score_key"])
    saved = json.loads(path.read_text())
    saved["result"]["correct"] = False
    saved["result_sha256"] = driver.content_hash(saved["result"])
    path.write_text(json.dumps(saved))
    p["prior_checkpoint_sha256"] = driver.generation.file_sha(path)
    with pytest.raises(ValueError, match="exact_recorded_request"):
        driver.verified_prior(context, p)


def test_missing_origin_is_rejected_without_repair_or_api(prior):
    context, p, requests = prior
    path = next((context["run"] / "evaluation/logical_traces").rglob("*.json"))
    path.unlink()
    with pytest.raises(FileNotFoundError):
        driver.verified_prior(context, p)
    assert not path.exists() and len(requests) == 1


def test_changed_prior_request_cannot_be_reused(prior):
    context, p, requests = prior
    path = next((context["run"] / "evaluation/request_traces").glob("*.json.gz"))
    with gzip.open(path, "rt") as stream:
        cache = json.load(stream)
    cache["request"]["messages"][0]["content"] += " changed rubric"
    with gzip.open(path, "wt") as stream:
        json.dump(cache, stream)
    with pytest.raises(ValueError, match="exact request"):
        driver.verified_prior(context, p)
    assert len(requests) == 1


def test_new_judgment_binds_exact_request_and_replays_without_calls(tmp_path):
    t, m, requests = target(), manifest("canonical"), []
    context = {"run": tmp_path, "targets": {"web:q": t}}
    p = {
        "case_id": "web:q",
        "graded_answer": "None",
        "graded_answer_sha256": driver.content_hash("None"),
        "target_sha256": driver.content_hash(t),
        "kind": "new_judgment",
    }
    key = driver.job_key(m, p, t)
    saved = driver.run_job(context, m, key, p, fake_client(requests))
    assert saved["result"]["correct"] and len(requests) == 1
    assert driver.run_job(context, m, key, p) == saved and len(requests) == 1
    assert saved["origin"]["kind"] == "new_judgment"
    assert len(list((tmp_path / "evaluation_canonical/physical_traces").rglob("*.json"))) == 1
    assert "timeout" not in requests[0]


def test_projection_preserves_generated_fields_and_costs():
    base = {
        "case_id": "web:q",
        "arm": "BASE",
        "answer": r"\boxed{A}",
        "answer_sha256": "raw_base",
        "canonical_response": r"\boxed{\boxed{A}}",
        "baseline_answer_sha256": "raw_base",
        "graded_answer": "A",
        "graded_answer_sha256": driver.content_hash("A"),
        "graded_canonical_response": r"\boxed{A}",
        "stages": [],
        "usage": {"calls": 0},
        "baseline_usage": {"calls": 1},
    }
    patch = {**base, "arm": "ALL_PATCH", "stages": ["patch"], "usage": {"calls": 1}}
    rows = [base, patch]
    projected = driver.analysis_projection(rows)
    for raw, row in zip(rows, projected):
        assert raw["answer"] == r"\boxed{A}"
        assert row["answer"] == "A" and row["baseline_answer_sha256"] == driver.content_hash("A")
        assert row["generated_answer"] == raw["answer"]
        assert row["generated_answer_sha256"] == raw["answer_sha256"]
        assert row["generated_baseline_answer_sha256"] == raw["baseline_answer_sha256"]
        assert (
            row["stages"] == raw["stages"]
            and row["usage"] == raw["usage"]
            and row["baseline_usage"] == raw["baseline_usage"]
        )


def test_wrapper_only_change_disappears_in_analysis_without_changing_cost():
    base = {
        "case_id": "web:q",
        "arm": "BASE",
        "answer": "A",
        "answer_sha256": driver.content_hash("A"),
        "canonical_response": r"\boxed{A}",
        "baseline_answer_sha256": driver.content_hash("A"),
        "graded_answer": "A",
        "graded_answer_sha256": driver.content_hash("A"),
        "graded_canonical_response": r"\boxed{A}",
        "usage": {"calls": 0},
    }
    patch = {
        **base,
        "arm": "ALL_PATCH",
        "answer": r"\boxed{A}",
        "answer_sha256": driver.content_hash(r"\boxed{A}"),
        "usage": {"calls": 1},
    }
    before = [base, patch]
    after = driver.analysis_projection(before)
    assert sum(r["answer_sha256"] != r["baseline_answer_sha256"] for r in before) == 1
    assert sum(r["answer_sha256"] != r["baseline_answer_sha256"] for r in after) == 0
    assert after[1]["usage"] == {"calls": 1}


def test_correction_log_keeps_both_directions_and_case_denominator():
    rows = [
        {
            "case_id": "web:a",
            "arm": "ALL_PATCH",
            "original_scoring": {"correct": False},
            "correct": True,
            "normalization_changed": True,
        },
        {
            "case_id": "web:b",
            "arm": "ALL_PATCH",
            "original_scoring": {"correct": True},
            "correct": False,
            "normalization_changed": True,
        },
    ]
    delta = driver.correction_deltas(rows)["ALL_PATCH"]
    assert delta["compared_rows"] == 2 and delta["net_correct_change"] == 0
    assert delta["wrong_to_correct_case_ids"] == ["web:a"]
    assert delta["correct_to_wrong_case_ids"] == ["web:b"]
