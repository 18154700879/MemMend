import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "trajectory_score_driver", ROOT / "scripts/score_evimem_trajectory_transfer.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


@pytest.fixture
def records():
    manifest = {
        "identity_sha256": "frozen-score",
        "identity": {
            "protocol": {
                "model": "gpt-5.2",
                "expected_response_model": "gpt-5.2-2025-12-11",
                "reasoning_effort": "medium",
                "max_output_tokens": 2048,
            }
        },
    }
    row = {"case_id": "web:q", "answer": "The premise is incorrect.", "arm": "BASE"}
    target = {
        "case_id": "web:q",
        "question": "Q?",
        "answer_gold": "R",
        "eval_function": "llm_gotchas_checker",
        "eval_name": "llm_gotchas_checker",
    }
    return manifest, row, target


def fake_client(texts, requests):
    def create(**request):
        requests.append(request)
        return ChatCompletion.model_validate(
            {
                "id": f"test-{len(requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.2-2025-12-11",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": texts[len(requests) - 1]},
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 10,
                    "total_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                },
            }
        )

    return SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def test_dedup_requires_same_case_answer_target_and_identity(records):
    manifest, row, target = records
    rows = [row, {**row, "arm": "SELECTIVE_PATCH"}, {**row, "answer": "A different answer"}]
    assert len(driver.jobs(rows, {row["case_id"]: target}, manifest)) == 2
    key = driver.score_key(row, target, manifest)
    assert key != driver.score_key({**row, "case_id": "web:other"}, target, manifest)
    assert key != driver.score_key(row, {**target, "answer_gold": "Other"}, manifest)
    assert key != driver.score_key(row, target, {**manifest, "identity_sha256": "other"})


def test_live_record_then_offline_resume_and_tamper_rejection(tmp_path, records):
    manifest, row, target = records
    requests = []
    key = driver.score_key(row, target, manifest)
    result = driver.run_job(
        tmp_path,
        manifest,
        key,
        row,
        target,
        fake_client(['{"label":1,"reason":"matches"}'], requests),
    )
    assert result["correct"] is True and len(requests) == 1
    assert "timeout" not in requests[0]
    assert driver.run_job(tmp_path, manifest, key, row, target, None) == result
    assert len(list(tmp_path.glob("physical_traces/**/*.json"))) == 1
    path = driver.checkpoint_path(tmp_path, key)
    saved = json.loads(path.read_text())
    saved["result"]["correct"] = False
    saved["result_sha256"] = content_hash(saved["result"])
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="recorded_judgments"):
        driver.checked_score(tmp_path, manifest, key, row, target)


def test_invalid_judgment_uses_two_recorded_attempts_no_extra_on_resume(tmp_path, records):
    manifest, row, target = records
    requests = []
    key = driver.score_key(row, target, manifest)
    result = driver.run_job(
        tmp_path,
        manifest,
        key,
        row,
        target,
        fake_client(["unparseable", '{"label":0,"reason":"incorrect"}'], requests),
    )
    assert result["correct"] is False and result["judge_attempts"] == 2
    assert requests[0] == requests[1]
    assert driver.checked_score(tmp_path, manifest, key, row, target) == result
    assert len(list(tmp_path.glob("physical_traces/**/*.json"))) == 2


def test_incomplete_generation_cannot_be_scored(tmp_path, monkeypatch):
    (tmp_path / ".run.lock").touch()
    monkeypatch.setattr(driver.generation, "load_run", lambda _: ({}, [], {}))
    monkeypatch.setattr(driver.generation, "export_results", lambda *a: {"status": "pending"})
    with pytest.raises(ValueError, match="generation_is_incomplete"):
        driver.inputs(tmp_path)
