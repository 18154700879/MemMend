import copy
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_profiles import resolve_propmem_profile


@pytest.fixture(scope="module")
def auditor():
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    sys.path.insert(0, scripts)
    try:
        yield importlib.import_module("audit_propmem_representation_ablation")
    finally:
        sys.path.remove(scripts)


def response(value, model="gpt-4.1-mini-2025-04-14"):
    return ChatCompletion(
        id="test",
        created=0,
        model=model,
        object="chat.completion",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(value)},
            }
        ],
    ).model_dump(mode="json")


def test_replay_rejects_request_changes_and_second_consumption(auditor):
    request = {"model": "gpt-4.1-mini", "messages": []}
    client = auditor.ReplayClient(request, response({"answer": "fact"}))
    with pytest.raises(ValueError, match="differs"):
        client.create(model="another-model", messages=[])
    client.create(**request)
    client.complete()
    with pytest.raises(ValueError, match="another request"):
        client.create(**request)


def test_extraction_is_rebuilt_from_exact_session_source(auditor):
    profile = resolve_propmem_profile("published_concurrent")
    system = PropMemSystem(extraction_behavior=profile.extraction)
    system.entity_names = ["Alice", "Bob"]
    turns = [{"speaker": "Alice", "text": "I adopted a cat."}]
    session = RawSession("session_1", 0, "day one", (RawTurn(0, "Alice", turns[0]["text"]),))
    saved_response = response({"facts": [{"entity": "Alice", "fact": "Alice adopted a cat."}]})
    requests = []

    def capture(**request):
        requests.append(request)
        return ChatCompletion.model_validate(saved_response)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=capture)))
    system._extract_propositions(
        turns,
        session.timestamp,
        session.session_id,
        *system.entity_names,
        client,
        profile.extraction_model,
    )
    trace = {"request": requests[0], "response": saved_response}
    facts = auditor.decoded_extraction(trace, system, turns, session, profile)
    assert facts[0]["session_id"] == "session_1" and facts[0]["text"] == "Alice adopted a cat."
    with pytest.raises(RuntimeError, match="Reconstructed request differs"):
        auditor.decoded_extraction(
            trace, system, [{"speaker": "Bob", "text": "I adopted a dog."}], session, profile
        )


def test_duplicate_successful_stage_generation_is_rejected(auditor, tmp_path):
    request = {"model": "gpt-4.1-mini", "messages": []}
    trace = {
        "metadata": {"stage": "raw_seed", "question_id": "qid"},
        "request": request,
        "request_sha256": content_hash(request),
        "response": response({"answer": "fact"}),
        "status": "ok",
    }
    key = content_hash(["raw_seed", "qid", request])
    auditor.A19.checkpoint(tmp_path / "call_checkpoints" / f"{key}.json", "identity", key, trace)
    atomic_write_json(tmp_path / "call_traces" / "one.json", trace)
    success, _, _ = auditor.index_stage_traces(tmp_path, "identity")
    assert len(success) == 1
    atomic_write_json(tmp_path / "call_traces" / "two.json", trace)
    with pytest.raises(ValueError, match="Duplicate successful"):
        auditor.index_stage_traces(tmp_path, "identity")


def test_exact_a3_grade_has_priority_over_a19(auditor, tmp_path):
    fields = {
        "judge_relevant": 1,
        "judge_complete": 0,
        "judge_accurate": 1,
        "judge_status": "ok",
        "judge_explanation": "frozen",
    }
    row = {
        "question_id": "qid",
        "question": "question",
        "ground_truth": "fact",
        "predicted": "fact",
        "judge_reuse_source": "a3",
        **fields,
    }
    historical = {"qid": {"answer": "fact", "frozen_score": fields}}
    profile = resolve_propmem_profile("published_concurrent")
    auditor.verify_grade(row, row, row, historical, tmp_path, "identity", {}, profile)
    row = {**row, "judge_reuse_source": "a19"}
    with pytest.raises(ValueError, match="A3 score priority"):
        auditor.verify_grade(row, row, row, historical, tmp_path, "identity", {}, profile)


def test_judge_audit_decodes_saved_response_and_catches_grade_tampering(auditor, tmp_path):
    profile = resolve_propmem_profile("published_concurrent")
    row = {
        "question_id": "qid",
        "question": "question",
        "ground_truth": "reference",
        "predicted": "new answer",
        "judge_reuse_source": "new_judge",
        "judge_relevant": 1,
        "judge_complete": 0,
        "judge_accurate": 1,
        "judge_status": "ok",
        "judge_explanation": "original judgment",
    }
    source = {**row, "predicted": "old answer"}
    request = auditor.A20.chat_completion_kwargs(
        model=profile.judge_model,
        messages=[
            {
                "role": "user",
                "content": auditor.A20.evaluation.JUDGE_PROMPT.format(
                    query=row["question"], expected=row["ground_truth"], retrieved=row["predicted"]
                ),
            }
        ],
        max_output_tokens=512,
        json_mode=True,
        temperature=0.1,
    )
    trace = {
        "request": request,
        "response": response(
            {"relevant": 1, "complete": 0, "accurate": 1, "explanation": "original judgment"},
            model="gpt-5.2-2025-12-11",
        ),
    }
    key = content_hash(["qid", row["question"], row["ground_truth"], row["predicted"]])
    score = {k: v for k, v in row.items() if k.startswith("judge_") and k != "judge_reuse_source"}
    auditor.A19.checkpoint(tmp_path / "judge_cache" / f"{key}.json", "identity", key, score)
    judge_key = ("judge", content_hash(["qid", row["predicted"]]))
    traces = {judge_key: trace}
    assert (
        auditor.verify_grade(row, source, source, {}, tmp_path, "identity", traces, profile)
        == judge_key
    )
    changed = copy.deepcopy(trace)
    changed["response"]["choices"][0]["message"]["content"] = json.dumps(
        {"relevant": 1, "complete": 1, "accurate": 1, "explanation": "changed judgment"}
    )
    with pytest.raises(ValueError, match="decoding differs"):
        auditor.verify_grade(
            row, source, source, {}, tmp_path, "identity", {judge_key: changed}, profile
        )
