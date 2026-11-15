import importlib.util
from pathlib import Path

import pytest

from agents_memory import token_tracker
from agents_memory.checkpoint import (
    atomic_write_json,
    content_hash,
    conversation_payload,
    read_json,
    validate_conversation_checkpoint,
    validate_manifest,
    validate_run_id,
)


def _load_runner():
    path = Path(__file__).parents[1] / "scripts" / "run_full_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_full_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_question_ids_are_stable_ordered_and_non_mutating():
    runner = _load_runner()
    source = [{"sample_id": "s", "qa": [{"question": "q", "answer": "a"}]}]
    first = runner._annotate_questions(source)
    second = runner._annotate_questions(source)
    assert first[0]["qa"][0]["question_id"] == second[0]["qa"][0]["question_id"]
    assert first[0]["qa"][0]["question_id"].startswith("s:0:")
    assert "question_id" not in source[0]["qa"][0]


def test_question_identity_changes_with_payload_and_ordinal():
    runner = _load_runner()
    conversations = [{
        "sample_id": "s",
        "qa": [
            {"question": "same", "answer": "a"},
            {"question": "same", "answer": "a"},
        ],
    }]
    annotated = runner._annotate_questions(conversations)
    ids = [qa["question_id"] for qa in annotated[0]["qa"]]
    assert ids[0] != ids[1]
    changed = runner._annotate_questions([
        {"sample_id": "s", "qa": [{"question": "same", "answer": "b"}]}
    ])
    assert ids[0] != changed[0]["qa"][0]["question_id"]


def test_atomic_json_write_preserves_previous_file_on_serialization_error(tmp_path):
    path = tmp_path / "state.json"
    atomic_write_json(path, {"valid": True})
    with pytest.raises(TypeError):
        atomic_write_json(path, {"invalid": object()})
    assert read_json(path) == {"valid": True}


def test_run_id_validation():
    assert validate_run_id("published-run_1.0") == "published-run_1.0"
    for value in ("../escape", "a/b", "", "."):
        with pytest.raises(ValueError):
            validate_run_id(value)


def test_manifest_identity_mismatch_fails_closed():
    manifest = {
        "schema_version": 1,
        "identity": {"dataset": "one"},
        "outputs": {},
    }
    validate_manifest(manifest, {"dataset": "one"})
    with pytest.raises(ValueError, match="identity"):
        validate_manifest(manifest, {"dataset": "two"})


def test_conversation_checkpoint_rejects_duplicates_and_orders_rows():
    expected = ["q1", "q2"]
    payload = conversation_payload(
        system="propmem",
        sample_id="s",
        ordinal=0,
        expected_question_ids=expected,
        rows=[
            {"sample_id": "s", "question_id": "q2"},
            {"sample_id": "s", "question_id": "q1"},
        ],
    )
    rows = validate_conversation_checkpoint(
        payload,
        system="propmem",
        sample_id="s",
        ordinal=0,
        expected_question_ids=expected,
    )
    assert [row["question_id"] for row in rows] == expected
    payload["rows"].append({"sample_id": "s", "question_id": "q1"})
    with pytest.raises(ValueError, match="duplicate"):
        validate_conversation_checkpoint(
            payload,
            system="propmem",
            sample_id="s",
            ordinal=0,
            expected_question_ids=expected,
        )


def test_token_snapshot_restore_and_observer():
    token_tracker.set_observer(None)
    token_tracker.reset()
    token_tracker._record_call("reader")
    token_tracker._record_usage(10, 4, "reader")
    saved = token_tracker.snapshot()
    token_tracker.reset()
    token_tracker.restore(saved)
    assert token_tracker.get_stats() == {
        "calls": 1,
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
    }
    assert token_tracker.get_stats_by_model()["reader"]["total_tokens"] == 14
    observed = []
    token_tracker.set_observer(observed.append)
    token_tracker._notify_observer()
    token_tracker.set_observer(None)
    assert observed == [saved]


def test_content_hash_is_key_order_independent():
    assert content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})
