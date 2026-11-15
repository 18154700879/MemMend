"""Integration boundaries for external baselines, with no gateway access."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_external_baselines_20261114 as runner


@pytest.fixture
def conversation():
    return {
        "speaker_a": "Alice", "speaker_b": "Bob", "session_1_date_time": "1 January 2024",
        "session_1": [
            {"speaker": "Bob", "text": "Unrelated private fact", "dia_id": "D1:1"},
            {"speaker": "Alice", "text": "I wrote Alpha and Beta.", "dia_id": "D1:2"},
            {"speaker": "Bob", "text": "Hidden third book Gamma", "dia_id": "D1:3"},
        ],
    }


class Gateway:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def bound_client(self, case_id, stage, **options):
        client = SimpleNamespace(request_ids=[])

        def create(**kwargs):
            client.request_ids.append(stage)
            self.requests.append((stage, kwargs))
            value = self.responses.pop(0)
            if isinstance(value, Exception):
                raise value
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value)), finish_reason="stop")],
                model="gpt-5.6-sol-2026-07-09",
                usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            )
        client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        return client


def view(conversation):
    records = runner.records_from_conversation(conversation)
    original = runner.build_system(conversation, runner.BEHAVIOR)
    return runner.restrict_sources(original, records, {"session_1:turn=1"})


def test_sparse_source_pool_preserves_original_coordinates_and_hides_other_text(conversation):
    source = view(conversation)
    text = source._serialize_raw_sessions(list(source.raw_sessions.values()))
    assert "turn=1 dia_id=D1:2" in text
    assert "Alpha and Beta" in text
    assert "private fact" not in text and "Gamma" not in text


def test_source_reader_and_editor_receive_same_records_and_no_old_candidate(conversation):
    source = view(conversation)
    text = source._serialize_raw_sessions(list(source.raw_sessions.values()))
    gw = Gateway([{"answer": "Alpha"}, {"decision": "EDIT", "reason": "Missing book", "issue": "incomplete_set",
                   "evidence_ids": ["D1:2"], "edits": [{"old": "Alpha", "new": "Alpha, Beta"}]}])
    answer = runner.source_answer(gw, "case", "Which books did Alice write?", text)
    results = runner.edit_answers(gw, "case", "Which books did Alice write?", answer["answer"], source)
    assert results["source_evimem"]["answer"] == "Alpha, Beta"
    assert results["source_ungated"]["answer"] == "Alpha, Beta"
    assert len(gw.requests) == 2  # one Reader and one shared EDIT, no AR
    for _, request in gw.requests:
        prompt = str(request["messages"])
        assert "Alpha and Beta" in prompt and "D1:2" in prompt
        assert "Gamma" not in prompt and "private fact" not in prompt
    assert results["source_ungated"]["generation"]["diagnostics"]["stage_diagnostics"]["DIRECT/AR"]["logical_calls"] == 0


def test_unrouted_control_still_edits_and_no_hidden_ar(conversation):
    gw = Gateway([{"decision": "KEEP", "reason": "Supported"}])
    results = runner.edit_answers(gw, "case", "Who wrote Alpha?", "Alice", view(conversation))
    assert results["source_evimem"]["request_ids"] == []
    assert len(gw.requests) == 1 and len(results["source_ungated"]["request_ids"]) == 1


def test_transport_failure_is_not_a_completed_keep(conversation):
    gw = Gateway([ConnectionError("offline")])
    with pytest.raises(RuntimeError, match="did not complete"):
        runner.edit_answers(gw, "case", "Which books did Alice write?", "Alpha", view(conversation))


def test_malformed_reader_is_quarantinable():
    gw = Gateway([{"answer": "", "reason": "bad"}])
    with pytest.raises(ValueError) as exc:
        runner.source_answer(gw, "case", "Who?", "original records")
    assert exc.value.invalid_request_ids == ["source_reader"]
