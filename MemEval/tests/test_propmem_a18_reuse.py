import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def reuse():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location("a18_reuse", scripts / "run_propmem_a18_reuse.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


@pytest.fixture
def review(reuse, monkeypatch, tmp_path):
    (tmp_path / "answer_checkpoints").mkdir()
    calls = []
    responses = [("new answer", {"anchored_decision": "update", "anchored_status": "accepted"})]

    def scope(system, question, baseline, anchor, sessions, client, model, behavior):
        calls.append((question, baseline, anchor, sessions, model))
        return responses.pop(0)

    monkeypatch.setattr(reuse.paired, "scope_review_answer", scope)
    monkeypatch.setattr(reuse.paired, "capture_reader_client", lambda client, *args: client)
    kwargs = dict(anchor={"predicted": "fixed A16", "answer_diagnostics": {
                      "raw_session_ids": ["s1"], "targeted_route": "list",
                      "anchored_error": "stale A16 error", "patch_validation_failed": True}},
                  baseline={"predicted": "fixed A3"}, system=SimpleNamespace(raw_sessions={"s1": "exact source"}),
                  session_ids=["s1"], client=object(), profile=SimpleNamespace(reader_model="gpt-4.1-mini", answer=object()),
                  output=tmp_path, identity_sha="frozen identity", sample_id="conv", attempt=1)
    return kwargs, calls, responses


def test_successful_answer_is_reused_when_judge_needs_retry(reuse, review):
    kwargs, calls, _ = review
    result = reuse.review_question("Which books?", "qid", **kwargs)
    assert reuse.needs_retry({"answer_status": "ok", "judge_status": "error"})
    assert reuse.review_question("Which books?", "qid", **kwargs) == result
    assert calls == [("Which books?", "fixed A3", "fixed A16", ["exact source"], "gpt-4.1-mini")]
    assert "anchored_error" not in result["answer_diagnostics"]
    assert "patch_validation_failed" not in result["answer_diagnostics"]


def test_transport_fallback_is_retried_instead_of_cached(reuse, review):
    kwargs, calls, responses = review
    responses.insert(0, ("fixed A16", {"anchored_status": "reader_error_fallback", "anchored_error": "Connection error."}))
    first = reuse.review_question("Which books?", "qid", **kwargs)
    assert reuse.needs_retry({"answer_status": "ok", "judge_status": "ok", **first})
    second = reuse.review_question("Which books?", "qid", **kwargs)
    assert second["answer"] == "new answer"
    assert len(calls) == 2


@pytest.mark.parametrize("change", ["identity", "question", "result"])
def test_changed_checkpoint_is_rejected_before_a_new_request(reuse, review, change):
    kwargs, calls, _ = review
    reuse.review_question("Which books?", "qid", **kwargs)
    question = "Which books?"
    if change == "identity":
        kwargs["identity_sha"] = "another run"
    elif change == "question":
        question = "Which cities?"
    else:
        path = next((kwargs["output"] / "answer_checkpoints").glob("*.json"))
        data = json.loads(path.read_text())
        data["result"]["answer"] = "changed"
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checkpoint"):
        reuse.review_question(question, "qid", **kwargs)
    assert len(calls) == 1


def test_missing_reference_answer_and_json_profile_are_validated(reuse, monkeypatch, tmp_path):
    profile = reuse.paired.resolve_propmem_profile("published_concurrent")
    expected = [{"question_id": "q", "sample_id": "conv", "question": "Unsupported?", "category": 5}]
    identity = {"run_judge": True, "profile": json.loads(json.dumps(profile.public_dict())),
                "replay_navigation_sha256": "nav", "selection_sha256": reuse.paired.content_hash(["q"])}
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "complete", "identity": identity}))
    row = {**expected[0], "ground_truth": "", "predicted": "None", "answer_status": "ok", "judge_status": "ok", "answer_diagnostics": {}}
    for name in (reuse.A3, reuse.A16):
        (tmp_path / f"{name}_results.json").write_text(json.dumps({"gateway_configuration": identity, "results": [row]}))
    monkeypatch.setattr(reuse, "verify_policy", lambda *args: None)
    _, anchors = reuse.load_anchors(tmp_path, expected, profile, "nav")
    assert len(anchors[reuse.A16]) == 1
    changed = copy.deepcopy(expected)
    changed[0]["question"] = "Different question?"
    with pytest.raises(ValueError, match="Anchor question mismatch"):
        reuse.load_anchors(tmp_path, changed, profile, "nav")
    path = tmp_path / f"{reuse.A16}_results.json"
    payload = json.loads(path.read_text())
    payload["results"][0]["judge_status"] = "error"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Unsuccessful anchor"):
        reuse.load_anchors(tmp_path, expected, profile, "nav")


def test_successful_wrong_answers_do_not_trigger_retry(reuse):
    assert not reuse.needs_retry({"answer_status": "ok", "judge_status": "ok", "f1": 0.0})
    assert not reuse.transient_review({"answer_diagnostics": {
        "anchored_status": "reader_error_fallback", "anchored_error": "Unterminated string"}})
