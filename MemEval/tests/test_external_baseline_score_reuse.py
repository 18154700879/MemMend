"""Offline integration and corruption tests against audited Judge artifacts."""

import copy
import gzip
import json
import shutil
from pathlib import Path

import pytest

from agents_memory import evaluation
from agents_memory.checkpoint import content_hash
from agents_memory.external_baseline_score_reuse import (
    AUDITED_DATA,
    AUDITED_RUN,
    AUDITED_RUN_ID,
    ScoreReuseError,
    _jsonl,
    judge_protocol,
    load_audited_score_cache,
    verify_score_entry,
)


@pytest.fixture(scope="module")
def audited():
    cache = load_audited_score_cache()
    targets = {r["case_id"]: r for r in _jsonl(AUDITED_DATA / "targets.jsonl")}
    picked = {}
    for row in _jsonl(AUDITED_RUN / "results.jsonl"):
        kind = "shortcut" if (not targets[row["case_id"]]["reference"].strip() and evaluation._is_refusal(row["answer"])) else "judge"
        picked.setdefault(kind, row)
        if len(picked) == 2:
            break
    ids = {r["case_id"] for r in picked.values()}
    questions = {r["case_id"]: r["question"] for r in _jsonl(AUDITED_DATA / "inputs.jsonl") if r["case_id"] in ids}
    args = {
        kind: {"case_id": row["case_id"], "question": questions[row["case_id"]],
               "target": targets[row["case_id"]], "answer": row["answer"], "protocol": judge_protocol()}
        for kind, row in picked.items()
    }
    return cache, args


def test_all_audited_scores_verify_actual_wire_responses_and_logical_usage(audited):
    cache, args = audited
    assert len(cache) == 4158
    assert cache.summary == {
        "status": "verified", "source_run_identity_sha256": AUDITED_RUN_ID,
        "source_rows": 17874, "unique_scores": 4158, "cases": 1986, "groups": 10,
        "judge_calls": 3722, "refusal_shortcuts": 436, "new_model_calls": 0,
    }
    hit = cache.lookup(**args["judge"])
    assert hit["value"]["metrics"]["f1"] == pytest.approx(evaluation.compute_f1(args["judge"]["answer"], args["judge"]["target"]["reference"]))
    provenance = hit["provenance"]
    assert provenance["new_physical_calls"] == 0
    assert provenance["observed_judge_response_model"] == "gpt-5.2-2025-12-11"
    assert provenance["historical_logical_usage"]["calls"] == 1
    assert provenance["historical_logical_usage"]["input_tokens"] > 0
    assert provenance["historical_logical_usage"]["usage_complete"]
    assert provenance["source_physical_trace_sha256"]
    assert provenance["source_arms"]
    # A caller cannot mutate the reusable entry for another method/arm.
    hit["value"]["metrics"]["f1"] = -1
    assert cache.lookup(**args["judge"])["value"]["metrics"]["f1"] >= 0


def test_refusal_shortcut_is_verified_and_not_counted_as_a_judge_call(audited):
    cache, args = audited
    hit = cache.lookup(**args["shortcut"])
    assert hit["value"]["protocol"]["judge_called"] is False
    assert hit["value"]["reference_abstains"] is True
    assert hit["provenance"]["score_origin"] == "deterministic_empty_reference_refusal_shortcut"
    assert hit["provenance"]["historical_logical_usage"]["calls"] == 0
    assert hit["provenance"]["observed_judge_response_model"] is None


@pytest.mark.parametrize("change", ["answer", "question", "reference", "category", "native_id", "case_id", "snapshot", "budget", "rubric", "reasoning"])
def test_only_exact_same_inputs_and_protocol_hit(audited, change):
    cache, choices = audited
    args = copy.deepcopy(choices["judge"])
    if change in {"answer", "question"}:
        args[change] += " "  # Even whitespace changes are a different Judge input.
    elif change in {"reference", "native_id"}:
        args["target"][change] += " "
    elif change == "category":
        args["target"]["category"] = 99
    elif change == "case_id":
        args["case_id"] = args["target"]["case_id"] = "another-case"
    elif change == "snapshot":
        args["protocol"]["judge_response_model"] = "gpt-5.2-another-snapshot"
    elif change == "budget":
        args["protocol"]["max_output_tokens"] = 1024
    elif change == "rubric":
        args["protocol"]["prompt_template_sha256"] = "changed"
    elif change == "reasoning":
        args["protocol"]["reasoning_effort"] = "low"
    assert cache.lookup(**args) is None


@pytest.fixture
def copied_entry(tmp_path, audited):
    cache, args = audited
    selected = copy.deepcopy(args["judge"])
    hit = cache.lookup(**selected)
    provenance = hit["provenance"]
    for field in ("source_score_checkpoint", "source_request_cache", "source_logical_trace", "source_physical_trace"):
        source = Path(provenance[field])
        destination = tmp_path / source.relative_to(AUDITED_RUN)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return tmp_path, selected, hit


def test_standalone_portable_entry_has_no_old_run_bound_wrapper(copied_entry):
    root, args, original = copied_entry
    hit = verify_score_entry(run_dir=root, run_identity_sha256=AUDITED_RUN_ID, **args)
    assert hit["value"] == original["value"]
    assert hit["reuse_key"] == original["reuse_key"]
    assert "run_sha256" not in hit
    assert hit["provenance"]["source_run"] == str(root)


@pytest.mark.parametrize("change", ["checkpoint_hash", "score_dimensions", "response_snapshot", "wire_prompt", "physical_snapshot"])
def test_corruption_cannot_become_a_reused_score(copied_entry, change):
    root, args, hit = copied_entry
    provenance = hit["provenance"]
    if change in {"checkpoint_hash", "score_dimensions"}:
        path = root / "score_checkpoints" / (provenance["source_score_key"] + ".json")
        row = json.loads(path.read_text())
        row["value"]["metrics"]["judge_accuracy"] ^= 1
        if change == "score_dimensions":
            row["value_sha256"] = content_hash(row["value"])
        path.write_text(json.dumps(row))
    elif change in {"response_snapshot", "wire_prompt"}:
        path = root / Path(provenance["source_request_cache"]).relative_to(AUDITED_RUN)
        row = json.loads(gzip.decompress(path.read_bytes()))
        if change == "response_snapshot":
            row["response"]["model"] = "gpt-5.2-another-snapshot"
            row["response_sha256"] = content_hash(row["response"])
        else:
            row["request"]["messages"][0]["content"] += " "
        path.write_bytes(gzip.compress(json.dumps(row).encode()))
    else:
        path = root / Path(provenance["source_physical_trace"]).relative_to(AUDITED_RUN)
        row = json.loads(path.read_text())
        row.pop("record_sha256")
        row["response_model"] = "gpt-5.2-another-snapshot"
        row["record_sha256"] = content_hash(row)
        path.write_text(json.dumps(row))
    with pytest.raises(ScoreReuseError):
        verify_score_entry(run_dir=root, run_identity_sha256=AUDITED_RUN_ID, **args)
