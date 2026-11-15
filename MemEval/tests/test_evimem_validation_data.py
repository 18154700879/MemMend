import json

import pytest

from agents_memory.evimem_validation_data import (
    clean_conversation,
    digest,
    empty_ledger,
    prepare_records,
    question_hash,
    session_hash,
    write_bundle,
)


def lme_row(qid="q_abs", question="Where was the meeting?"):
    return {
        "question_id": qid,
        "question": question,
        "answer": "private gold",
        "question_type": "multi-session",
        "question_date": "2026/01/02",
        "answer_session_ids": ["gold_session"],
        "haystack_session_ids": ["gold_session"],
        "haystack_dates": ["2026/01/01"],
        "haystack_sessions": [
            [{"role": "user", "content": "We met in Paris.", "has_answer": True}]
        ],
    }


def prepare(tmp_path, rows, ledger=None, **kwargs):
    path = tmp_path / "longmemeval_s_cleaned.json"
    path.write_text(json.dumps(rows))
    return prepare_records(
        path,
        "longmemeval",
        ledger=ledger or empty_ledger(),
        protocol_sha256="a" * 64,
        split="s",
        **kwargs,
    )


def test_gold_and_native_labels_are_absent_from_inference(tmp_path):
    inputs, targets, manifest = prepare(tmp_path, [lme_row()])
    encoded = json.dumps(inputs)
    for forbidden in [
        "private gold",
        "has_answer",
        "answer_session_ids",
        "gold_session",
        "q_abs",
        "multi-session",
    ]:
        assert forbidden not in encoded
    assert inputs[0]["question_date"] == "2026/01/02"
    assert inputs[0]["conversation"]["session_1"][0]["dia_id"] == "D1:1"
    assert targets[0]["native_id"] == "q_abs"
    assert manifest["freshness"] == "candidate"
    assert manifest["freshness_gate_passed"] is False


def test_same_question_or_source_session_is_excluded(tmp_path):
    row = lme_row()
    ledger = empty_ledger()
    ledger["session_hashes"] = [session_hash(row["haystack_sessions"][0])]
    inputs, targets, manifest = prepare(tmp_path, [row], ledger)
    assert not inputs and not targets
    assert manifest["excluded_count"] == 1
    assert manifest["overlap_counts"]["session"] == 1
    row["haystack_sessions"][0][0]["content"] = "Unrelated source"
    ledger["question_hashes"] = [question_hash(row["question"].upper())]
    assert prepare(tmp_path, [row], ledger)[2]["excluded_count"] == 1


def test_annotations_and_whitespace_do_not_evade_session_overlap():
    assert session_hash(
        [{"role": "user", "content": "Hello  world", "has_answer": True}]
    ) == session_hash([{"speaker": "USER", "text": "hello\nworld", "dia_id": "different"}])


def test_observed_image_captions_are_preserved_but_labels_are_removed():
    cleaned = clean_conversation(
        {
            "session_1": [
                {
                    "speaker": "A",
                    "text": "Here is the photo",
                    "blip_caption": "A red bicycle",
                    "img_url": ["https://example.com/photo.jpg"],
                    "query": "red bicycle",
                    "has_answer": True,
                    "answer": "gold",
                }
            ]
        }
    )
    turn = cleaned["session_1"][0]
    assert turn["blip_caption"] == "A red bicycle"
    assert turn["query"] == "red bicycle"
    assert "has_answer" not in turn and "answer" not in turn


def test_oracle_and_duplicate_questions_rejected(tmp_path):
    p = tmp_path / "oracle.json"
    p.write_text(json.dumps([lme_row()]))
    with pytest.raises(ValueError, match="Oracle"):
        prepare_records(
            p, "longmemeval", ledger=empty_ledger(), protocol_sha256="a" * 64, split="s"
        )
    with pytest.raises(ValueError, match="Duplicate"):
        prepare(tmp_path, [lme_row(), lme_row("other")])


def test_bundle_never_overwrites_and_binds_files(tmp_path):
    inputs, targets, manifest = prepare(tmp_path, [lme_row()])
    output = tmp_path / "bundle"
    write_bundle(output, inputs, targets, manifest)
    assert len(manifest["inputs_sha256"]) == 64
    assert len(manifest["targets_sha256"]) == 64
    with pytest.raises(ValueError, match="replace"):
        write_bundle(output, inputs, targets, manifest)


def test_frozen_identity_must_match_dataset_and_arms(tmp_path):
    conv = {
        "sample_id": "dev",
        "conversation": {
            "speaker_a": "A",
            "speaker_b": "B",
            "session_1": [{"speaker": "A", "text": "Evidence", "dia_id": "D1:1"}],
            "session_1_date_time": "date",
        },
        "qa": [{"question": "Question?", "answer": "gold", "category": 1}],
    }
    source = tmp_path / "locomo.json"
    source.write_text(json.dumps([conv]))
    run = tmp_path / "run"
    run.mkdir()
    identity = {"dataset_sha256": digest([conv]), "model": "test-model"}
    (run / "manifest.json").write_text(
        json.dumps(
            {"status": "complete", "identity": identity, "identity_sha256": digest(identity)}
        )
    )
    roots = {"SC": "source answer", "PG": "guarded answer"}
    for arm in ["PG", "Full_VAR"]:
        (run / arm).mkdir()
        row = {
            "question_id": f"dev:0:{digest(conv['qa'][0])}",
            "sample_id": "dev",
            "question": "Question?",
            "ground_truth": "gold",
            "category": 1,
            "answer_status": "ok",
            "reader_model": "test-model",
            "predicted": "guarded answer",
            "answer_diagnostics": {"fresh_upstream_answers": roots},
        }
        (run / arm / f"{arm}_results.json").write_text(
            json.dumps({"gateway_configuration": identity, "results": [row]})
        )
    inputs, _, manifest = prepare_records(
        source, "frozen-locomo", ledger=empty_ledger(), protocol_sha256="a" * 64, run_dir=run
    )
    assert inputs[0]["upstream"] == roots
    assert manifest["freshness"] == "development"
    broken = json.loads((run / "PG/PG_results.json").read_text())
    broken["results"][0]["answer_diagnostics"]["fresh_upstream_answers"]["SC"] = "other answer"
    (run / "PG/PG_results.json").write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="identical upstream"):
        prepare_records(
            source, "frozen-locomo", ledger=empty_ledger(), protocol_sha256="a" * 64, run_dir=run
        )


def test_raw_locomo_never_becomes_fresh_and_has_empty_upstream(tmp_path):
    source = tmp_path / "locomo.json"
    source.write_text(
        json.dumps(
            [
                {
                    "sample_id": "old",
                    "conversation": {"session_1": [{"speaker": "A", "text": "old evidence"}]},
                    "qa": [{"question": "old question", "answer": "gold", "category": 1}],
                }
            ]
        )
    )
    inputs, _, manifest = prepare_records(
        source, "raw-locomo", ledger=empty_ledger(), protocol_sha256="a" * 64
    )
    assert inputs[0]["upstream"] == {}
    assert manifest["freshness"] == "development"


def test_shared_sources_form_one_cluster_and_declaration_is_bound(tmp_path):
    from agents_memory.evimem_validation_data import file_sha

    source = tmp_path / "external.jsonl"
    records = [
        {
            "native_id": str(i),
            "group_id": str(i),
            "question": f"Question {i}?",
            "reference": "gold",
            "conversation": {"session_1": [{"speaker": "A", "text": "Shared new conversation"}]},
        }
        for i in range(2)
    ]
    source.write_text("\n".join(json.dumps(r) for r in records))
    ledger = empty_ledger()
    kwargs = {"ledger": ledger, "protocol_sha256": "a" * 64}
    inputs, _, manifest = prepare_records(source, "external-conversations", **kwargs)
    assert inputs[0]["group_id"] == inputs[1]["group_id"]
    assert manifest["freshness_gate_passed"] is False
    declaration = {
        "protocol_sha256": "a" * 64,
        "source_sha256": file_sha(source),
        "exposure_ledger_sha256": digest(ledger),
        "declared_by": "Researcher (test only)",
        "declared_at_utc": "2026-11-04T00:00:00Z",
        "no_prior_method_design_or_tuning": True,
        "all_known_project_exposures_declared": True,
        "protocol_frozen_before_evaluation": True,
        "selection_independent_of_outcomes": True,
    }
    manifest = prepare_records(
        source, "external-conversations", **kwargs, first_use_declaration=declaration
    )[2]
    assert manifest["freshness_gate_passed"] is True
    declaration["source_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="declaration"):
        prepare_records(
            source, "external-conversations", **kwargs, first_use_declaration=declaration
        )
