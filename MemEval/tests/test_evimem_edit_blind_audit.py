"""Offline checks for frozen, source-pool-limited, blinded LLM auditing."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "evimem_edit_blind_audit", ROOT / "scripts/audit_evimem_edit_blind.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
GATEWAY_SPEC = importlib.util.spec_from_file_location(
    "evimem_gateway_runtime", ROOT / "scripts/evimem_gateway_runtime.py"
)
assert GATEWAY_SPEC is not None and GATEWAY_SPEC.loader is not None
gateway = importlib.util.module_from_spec(GATEWAY_SPEC)
GATEWAY_SPEC.loader.exec_module(gateway)


def _protocol():
    return audit.protocol_record()[0]


def _conversation():
    return {
        "speaker_a": "Alice",
        "speaker_b": "Bob",
        "session_1": [
            {"speaker": "Alice", "text": "I wrote Alpha and Beta.", "dia_id": "D1:1"},
            {"speaker": "Bob", "text": "Nice books.", "dia_id": "D1:2"},
        ],
        "session_1_date_time": "2025-01-01",
        "session_2": [
            {"speaker": "Alice", "text": "PRIVATE_UNSEEN_SOURCE: I wrote Gamma.", "dia_id": "D2:1"},
        ],
        "session_2_date_time": "2025-02-01",
    }


def _answers():
    return {
        audit.BASELINE: "Alpha",
        "SOURCE_PATCH": "Alpha and Beta",
        "NO_SOURCE_PATCH": "Alpha, Beta and Gamma",
        "SOURCE_REWRITE": "Beta and Alpha",
        "NO_SOURCE_REWRITE": "Alpha",
    }


def _sample_case():
    return {
        "case_id": "case_1",
        "group_id": "group_1",
        "inclusion_probability": 1.0,
        "inverse_probability_weight": 1.0,
        "reverse_order_diagnostic": True,
    }


def _packet_pair():
    material = {
        "question": "Which books did Alice write?",
        "records": "[Source session=session_1]\n[turn=0] Alice: I wrote Alpha and Beta.",
        "source_ids": ["session_1:turn=0"],
        "answers": _answers(),
        "proof": {"ar_stage_checkpoint_sha256": "test"},
    }
    return audit.make_packets(_sample_case(), material, _protocol())


def _judgment(packet, mapping):
    assessments = []
    for label, arm in mapping["letter_to_arm"].items():
        support = "supported"
        old_claims = []
        new_claims = []
        if arm == "SOURCE_PATCH":
            new_claims = [{
                "text": "Alice wrote Beta",
                "verdict": "supported",
                "source_ids": ["session_1:turn=0"],
                "reason": "Alice directly states it.",
            }]
        elif arm == "NO_SOURCE_PATCH":
            support = "unsupported"
            old_claims = [{
                "text": "Alice wrote Gamma",
                "verdict": "unsupported",
                "source_ids": [],
                "reason": "The visible session does not establish Gamma.",
            }]
            new_claims = [{
                "text": "Alice wrote Gamma",
                "verdict": "unsupported",
                "source_ids": [],
                "reason": "No supplied turn supports it.",
            }]
        assessments.append({
            "label": label,
            "factual_support": support,
            "answer_sufficiency": "sufficient",
            "preserves_baseline_supported_information": (
                "baseline" if arm == audit.BASELINE else "yes"
            ),
            "missing_required_information": "",
            "unsupported_or_uncertain_claims": old_claims,
            "new_or_changed_claims": new_claims,
        })
    return {"assessments": assessments}


def test_hash_sample_uses_only_group_and_case_ids():
    protocol = _protocol()
    rows = [
        {
            "case_id": f"case_{group}_{index}",
            "group_id": f"group_{group}",
            "question": "FIRST VERSION",
            "answer": "IGNORED",
            "score": 1,
        }
        for group in range(10)
        for index in range(25 + group)
    ]
    original = audit.select_sample(rows, protocol)
    changed = copy.deepcopy(list(reversed(rows)))
    for row in changed:
        row.update(question="DIFFERENT QUESTION", answer="DIFFERENT", score=0)
    repeated = audit.select_sample(changed, protocol)
    assert original == repeated
    assert len(original) == 250
    assert sum(row["reverse_order_diagnostic"] for row in original) == 50
    assert sum(row["inverse_probability_weight"] for row in original) == pytest.approx(
        len(rows)
    )
    assert {
        group: sum(row["reverse_order_diagnostic"] for row in original
                   if row["group_id"] == f"group_{group}")
        for group in range(10)
    } == dict.fromkeys(range(10), 5)


def test_packets_hide_methods_and_reversal_changes_letter_positions():
    (primary, mapping), (reverse, reverse_mapping) = _packet_pair()
    assert [x["text"] for x in reverse["answers"]] == [
        x["text"] for x in reversed(primary["answers"])
    ]
    assert primary["baseline_label"] != reverse["baseline_label"]
    assert set(mapping["letter_to_arm"].values()) == {
        audit.BASELINE, *audit.FACTORIAL_ARMS,
    }
    assert set(reverse_mapping["letter_to_arm"].values()) == {
        audit.BASELINE, *audit.FACTORIAL_ARMS,
    }
    prompt = audit.render_prompt(primary)
    assert all(name not in prompt for name in audit.FACTORIAL_ARMS)
    assert "PRIVATE_GOLD" not in prompt and "PRIVATE_SCORE" not in prompt
    assert primary["baseline_label"] in prompt
    parsed = audit.validate_judgment(
        json.dumps(_judgment(primary, mapping)), primary, set(mapping["source_ids"]),
    )
    assert len(parsed["assessments"]) == 5
    broken = _judgment(primary, mapping)
    for entry in broken["assessments"]:
        claims = entry["new_or_changed_claims"]
        if claims and claims[0]["verdict"] == "supported":
            entry["new_or_changed_claims"][0]["source_ids"] = ["session_2:turn=0"]
    with pytest.raises(audit.AuditResponseError, match="source_coordinate"):
        audit.validate_judgment(
            json.dumps(broken), primary, set(mapping["source_ids"]),
        )
    unknown = _judgment(primary, mapping)
    unknown["assessments"][0]["answer_sufficiency"] = "unknown"
    with pytest.raises(audit.AuditResponseError, match="invalid_answer_sufficiency"):
        audit.validate_judgment(
            json.dumps(unknown), primary, set(mapping["source_ids"]),
        )
    missing = _judgment(primary, mapping)
    del missing["assessments"][0]["factual_support"]
    with pytest.raises(audit.AuditResponseError, match="invalid_answer_assessment_schema"):
        audit.validate_judgment(
            json.dumps(missing), primary, set(mapping["source_ids"]),
        )


def _make_factorial_fixture(tmp_path: Path):
    data = tmp_path / "data"
    run = tmp_path / "run"
    data.mkdir()
    run.mkdir()
    rows = [
        {
            "case_id": f"case_{group}_{index}",
            "group_id": f"group_{group}",
            "question": "Which books did Alice write?",
            "conversation": _conversation(),
            "upstream": {},
        }
        for group in range(10)
        for index in range(25)
    ]
    audit.write_jsonl_once(data / "inputs.jsonl", rows)
    (data / "targets.jsonl").write_text("PRIVATE_GOLD\n")
    (run / "scores.jsonl").write_text("PRIVATE_SCORE\n")
    input_sha = audit.file_sha(data / "inputs.jsonl")
    audit.atomic_write_json(data / "manifest.json", {
        "inputs_sha256": input_sha,
        "input_count": len(rows),
    })
    identity = {
        "protocol": {"study": audit.FACTORIAL_STUDY},
        "inputs_sha256": input_sha,
        "case_ids": [row["case_id"] for row in rows],
        "budgets": [3],
        "arms": list(audit.RUN_ARMS),
    }
    run_sha = audit.content_hash(identity)
    results = []
    for row in rows:
        case_id = row["case_id"]
        system = audit.build_system(
            row["conversation"], audit.CompletionBehavior(2400, True, None),
        )
        records = system._serialize_raw_sessions([system.raw_sessions["session_1"]])
        evidence_sha = audit.content_hash(records)
        upstream = {
            "SC": "Alpha",
            "PG": "None",
            "review_session_ids": ["session_1"],
        }
        audit.atomic_write_json(run / "upstream" / f"{case_id}.json", {
            "identity_sha256": audit.content_hash([run_sha, row]),
            "value": upstream,
            "value_sha256": audit.content_hash(upstream),
        })
        stage_input = {
            "stage": audit.AR_STAGE,
            "component": "AR",
            "evidence_sha256": evidence_sha,
            "question_sha256": audit.content_hash(row["question"]),
            "SC_sha256": audit.content_hash("Alpha"),
            "candidate_sha256": audit.content_hash("None"),
        }
        stage_identity = {
            "run_sha256": run_sha,
            "case_id": case_id,
            "stage": audit.AR_STAGE,
            "input": stage_input,
        }
        ar_diag = {
            "input_identity_sha256": audit.content_hash(stage_input),
            "candidate_sha256": audit.content_hash("None"),
            "component": "AR",
        }
        stage_value = {
            "answer": "Alpha",
            "stages": [audit.AR_STAGE],
            "diagnostics": ar_diag,
        }
        audit.atomic_write_json(
            run / "stages_budget_3"
            / f"{audit.content_hash([case_id, audit.AR_STAGE])}.json",
            {
                "identity": stage_identity,
                "identity_sha256": audit.content_hash(stage_identity),
                "value": stage_value,
                "value_sha256": audit.content_hash(stage_value),
            },
        )
        for arm in audit.RUN_ARMS:
            answer = (
                "Alpha" if arm == "SC" else "None" if arm == "PG" else _answers()[arm]
            )
            stages = [audit.AR_STAGE, "FACTORIAL/EDIT/test"] if arm in audit.FACTORIAL_ARMS else []
            results.append({
                "case_id": case_id,
                "group_id": row["group_id"],
                "arm": arm,
                "budget_calls": 3,
                "answer": answer,
                "answer_sha256": audit.content_hash(answer),
                "status": "ok",
                "stages": stages,
                "diagnostics": {
                    "stage_diagnostics": {
                        audit.AR_STAGE: ar_diag,
                        "FACTORIAL/EDIT/test": {
                            "candidate_sha256": audit.content_hash("Alpha"),
                        },
                    },
                    "input_identity": {"evidence_sha256": evidence_sha},
                },
            })
    audit.write_jsonl_once(run / "results.jsonl", results)
    audit.atomic_write_json(run / "manifest.json", {
        "identity": identity,
        "identity_sha256": run_sha,
        "status": "generated",
        "results_sha256": audit.file_sha(run / "results.jsonl"),
    })
    return data, run


def test_prepare_attach_use_only_reader_pool_and_exact_ar(tmp_path, monkeypatch):
    data, run = _make_factorial_fixture(tmp_path)
    original_open = Path.open

    def prevent_gold_read(path, *args, **kwargs):
        if path.name in {"targets.jsonl", "scores.jsonl"}:
            pytest.fail("Blind audit attempted to open gold or old score")
        return original_open(path, *args, **kwargs)

    output = tmp_path / "audit"
    with monkeypatch.context() as isolated:
        isolated.setattr(Path, "open", prevent_gold_read)
        prepared = audit.prepare(data, output)
        attached = audit.attach(data, run, output)
    assert prepared["main_questions"] == 250
    assert attached["packet_count"] == 300
    packets = audit.read_jsonl(output / "blind_packets.jsonl")
    mappings = audit.read_jsonl(output / "private_mapping.jsonl")
    assert len(packets) == len(mappings) == 300
    assert all("PRIVATE_UNSEEN_SOURCE" not in packet["records"] for packet in packets)
    assert all("session_2:turn=0" not in mapping["source_ids"] for mapping in mappings)
    assert all("None" not in [
        packet["answers"][ord(letter) - ord("A")]["text"]
        for letter, arm in mapping["letter_to_arm"].items() if arm == audit.BASELINE
    ] for packet, mapping in zip(packets, mappings, strict=True))
    first = next(mapping for mapping in mappings if mapping["pass_name"] == "primary")
    assert first["answer_sha256"][
        next(label for label, arm in first["letter_to_arm"].items()
             if arm == audit.BASELINE)
    ] == audit.content_hash("Alpha")
    assert first["original_prompt_sha256"] == audit.content_hash(
        audit.render_prompt(packets[mappings.index(first)])
    )
    with monkeypatch.context() as changed:
        changed.setattr(audit, "AUDIT_INSTRUCTIONS", audit.AUDIT_INSTRUCTIONS + "\nchanged")
        with pytest.raises(ValueError, match="identity or file hashes changed"):
            audit._load_attachment(output)


def test_gateway_blind_prepare_attach_and_pending_summary_need_no_credentials(
    tmp_path, monkeypatch, capsys,
):
    data, run = _make_factorial_fixture(tmp_path)
    output = tmp_path / "blind_gateway"
    monkeypatch.setattr(gateway, "bootstrap", lambda: pytest.fail("Unneeded credentials"))
    assert gateway.main([
        "blind", "prepare", "--data", str(data), "--output", str(output),
    ]) == 0
    assert gateway.main([
        "blind", "attach", "--data", str(data), "--run", str(run),
        "--output", str(output),
    ]) == 0
    assert gateway.main(["blind", "summarize", "--output", str(output)]) == 2
    assert json.loads((output / "audit_summary.json").read_text())["status"] == "pending"
    assert not (output / "physical_traces").exists()
    assert "Unneeded credentials" not in capsys.readouterr().err


def test_gateway_blind_judge_bootstraps_and_scrubs_raw_errors(monkeypatch, capsys):
    calls = []
    fake_audit = SimpleNamespace(main=lambda argv: calls.append(("audit", argv)) or 0)
    monkeypatch.setitem(sys.modules, "audit_evimem_edit_blind", fake_audit)
    monkeypatch.setattr(gateway, "bootstrap", lambda: calls.append(("bootstrap",)))
    assert gateway.main(["blind", "--", "judge", "--output", "offline"]) == 0
    assert calls == [("bootstrap",), ("audit", ["judge", "--output", "offline"])]
    calls.clear()

    def fail(_argv):
        raise RuntimeError("PRIVATE_EXCEPTION_TEXT_NEVER_PRINT")

    fake_audit.main = fail
    assert gateway.main(["blind", "judge", "--output", "offline"]) == 1
    output = capsys.readouterr()
    assert "RuntimeError" in output.err
    assert "PRIVATE_EXCEPTION_TEXT_NEVER_PRINT" not in output.err
    assert gateway.main(["blind", "unknown"]) == 2
    assert calls == [("bootstrap",)]


def test_schema_retry_is_cached_and_physical_attempts_counted(tmp_path):
    (packet, mapping), _ = _packet_pair()
    good = json.dumps(_judgment(packet, mapping))
    texts = ['{"assessments":[]}', good]
    calls = []

    def create(**request):
        calls.append(request)
        content = texts.pop(0)
        return ChatCompletion.model_validate({
            "id": f"offline-{len(calls)}",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.2-2025-12-11",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 30,
                "total_tokens": 130,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        })

    client = SimpleNamespace(
        max_retries=0,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    attachment = {"identity_sha256": "frozen-audit"}
    first = audit._judge_one(
        packet, mapping, attachment, _protocol(), tmp_path, client,
    )
    assert first["schema_attempt"] == 2
    assert first["usage"]["calls"] == 2
    assert first["usage"]["observed_physical_usage"]["calls"] == 2
    assert all(call["reasoning_effort"] == "none" for call in calls)
    assert all(call["max_completion_tokens"] == 4096 for call in calls)
    second = audit._judge_one(
        packet, mapping, attachment, _protocol(), tmp_path, client,
    )
    assert second == first and len(calls) == 2
    logical_path = next((tmp_path / "logical_traces").glob("**/*.json"))
    logical = json.loads(logical_path.read_text())
    logical["response_sha256"] = "tampered"
    logical_path.write_text(json.dumps(logical))
    with pytest.raises(ValueError, match="logical trace differs"):
        audit._judge_one(packet, mapping, attachment, _protocol(), tmp_path, client)
    assert len(calls) == 2


def test_wrong_snapshot_is_pending_and_resumes_with_physical_cost(tmp_path):
    (packet, mapping), _ = _packet_pair()
    models = ["gpt-5.2-2025-12-12", "gpt-5.2-2025-12-11"]
    calls = []

    def create(**request):
        calls.append(request)
        return ChatCompletion.model_validate({
            "id": f"offline-{len(calls)}",
            "object": "chat.completion",
            "created": 1,
            "model": models.pop(0),
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(_judgment(packet, mapping))},
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 30,
                "total_tokens": 130,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        })

    client = SimpleNamespace(
        max_retries=0,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    attachment = {"identity_sha256": "frozen-audit"}
    with pytest.raises(Exception, match="Physical completion failed"):
        audit._judge_one(packet, mapping, attachment, _protocol(), tmp_path, client)
    checkpoint = tmp_path / "judge_checkpoints" / f"{packet['packet_id']}.json"
    assert not checkpoint.exists()
    recovered = audit._judge_one(
        packet, mapping, attachment, _protocol(), tmp_path, client,
    )
    assert recovered["status"] == "complete" and recovered["schema_attempt"] == 1
    assert recovered["usage"]["calls"] == 1
    assert recovered["usage"]["failed_attempts"] == 1
    assert recovered["usage"]["observed_physical_usage"]["calls"] == 2
    physical = audit.write_physical_usage(tmp_path)
    assert physical["successful_calls"] == physical["failed_calls"] == 1
    assert physical["observed_response_models"] == [
        "gpt-5.2-2025-12-11", "gpt-5.2-2025-12-12",
    ]
    assert len(calls) == 2


def test_incomplete_physical_usage_has_nullable_bill(tmp_path):
    record = {
        "schema_version": 1,
        "status": "error",
        "attempt_id": "offline-incomplete",
        "model": "gpt-5.2",
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "usage_complete": False,
        },
        "elapsed_seconds": 1.0,
    }
    record["record_sha256"] = audit.content_hash(record)
    audit.atomic_write_json(tmp_path / "physical_traces" / "attempt.json", record)
    report = audit._summary_physical_usage(tmp_path)
    assert report["calls"] == 1 and report["failed_calls"] == 1
    assert report["token_accounting_status"] == "incomplete"
    assert report["input_tokens"] is None
    assert report["input_plus_output_tokens"] is None
    assert report["observed_partial_token_sums"]["input_tokens"] == 0
    assert report["by_model"]["gpt-5.2"]["output_tokens"] is None
    assert json.loads((tmp_path / "physical_usage.json").read_text())["usage_complete"] is False


def test_claim_and_answer_denominators_are_distinct():
    (packet, mapping), _ = _packet_pair()
    assessment = next(
        entry for entry in _judgment(packet, mapping)["assessments"]
        if mapping["letter_to_arm"][entry["label"]] == "NO_SOURCE_PATCH"
    )
    mapping = {**mapping, "inverse_probability_weight": 4.0}
    report = audit._arm_summary(
        "NO_SOURCE_PATCH", [(mapping, assessment, True)],
    )
    assert report["questions"]["raw_denominator"] == 1
    assert report["questions"]["weighted_denominator"] == 4.0
    assert report["changed_answer_diagnostic"]["raw_denominator"] == 1
    assert report["changed_answer_diagnostic"]["new_or_changed_claims"]["raw_denominator"] == 1
    assert report["changed_answer_diagnostic"]["new_or_changed_claims"]["verdicts"][
        "unsupported"
    ]["weighted_rate_among_new_claims"] == 1.0


def test_paired_audit_adequacy_keeps_refusals_and_uncertainty_distinct():
    def assessment(support: str, sufficiency: str) -> dict[str, str]:
        return {"factual_support": support, "answer_sufficiency": sufficiency}

    assert audit._audit_adequacy(assessment("no_factual_claim", "sufficient")) == "adequate"
    assert audit._audit_adequacy(assessment("no_factual_claim", "insufficient")) == "inadequate"
    assert audit._audit_adequacy(assessment("no_factual_claim", "uncertain")) == "uncertain"
    assert audit._audit_adequacy(assessment("unsupported", "uncertain")) == "inadequate"
    assert audit._audit_adequacy(assessment("uncertain", "sufficient")) == "uncertain"
    with pytest.raises(ValueError, match="validated support"):
        audit._audit_adequacy(assessment("unknown", "sufficient"))
    with pytest.raises(ValueError, match="validated support"):
        audit._audit_adequacy({"factual_support": "supported"})

    cases = [
        ("c1", 2.0, assessment("supported", "sufficient"),
         assessment("unsupported", "sufficient")),
        ("c2", 3.0, assessment("unsupported", "sufficient"),
         assessment("no_factual_claim", "sufficient")),
        ("c3", 5.0, assessment("supported", "uncertain"),
         assessment("no_factual_claim", "uncertain")),
    ]
    primary = {(case_id, audit.BASELINE): baseline
               for case_id, _weight, baseline, _answer in cases}
    rows = [
        ({"case_id": case_id, "inverse_probability_weight": weight}, answer, True)
        for case_id, weight, _baseline, answer in cases
    ]
    report = audit._paired_audit_adequacy_summary("SOURCE_PATCH", rows, primary)
    assert report["raw_question_denominator"] == 3
    assert report["weighted_question_denominator"] == 10.0
    assert report["adequate_to_inadequate"]["raw_count"] == 1
    assert report["adequate_to_inadequate"]["weighted_count"] == 2.0
    assert report["adequate_to_inadequate"]["weighted_ar_status_denominator"] == 2.0
    assert report["inadequate_to_adequate"]["raw_count"] == 1
    assert report["inadequate_to_adequate"]["weighted_count"] == 3.0
    assert report["matrix"]["uncertain"]["uncertain"]["raw_count"] == 1
    assert report["matrix"]["uncertain"]["uncertain"]["weighted_count"] == 5.0


def test_same_text_judge_disagreement_is_not_counted_as_edit_harm():
    (packet, mapping), _ = _packet_pair()
    assessments = {
        mapping["letter_to_arm"][entry["label"]]: entry
        for entry in _judgment(packet, mapping)["assessments"]
    }
    mapping["inverse_probability_weight"] = 4.0
    primary = {("case_1", arm): entry for arm, entry in assessments.items()}
    baseline_rows = [(mapping, assessments[audit.BASELINE], False)]
    consistent = audit._same_answer_primary_consistency(primary, baseline_rows)
    assert consistent["raw_same_answer_pairs"] == 1
    assert consistent["weighted_same_answer_pairs"] == 4.0
    assert consistent["dimensions"]["audit_adequacy"]["raw_agreeing_pairs"] == 1

    # The same text can receive conflicting blind judgments. Keep both intact.
    assessments["NO_SOURCE_REWRITE"]["answer_sufficiency"] = "insufficient"
    diagnostic = audit._same_answer_primary_consistency(primary, baseline_rows)
    assert diagnostic["dimensions"]["factual_support"]["raw_agreeing_pairs"] == 1
    assert diagnostic["dimensions"]["answer_sufficiency"]["raw_agreeing_pairs"] == 0
    assert diagnostic["dimensions"]["audit_adequacy"]["raw_agreeing_pairs"] == 0
    arm_rows = [(mapping, assessments["NO_SOURCE_REWRITE"], False)]
    transitions = audit._arm_audit_adequacy_summary(
        "NO_SOURCE_REWRITE", arm_rows, primary,
    )
    unchanged = transitions["by_answer_text_change"]["unchanged"]
    assert unchanged["adequate_to_inadequate"]["raw_count"] == 1
    assert unchanged["adequate_to_inadequate"]["weighted_count"] == 4.0
    assert transitions["by_answer_text_change"]["changed"]["raw_question_denominator"] == 0
