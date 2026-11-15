"""Offline statistical and integrity checks; fake clients never contact a model."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import summarize_evimem_edit_blind_factorial as analysis  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "blind_test_fixtures",
    ROOT / "tests/test_evimem_edit_blind_audit.py",
)
assert SPEC and SPEC.loader
fixtures = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixtures)
blind = analysis.blind


def plan():
    return json.loads(analysis.PLAN.read_text())


def assessment(status):
    return {
        "factual_support": "uncertain" if status == "uncertain" else "supported",
        "answer_sufficiency": "insufficient" if status == "inadequate" else "sufficient",
        "new_or_changed_claims": [],
    }


def question(cid, group, weight, statuses, *, baseline="adequate", changed=True):
    return {
        "case_id": cid,
        "group_id": group,
        "weight": weight,
        "assessments": {
            analysis.BASELINE: assessment(baseline),
            **{
                arm: assessment(status) for arm, status in zip(analysis.ARMS, statuses, strict=True)
            },
        },
        "hashes": {
            analysis.BASELINE: "old",
            **{arm: arm if changed else "old" for arm in analysis.ARMS},
        },
    }


def test_declared_plan_is_frozen_and_all_contrasts_retained():
    assert blind.file_sha(analysis.PLAN) == analysis.PLAN_SHA256
    declared = plan()
    assert declared["declaration_status"] == "declared_before_blind_judgments"
    assert declared["estimation"]["bootstrap"]["draws"] == 50000
    assert declared["estimation"]["bootstrap"]["seed"] == 20261111
    assert len(declared["contrasts"]) == 7
    assert set(declared["outcomes"]) == set(analysis.PRIMARY)


def test_ipw_ratio_and_paired_bootstrap_match_direct_resampling():
    questions = [
        question("a", "group_a", 1, ["adequate", "inadequate", "adequate", "adequate"]),
        question("b", "group_b", 9, ["inadequate", "adequate", "adequate", "inadequate"]),
    ]
    actual = analysis.estimate(questions, plan(), draws=101, seed=123)
    adequacy = actual["endpoints"]["adequate"]
    assert adequacy["arms"]["SOURCE_PATCH"]["rate"] == pytest.approx(0.1)
    assert adequacy["arms"]["NO_SOURCE_PATCH"]["rate"] == pytest.approx(0.9)
    sampled = np.random.default_rng(123).integers(0, 2, size=(101, 2))
    direct = {name: [] for name in plan()["contrasts"]}
    for draw in sampled:
        rows = [questions[index] for index in draw]
        rates = {
            arm: sum(
                q["weight"] * (q["assessments"][arm]["answer_sufficiency"] == "sufficient")
                for q in rows
            )
            / sum(q["weight"] for q in rows)
            for arm in analysis.ARMS
        }
        for name, coefficients in plan()["contrasts"].items():
            direct[name].append(
                sum(rates[arm] * coefficient for arm, coefficient in coefficients.items()) * 100
            )
    for name, values in direct.items():
        effect = adequacy["contrasts"][name]
        assert effect["ci95_pp"] == pytest.approx(np.percentile(values, [2.5, 97.5]))
        assert effect["valid_draws"] == 101 and effect["invalid_draws"] == 0
    assert adequacy["contrasts"]["source_at_patch"]["delta_pp"] == pytest.approx(-80)


def test_identical_arm_outcomes_have_zero_width_paired_contrast():
    rows = [
        question(str(i), f"g{i}", i + 1, [status] * 4)
        for i, status in enumerate(["adequate", "inadequate", "adequate"])
    ]
    result = analysis.estimate(rows, plan(), draws=200)["endpoints"]["adequate"]
    for effect in result["contrasts"].values():
        assert effect["delta_pp"] == 0
        assert effect["ci95_pp"] == [0, 0]


def test_zero_conditional_denominator_is_null_for_points_and_draws():
    rows = [question("q", "g", 10, ["adequate"] * 4)]
    result = analysis.estimate(rows, plan(), draws=20)["endpoints"][analysis.SECONDARY[1]]
    for value in result["arms"].values():
        assert value["rate"] is None and value["ci95_rate"] is None
        assert value["raw_denominator"] == value["weighted_denominator"] == 0
        assert value["valid_draws"] == 0 and value["invalid_draws"] == 20
    for value in result["contrasts"].values():
        assert value["delta_pp"] is None and value["ci95_pp"] is None
        assert value["invalid_draws"] == 20


def test_conditional_denominator_is_common_ar_status_with_invalid_draws_counted():
    rows = [
        question("q1", "g1", 2, ["inadequate", "adequate", "inadequate", "adequate"]),
        question("q2", "g2", 6, ["adequate"] * 4, baseline="inadequate"),
    ]
    result = analysis.estimate(rows, plan(), draws=100, seed=8)["endpoints"]
    primary = result["changed_adequate_to_inadequate"]["arms"]
    conditional = result[analysis.SECONDARY[0]]["arms"]
    assert primary["SOURCE_PATCH"]["rate"] == 0.25
    assert conditional["SOURCE_PATCH"]["rate"] == 1
    assert conditional["NO_SOURCE_PATCH"]["rate"] == 0
    assert {r["weighted_denominator"] for r in conditional.values()} == {2}
    samples = np.random.default_rng(8).integers(0, 2, size=(100, 2))
    invalid = int(np.all(samples == 1, axis=1).sum())
    assert 0 < invalid < 100
    assert {r["invalid_draws"] for r in conditional.values()} == {invalid}


def test_unchanged_judge_drift_never_becomes_changed_transition():
    row = question("q", "g", 7, ["inadequate", "adequate", "uncertain", "adequate"], changed=False)
    values = analysis.endpoint_values(row, "SOURCE_PATCH")
    assert values["adequate"] == (False, True)
    assert values["changed_adequate_to_inadequate"] == (False, True)
    report = analysis.diagnostics([row])
    assert (
        report["transitions_vs_ar"]["SOURCE_PATCH"]["unchanged"]["matrix"]["adequate"][
            "inadequate"
        ]["weighted_count"]
        == 7
    )
    assert report["transitions_vs_ar"]["SOURCE_PATCH"]["changed"]["raw_question_denominator"] == 0
    same = report["same_answer_primary_consistency"]
    assert same["raw_same_answer_pairs"] == 10
    assert same["weighted_same_answer_pairs"] == 70
    assert same["dimensions"]["audit_adequacy"]["raw_pair_agreement_rate"] == 0.3


def test_unsupported_claim_indicator_counts_answers_not_claims():
    changed = question("q", "g", 3, ["adequate"] * 4)
    changed["assessments"]["SOURCE_PATCH"]["new_or_changed_claims"] = [
        {"verdict": "unsupported"},
        {"verdict": "unsupported"},
        {"verdict": "uncertain"},
    ]
    result = analysis.estimate([changed], plan(), draws=5)["endpoints"][
        "changed_with_unsupported_new_claim"
    ]["arms"]["SOURCE_PATCH"]
    assert result["raw_numerator"] == result["raw_denominator"] == 1
    assert result["weighted_numerator"] == result["weighted_denominator"] == 3


def test_uncertain_is_separate_and_sufficient_refusal_can_be_adequate():
    row = question("q", "g", 1, ["uncertain"] * 4, baseline="uncertain")
    assert (
        analysis.endpoint_values(row, "SOURCE_PATCH")["changed_adequate_to_inadequate"][0] is False
    )
    assert (
        analysis.endpoint_values(row, "SOURCE_PATCH")["changed_inadequate_to_adequate"][0] is False
    )
    assert (
        analysis.adequacy(
            {"factual_support": "no_factual_claim", "answer_sufficiency": "sufficient"}
        )
        == "adequate"
    )


def test_duplicate_questions_and_invalid_weights_rejected():
    row = question("q", "g", 1, ["adequate"] * 4)
    with pytest.raises(analysis.IntegrityError, match="duplicate_statistical_question"):
        analysis.estimate([row, row], plan(), draws=1)
    row["weight"] = float("nan")
    with pytest.raises(analysis.IntegrityError, match="invalid_statistical_weight"):
        analysis.estimate([row], plan(), draws=1)


def fake_client(texts):
    def create(**_request):
        text = texts.pop(0)
        if isinstance(text, Exception):
            raise text
        return ChatCompletion.model_validate(
            {
                "id": "offline",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.2-2025-12-11",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "total_tokens": 130,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }
        )

    return SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def test_trace_recovery_schema_retry_and_unknown_failed_usage(tmp_path):
    (packet, mapping), _ = fixtures._packet_pair()
    texts = [
        RuntimeError("offline failure"),
        '{"assessments":[]}',
        json.dumps(fixtures._judgment(packet, mapping)),
    ]
    client = fake_client(texts)
    attachment = {"identity_sha256": "offline-audit"}
    protocol = fixtures._protocol()
    with pytest.raises(Exception, match="Physical completion failed"):
        blind._judge_one(packet, mapping, attachment, protocol, tmp_path, client)
    result = blind._judge_one(packet, mapping, attachment, protocol, tmp_path, client)
    report = analysis.verify_traces(
        tmp_path,
        attachment,
        [packet],
        {packet["packet_id"]: mapping},
        {packet["packet_id"]: result},
        protocol,
        analysis.Inspector(),
    )
    assert report["logical_successful_requests"]["calls"] == 2
    assert report["physical_all_attempts"]["calls"] == 3
    assert report["failed_physical_attempts"] == report["judgments_using_schema_retry"] == 1
    assert report["physical_all_attempts"]["input_tokens"] is None
    assert report["physical_all_attempts"]["observed_partial_token_sums"]["input_tokens"] == 200
    assert report["physical_failures"]["output_tokens"] is None
    assert texts == []
    changed = copy.deepcopy(result)
    changed["response_sha256"] = "changed"
    with pytest.raises(analysis.IntegrityError, match="checkpoint_prompt_response_hash"):
        analysis.verify_traces(
            tmp_path,
            attachment,
            [packet],
            {packet["packet_id"]: mapping},
            {packet["packet_id"]: changed},
            protocol,
            analysis.Inspector(),
        )


@pytest.fixture(scope="module")
def completed_audit(tmp_path_factory):
    directory = tmp_path_factory.mktemp("blind_offline_analysis")
    data, run = fixtures._make_factorial_fixture(directory)
    output = directory / "audit"
    blind.prepare(data, output)
    blind.attach(data, run, output)
    attachment, packets, mappings, protocol = blind._load_attachment(output)
    for packet in packets:
        mapping = mappings[packet["packet_id"]]
        client = fake_client([json.dumps(fixtures._judgment(packet, mapping))])
        blind._judge_one(packet, mapping, attachment, protocol, output, client)
    blind.summarize(output)
    return output


def test_full_250_plus_50_analysis_is_read_only_and_reference_free(completed_audit, monkeypatch):
    before = {str(p): blind.file_sha(p) for p in completed_audit.rglob("*") if p.is_file()}
    original_open = Path.open

    def protect(path, *args, **kwargs):
        if path.name in {"targets.jsonl", "scores.jsonl"}:
            pytest.fail("Reference or score access")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", protect)
    monkeypatch.setattr(blind, "make_client", lambda *_args, **_kwargs: pytest.fail("Model call"))
    report = analysis.analyze(completed_audit)
    assert report["status"] == "complete"
    assert report["main_questions"] == 250 and report["reverse_questions_excluded"] == 50
    assert report["usage"]["completed_judgments"] == 300
    assert report["estimates"]["draws"] == 50000
    assert report["integrity"]["checks_performed"] > 1000
    rendered = analysis.markdown(report)
    assert "fixed sampling strata" in rendered
    assert "Primary identical-answer agreement" in rendered
    assert "Unchanged-text transitions are judge disagreement" in rendered
    assert rendered.index("anonymous pairs") < rendered.index("| adequate |")
    for endpoint, values in report["estimates"]["endpoints"].items():
        assert set(values["contrasts"]) == set(plan()["contrasts"])
        if endpoint in analysis.PRIMARY:
            assert {arm["raw_denominator"] for arm in values["arms"].values()} == {250}
    after = {str(p): blind.file_sha(p) for p in completed_audit.rglob("*") if p.is_file()}
    assert before == after


def test_membership_duplicate_and_weight_corruption_rejected(completed_audit):
    attachment, packets, mappings, protocol = blind._load_attachment(completed_audit)
    complete, missing = blind._checked_judge_results(
        completed_audit,
        attachment,
        packets,
        mappings,
        protocol,
    )
    assert not missing
    sample = json.loads((completed_audit / "sample.json").read_text())
    with pytest.raises(analysis.IntegrityError, match="unique_packet_id"):
        analysis.checked_questions(
            sample,
            attachment,
            packets + [packets[0]],
            mappings,
            complete,
            protocol,
            analysis.Inspector(),
        )
    bad = copy.deepcopy(mappings)
    bad[packets[0]["packet_id"]]["inverse_probability_weight"] *= 2
    with pytest.raises(analysis.IntegrityError, match="mapping_sample_binding"):
        analysis.checked_questions(
            sample, attachment, packets, bad, complete, protocol, analysis.Inspector()
        )


def test_original_summary_tampering_is_rejected(completed_audit):
    attachment, packets, mappings, protocol = blind._load_attachment(completed_audit)
    complete, _ = blind._checked_judge_results(
        completed_audit,
        attachment,
        packets,
        mappings,
        protocol,
    )
    sample = json.loads((completed_audit / "sample.json").read_text())
    questions = analysis.checked_questions(
        sample, attachment, packets, mappings, complete, protocol, analysis.Inspector()
    )
    summary = json.loads((completed_audit / "audit_summary.json").read_text())
    summary["population_estimates"]["SOURCE_PATCH"]["answer_sufficiency"]["sufficient"][
        "weighted_rate"
    ] = -1
    with pytest.raises(analysis.IntegrityError, match="summary_sufficiency"):
        analysis.verify_summary(
            questions,
            summary,
            blind.file_sha(completed_audit / "attachment.json"),
            analysis.diagnostics(questions),
            analysis.Inspector(),
        )


def test_pending_never_computes_estimates_or_creates_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(blind, "make_client", lambda *_args, **_kwargs: pytest.fail("Model call"))
    source = tmp_path / "missing_audit"
    report = analysis.analyze(source)
    assert report["status"] == "pending" and report["estimates"] is None
    assert not source.exists()


def test_output_cannot_overwrite_audit_data_or_frozen_runtime(tmp_path):
    source = tmp_path / "audit"
    for bad in (
        source,
        source / "analysis",
        tmp_path,
        ROOT / "data" / "analysis",
        tmp_path / "runtime" / "analysis",
    ):
        with pytest.raises(ValueError):
            analysis.output_path_checked(bad, source)
    assert (
        analysis.output_path_checked(tmp_path / "independent", source) == tmp_path / "independent"
    )


def test_nonempty_output_requires_same_analysis_identity(tmp_path):
    source, output = tmp_path / "audit", tmp_path / "artifact"
    output.mkdir()
    assert analysis.output_path_checked(output, source) == output
    (output / "keep.txt").write_text("Unrelated artifact")
    with pytest.raises(ValueError, match="Nonempty output"):
        analysis.output_path_checked(output, source)
    marker = {
        "study": analysis.STUDY,
        "analysis_plan_sha256": analysis.PLAN_SHA256,
        "audit_input": str(source),
    }
    (output / "summary.json").write_text(json.dumps(marker))
    assert analysis.output_path_checked(output, source) == output
    marker["study"] = "another_study"
    (output / "summary.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="different artifact"):
        analysis.output_path_checked(output, source)


def test_modified_analysis_plan_rejected(tmp_path):
    path = tmp_path / "changed_plan.json"
    changed = plan()
    changed["estimation"]["bootstrap"]["seed"] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(analysis.IntegrityError, match="frozen_analysis_plan_hash"):
        analysis.analyze(tmp_path / "missing", path)
