#!/usr/bin/env python3
"""Offline paired IPW contrasts of the frozen blind audit; never call a model.

Only a separate artifact directory is written. The 50 reverse packets validate
the audit but never enter any population rate or bootstrap draw.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_evimem_edit_blind as blind  # noqa: E402

PLAN = ROOT / "experiments/evimem_edit_blind_factorial_analysis_plan_20261111.json"
PLAN_SHA256 = "39a897b8f83976e26035e4549d5d9cf592d211debdc5f012878f67428c4bd943"
STUDY = "source_edit_blind_factorial_analysis_v1"
ARMS = ("SOURCE_PATCH", "NO_SOURCE_PATCH", "SOURCE_REWRITE", "NO_SOURCE_REWRITE")
BASELINE = "AR_BASELINE"
STATUSES = ("adequate", "inadequate", "uncertain")
COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens")
PRIMARY = (
    "adequate",
    "changed_with_unsupported_new_claim",
    "changed_adequate_to_inadequate",
    "changed_inadequate_to_adequate",
)
SECONDARY = (
    "changed_adequate_to_inadequate_given_ar_adequate",
    "changed_inadequate_to_adequate_given_ar_inadequate",
)


class IntegrityError(ValueError):
    """A frozen input cannot support the declared analysis."""


class Inspector:
    def __init__(self):
        self.checks: Counter[str] = Counter()
        self.files: dict[str, str] = {}

    def check(self, condition: bool, label: str) -> None:
        self.checks[label] += 1
        if not condition:
            raise IntegrityError(label)

    def number(self, actual: Any, expected: Any, label: str) -> None:
        self.check(
            (actual is None and expected is None)
            or (
                type(actual) in (int, float)
                and type(expected) in (int, float)
                and math.isfinite(actual)
                and math.isfinite(expected)
                and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8)
            ),
            label,
        )

    def read(self, path: Path) -> Any:
        self.files[str(path.resolve())] = blind.file_sha(path)
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                return json.load(stream)
        return json.loads(path.read_text(encoding="utf-8"))


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def adequacy(assessment: dict[str, Any]) -> str:
    support, sufficiency = assessment["factual_support"], assessment["answer_sufficiency"]
    if support == "unsupported" or sufficiency == "insufficient":
        return "inadequate"
    if sufficiency == "sufficient" and support in {"supported", "no_factual_claim"}:
        return "adequate"
    return "uncertain"


def checked_questions(sample, attachment, packets, mappings, complete, protocol, check):
    """Verify membership/weights/order before exposing a paired statistical row."""
    identity = sample["identity"]
    check.check(sample["identity_sha256"] == blind.content_hash(identity), "sample_identity")
    check.check(sample["cases_sha256"] == blind.content_hash(sample["cases"]), "sample_cases")
    check.check(identity["study"] == blind.STUDY, "sample_study")
    for key in ("protocol_sha256", "inputs_sha256", "population_count"):
        check.check(identity[key] == attachment["identity"][key], "sample_attachment_binding")
    selected = {row["case_id"]: row for row in sample["cases"]}
    check.check(len(selected) == len(sample["cases"]) == 250, "unique_250_sample")
    counts = Counter(row["group_id"] for row in selected.values())
    check.check(len(counts) == 10 and set(counts.values()) == {25}, "ten_strata_of_25")
    check.check(set(counts) == set(identity["group_counts"]), "sample_group_identity")
    check.check(
        sum(identity["group_counts"].values()) == identity["population_count"],
        "population_group_total",
    )
    for row in selected.values():
        size = identity["group_counts"][row["group_id"]]
        check.check(type(size) is int and size >= 25, "group_population_size")
        check.check(
            row["group_population_size"] == size and row["group_sample_size"] == 25,
            "case_sample_sizes",
        )
        check.number(row["inclusion_probability"], 25 / size, "inclusion_probability")
        check.number(row["inverse_probability_weight"], size / 25, "ipw_weight")
    seed = protocol["population"]["hash_seed"]
    reverse_ids = set()
    for group in counts:
        ids = [cid for cid, row in selected.items() if row["group_id"] == group]
        ordered = sorted(
            ids,
            key=lambda cid: (
                blind.content_hash([blind.STUDY, seed, "sample", group, cid]),
                cid,
            ),
        )
        check.check(
            [selected[cid]["within_group_rank"] for cid in ordered] == list(range(1, 26)),
            "sample_rank_order",
        )
        reverse_ids.update(
            sorted(
                ids,
                key=lambda cid: (
                    blind.content_hash([blind.STUDY, seed, "reverse", group, cid]),
                    cid,
                ),
            )[:5]
        )
    check.check(
        reverse_ids == {cid for cid, row in selected.items() if row["reverse_order_diagnostic"]},
        "reverse_hash_selection",
    )
    seen, questions = set(), {}
    packet_ids = set()
    for packet in packets:
        pid = packet["packet_id"]
        check.check(pid not in packet_ids, "unique_packet_id")
        packet_ids.add(pid)
        mapping = mappings[pid]
        cid, pass_name = mapping["case_id"], mapping["pass_name"]
        check.check(cid in selected and pass_name in {"primary", "reverse"}, "packet_membership")
        key = (cid, pass_name)
        check.check(key not in seen, "unique_case_pass")
        seen.add(key)
        check.check(
            pid == blind.content_hash([blind.STUDY, seed, "packet", cid, pass_name]),
            "packet_id_formula",
        )
        chosen = selected[cid]
        for field in ("group_id", "inclusion_probability", "inverse_probability_weight"):
            check.check(mapping[field] == chosen[field], "mapping_sample_binding")
        order = sorted(
            (BASELINE, *ARMS),
            key=lambda arm: (
                blind.content_hash([blind.STUDY, seed, "order", cid, arm]),
                arm,
            ),
        )
        if pass_name == "reverse":
            order.reverse()
        check.check(
            mapping["letter_to_arm"] == dict(zip("ABCDE", order, strict=True)), "blind_label_order"
        )
        assessments = {
            mapping["letter_to_arm"][entry["label"]]: entry
            for entry in complete[pid]["judgment"]["assessments"]
        }
        hashes = {
            arm: mapping["answer_sha256"][letter]
            for letter, arm in mapping["letter_to_arm"].items()
        }
        if pass_name == "primary":
            questions[cid] = {
                "case_id": cid,
                "group_id": chosen["group_id"],
                "weight": chosen["inverse_probability_weight"],
                "assessments": assessments,
                "hashes": hashes,
                "packet": packet,
            }
    check.check(
        seen == {(cid, "primary") for cid in selected} | {(cid, "reverse") for cid in reverse_ids},
        "exact_250_plus_50_membership",
    )
    for packet in packets:
        mapping = mappings[packet["packet_id"]]
        if mapping["pass_name"] != "reverse":
            continue
        question = questions[mapping["case_id"]]
        for letter, arm in mapping["letter_to_arm"].items():
            check.check(
                mapping["answer_sha256"][letter] == question["hashes"][arm], "reverse_same_answers"
            )
        check.check(
            all(packet[key] == question["packet"][key] for key in ("question", "records")),
            "reverse_same_evidence",
        )
    check.number(
        math.fsum(q["weight"] for q in questions.values()),
        identity["population_count"],
        "ipw_population_total",
    )
    return [questions[cid] for cid in sorted(questions)]


def endpoint_values(question, arm):
    assessment = question["assessments"][arm]
    before = adequacy(question["assessments"][BASELINE])
    after = adequacy(assessment)
    changed = question["hashes"][arm] != question["hashes"][BASELINE]
    harm = changed and before == "adequate" and after == "inadequate"
    repair = changed and before == "inadequate" and after == "adequate"
    return {
        "adequate": (after == "adequate", True),
        "changed_with_unsupported_new_claim": (
            changed
            and any(c["verdict"] == "unsupported" for c in assessment["new_or_changed_claims"]),
            True,
        ),
        "changed_adequate_to_inadequate": (harm, True),
        "changed_inadequate_to_adequate": (repair, True),
        SECONDARY[0]: (harm, before == "adequate"),
        SECONDARY[1]: (repair, before == "inadequate"),
    }


def conversation_draws(group_count, draws, seed):
    sampled = np.random.default_rng(seed).integers(0, group_count, size=(draws, group_count))
    frequencies = np.zeros((draws, group_count), dtype=np.int64)
    for column in range(group_count):
        np.add.at(frequencies, (np.arange(draws), sampled[:, column]), 1)
    return frequencies


def interval(values, scale=1.0):
    valid = np.isfinite(values)
    return {
        "ci95": (np.percentile(values[valid], [2.5, 97.5], method="linear") * scale).tolist()
        if valid.any()
        else None,
        "valid_draws": int(valid.sum()),
        "invalid_draws": int((~valid).sum()),
    }


def estimate(questions, plan, *, draws=None, seed=None):
    """Use a shared frequency matrix and weighted group numerators/denominators."""
    names = sorted({q["group_id"] for q in questions})
    if not names:
        raise ValueError("At least one conversation is required")
    index = {name: i for i, name in enumerate(names)}
    seen = [q["case_id"] for q in questions]
    if len(seen) != len(set(seen)):
        raise IntegrityError("duplicate_statistical_question")
    boot = plan["estimation"]["bootstrap"]
    frequencies = conversation_draws(
        len(names), draws or boot["draws"], boot["seed"] if seed is None else seed
    )
    output = {}
    for endpoint in (*PRIMARY, *SECONDARY):
        rates, replicates, arm_results = {}, {}, {}
        for arm in ARMS:
            numerators = np.zeros(len(names))
            denominators = np.zeros(len(names))
            raw_numerator = raw_denominator = 0
            for question in questions:
                weight = question["weight"]
                if not math.isfinite(weight) or weight <= 0:
                    raise IntegrityError("invalid_statistical_weight")
                numerator, denominator = endpoint_values(question, arm)[endpoint]
                group = index[question["group_id"]]
                numerators[group] += weight * numerator
                denominators[group] += weight * denominator
                raw_numerator += int(numerator)
                raw_denominator += int(denominator)
            weighted_numerator, weighted_denominator = numerators.sum(), denominators.sum()
            rates[arm] = ratio(float(weighted_numerator), float(weighted_denominator))
            denominator_draws = frequencies @ denominators
            replicate = np.full(len(frequencies), np.nan)
            np.divide(
                frequencies @ numerators,
                denominator_draws,
                out=replicate,
                where=denominator_draws > 0,
            )
            replicates[arm] = replicate
            ci = interval(replicate)
            arm_results[arm] = {
                "rate": rates[arm],
                "ci95_rate": ci.pop("ci95"),
                **ci,
                "raw_numerator": raw_numerator,
                "raw_denominator": raw_denominator,
                "weighted_numerator": float(weighted_numerator),
                "weighted_denominator": float(weighted_denominator),
                "group_totals": {
                    name: {"numerator": float(numerators[i]), "denominator": float(denominators[i])}
                    for i, name in enumerate(names)
                },
            }
        contrasts = {}
        for name, coefficients in plan["contrasts"].items():
            point = (
                None
                if any(rates[arm] is None for arm in coefficients)
                else math.fsum(
                    coefficient * rates[arm] for arm, coefficient in coefficients.items()
                )
                * 100
            )
            values = sum(coefficient * replicates[arm] for arm, coefficient in coefficients.items())
            ci = interval(values, 100)
            contrasts[name] = {
                "coefficients": coefficients,
                "delta_pp": point,
                "ci95_pp": ci.pop("ci95"),
                **ci,
            }
        output[endpoint] = {"arms": arm_results, "contrasts": contrasts}
    return {
        "endpoints": output,
        "group_order": names,
        "draws": len(frequencies),
        "conversation_frequency_sha256": hashlib.sha256(
            np.asarray(frequencies, dtype="<i8").tobytes()
        ).hexdigest(),
    }


def transition_summary(questions, arm, stratum="all"):
    rows = [
        q
        for q in questions
        if stratum == "all"
        or ((q["hashes"][arm] != q["hashes"][BASELINE]) == (stratum == "changed"))
    ]
    matrix = {
        before: {after: {"raw_count": 0, "weighted_count": 0.0} for after in STATUSES}
        for before in STATUSES
    }
    for question in rows:
        before = adequacy(question["assessments"][BASELINE])
        after = adequacy(question["assessments"][arm])
        matrix[before][after]["raw_count"] += 1
        matrix[before][after]["weighted_count"] += question["weight"]
    return {
        "raw_question_denominator": len(rows),
        "weighted_question_denominator": math.fsum(q["weight"] for q in rows),
        "matrix": matrix,
    }


def diagnostics(questions):
    consistency = {
        dimension: {"raw_agreeing_pairs": 0, "weighted_agreeing_pairs": 0.0}
        for dimension in ("factual_support", "answer_sufficiency", "audit_adequacy")
    }
    raw_pairs = 0
    weighted_pairs = 0.0
    for question in questions:
        for left, right in combinations((BASELINE, *ARMS), 2):
            if question["hashes"][left] != question["hashes"][right]:
                continue
            raw_pairs += 1
            weighted_pairs += question["weight"]
            a, b = question["assessments"][left], question["assessments"][right]
            for dimension, tally in consistency.items():
                agrees = (
                    adequacy(a) == adequacy(b)
                    if dimension == "audit_adequacy"
                    else (a[dimension] == b[dimension])
                )
                tally["raw_agreeing_pairs"] += int(agrees)
                tally["weighted_agreeing_pairs"] += question["weight"] * agrees
    for tally in consistency.values():
        tally["raw_pair_agreement_rate"] = ratio(tally["raw_agreeing_pairs"], raw_pairs)
        tally["weighted_pair_agreement_rate"] = ratio(
            tally["weighted_agreeing_pairs"], weighted_pairs
        )
    total = math.fsum(q["weight"] for q in questions)
    return {
        "same_answer_primary_consistency": {
            "raw_same_answer_pairs": raw_pairs,
            "weighted_same_answer_pairs": weighted_pairs,
            "dimensions": consistency,
            "interpretation": (
                "Original anonymous judgments retained; disagreements measure judge drift."
            ),
        },
        "audit_adequacy_rates": {
            arm: {
                status: {
                    "raw_count": sum(adequacy(q["assessments"][arm]) == status for q in questions),
                    "weighted_rate": math.fsum(
                        q["weight"] for q in questions if adequacy(q["assessments"][arm]) == status
                    )
                    / total,
                }
                for status in STATUSES
            }
            for arm in (BASELINE, *ARMS)
        },
        "transitions_vs_ar": {
            arm: {
                stratum: transition_summary(questions, arm, stratum)
                for stratum in ("all", "changed", "unchanged")
            }
            for arm in ARMS
        },
        "changed_answer_descriptive": {arm: changed_answer_summary(questions, arm) for arm in ARMS},
        "unchanged_transition_interpretation": (
            "Unchanged-text transitions are judge disagreement, not editing harm or repair."
        ),
    }


def changed_answer_summary(questions, arm):
    """Each enumerated claim inherits its question weight; zero claims stay undefined."""
    changed = [q for q in questions if q["hashes"][arm] != q["hashes"][BASELINE]]
    total_weight = math.fsum(q["weight"] for q in questions)
    changed_weight = math.fsum(q["weight"] for q in changed)
    claims = [
        (q["weight"], claim)
        for q in changed
        for claim in q["assessments"][arm]["new_or_changed_claims"]
    ]
    claim_weight = math.fsum(weight for weight, _ in claims)
    result = {
        "raw_denominator": len(changed),
        "weighted_denominator": changed_weight,
        "weighted_change_rate_all_questions": ratio(changed_weight, total_weight),
    }
    for verdict in ("unsupported", "uncertain"):
        selected = [
            q
            for q in changed
            if any(
                claim["verdict"] == verdict
                for claim in q["assessments"][arm]["new_or_changed_claims"]
            )
        ]
        weight = math.fsum(q["weight"] for q in selected)
        tally = {
            "raw_count": len(selected),
            "weighted_count": weight,
            "weighted_rate_among_changed_answers": ratio(weight, changed_weight),
        }
        if verdict == "unsupported":
            tally["weighted_rate_all_questions"] = ratio(weight, total_weight)
        result["has_" + verdict + "_new_claim"] = tally
    preservation = {}
    for verdict in ("yes", "no", "uncertain"):
        selected = [
            q
            for q in changed
            if q["assessments"][arm]["preserves_baseline_supported_information"] == verdict
        ]
        weight = math.fsum(q["weight"] for q in selected)
        preservation[verdict] = {
            "raw_count": len(selected),
            "weighted_count": weight,
            "weighted_rate_among_changed_answers": ratio(weight, changed_weight),
        }
    result["preserves_supported_baseline_information"] = preservation
    verdicts = {}
    for verdict in ("supported", "unsupported", "uncertain"):
        selected = [weight for weight, claim in claims if claim["verdict"] == verdict]
        weight = math.fsum(selected)
        verdicts[verdict] = {
            "raw_count": len(selected),
            "weighted_count": weight,
            "weighted_rate_among_new_claims": ratio(weight, claim_weight),
        }
    result["new_or_changed_claims"] = {
        "raw_denominator": len(claims),
        "weighted_denominator": claim_weight,
        "verdicts": verdicts,
    }
    return result


def verify_numeric_tree(expected, declared, check, label):
    for key, value in expected.items():
        check.check(key in declared, label + "_field")
        if isinstance(value, dict):
            verify_numeric_tree(value, declared[key], check, label)
        else:
            check.number(declared[key], value, label)


def reverse_diagnostic(questions, packets, mappings, complete):
    primary = {q["case_id"]: q["assessments"] for q in questions}
    counts = {arm: Counter() for arm in (BASELINE, *ARMS)}
    for packet in packets:
        pid = packet["packet_id"]
        mapping = mappings[pid]
        if mapping["pass_name"] != "reverse":
            continue
        for assessment in complete[pid]["judgment"]["assessments"]:
            arm = mapping["letter_to_arm"][assessment["label"]]
            original = primary[mapping["case_id"]][arm]
            counts[arm]["questions"] += 1
            counts[arm]["same_factual_support"] += (
                assessment["factual_support"] == original["factual_support"]
            )
            counts[arm]["same_answer_sufficiency"] += (
                assessment["answer_sufficiency"] == original["answer_sufficiency"]
            )
    return {
        arm: {
            **tally,
            "factual_support_agreement": ratio(tally["same_factual_support"], tally["questions"]),
            "answer_sufficiency_agreement": ratio(
                tally["same_answer_sufficiency"], tally["questions"]
            ),
        }
        for arm, tally in counts.items()
    }


def verify_summary(questions, summary, attachment_sha, diagnostic, check):
    check.check(
        summary["status"] == "complete" and summary["main_questions"] == 250,
        "completed_primary_summary",
    )
    check.check(summary["attachment_sha256"] == attachment_sha, "summary_attachment_hash")
    for arm in (BASELINE, *ARMS):
        report = summary["population_estimates"][arm]
        total = math.fsum(q["weight"] for q in questions)
        check.number(report["questions"]["raw_denominator"], len(questions), "summary_n")
        check.number(report["questions"]["weighted_denominator"], total, "summary_weighted_n")
        for verdict in ("sufficient", "insufficient", "uncertain"):
            chosen = [
                q for q in questions if q["assessments"][arm]["answer_sufficiency"] == verdict
            ]
            section = report["answer_sufficiency"][verdict]
            weight = math.fsum(q["weight"] for q in chosen)
            for field, value in (
                ("raw_count", len(chosen)),
                ("weighted_count", weight),
                ("weighted_rate", weight / total),
            ):
                check.number(section[field], value, "summary_sufficiency")
        factual = [
            q for q in questions if q["assessments"][arm]["factual_support"] != "no_factual_claim"
        ]
        factual_weight = math.fsum(q["weight"] for q in factual)
        section = report["factual_support"]
        check.number(section["raw_factual_answer_denominator"], len(factual), "summary_factual_n")
        check.number(
            section["weighted_factual_answer_denominator"], factual_weight, "summary_factual_weight"
        )
        check.number(
            section["raw_no_factual_claim_answers"],
            len(questions) - len(factual),
            "summary_no_factual_claim_n",
        )
        check.number(
            section["weighted_no_factual_claim_answers"],
            total - factual_weight,
            "summary_no_factual_claim_weight",
        )
        for verdict in ("supported", "unsupported", "uncertain"):
            chosen = [q for q in factual if q["assessments"][arm]["factual_support"] == verdict]
            weight = math.fsum(q["weight"] for q in chosen)
            for field, value in (
                ("raw_count", len(chosen)),
                ("weighted_count", weight),
                ("weighted_rate_among_factual_answers", ratio(weight, factual_weight)),
            ):
                check.number(section["verdicts"][verdict][field], value, "summary_factual_support")
        if arm == BASELINE:
            continue
        verify_numeric_tree(
            diagnostic["changed_answer_descriptive"][arm],
            report["changed_answer_diagnostic"],
            check,
            "summary_changed_claim_rates",
        )
        original = summary["audit_adequacy_transitions_vs_ar"]["arms"][arm]
        for stratum, actual in diagnostic["transitions_vs_ar"][arm].items():
            declared = original if stratum == "all" else original["by_answer_text_change"][stratum]
            for key in ("raw_question_denominator", "weighted_question_denominator"):
                check.number(declared[key], actual[key], "summary_transition_denominator")
            for before in STATUSES:
                for after in STATUSES:
                    for field in ("raw_count", "weighted_count"):
                        check.number(
                            declared["matrix"][before][after][field],
                            actual["matrix"][before][after][field],
                            "summary_transition",
                        )
    declared = summary["same_answer_primary_judge_consistency"]
    actual = diagnostic["same_answer_primary_consistency"]
    for key in ("raw_same_answer_pairs", "weighted_same_answer_pairs"):
        check.number(declared[key], actual[key], "summary_same_answer_pairs")
    for dimension, fields in actual["dimensions"].items():
        for field, value in fields.items():
            check.number(
                declared["dimensions"][dimension][field], value, "summary_same_answer_agreement"
            )


def safe_usage(records):
    complete = all(row["usage"]["usage_complete"] for row in records)
    observed = {key: sum(row["usage"][key] for row in records) for key in COUNTS}
    latency_known = all(row.get("physical_latency_available", True) for row in records)
    return {
        "calls": len(records),
        "usage_complete": complete,
        **{key: observed[key] if complete else None for key in COUNTS},
        "observed_partial_token_sums": observed,
        "requests_without_complete_usage": sum(
            not row["usage"]["usage_complete"] for row in records
        ),
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in records)
        if latency_known
        else None,
    }


def verify_traces(directory, attachment, packets, mappings, complete, protocol, check):
    identity = attachment["identity_sha256"]
    judge = protocol["judge"]
    packet_map = {p["packet_id"]: p for p in packets}
    physical, logical, requests, errors = [], {}, {}, []
    physical_by_id = {}
    for kind in ("physical_traces", "logical_traces"):
        for path in sorted((directory / kind).rglob("*.json")):
            row = check.read(path)
            saved_hash = row.pop("record_sha256", None)
            check.check(saved_hash == blind.content_hash(row), "trace_content_hash")
            check.check(row["identity_sha256"] == identity, "trace_audit_identity")
            md = row["metadata"]
            pid, stage = md["case_id"], md["stage"]
            check.check(
                pid in packet_map and stage in {"BLIND_AUDIT/attempt_1", "BLIND_AUDIT/attempt_2"},
                "trace_packet_stage",
            )
            check.check(
                md
                == {
                    "case_id": pid,
                    "question_id": pid,
                    "stage": stage,
                    "expected_response_model": judge["expected_response_model"],
                },
                "trace_metadata",
            )
            check.check(row["model"] == judge["model"], "trace_model")
            check.check(row["status"] in {"complete", "error"}, "trace_status")
            check.check(
                type(row["usage"]["usage_complete"]) is bool
                and all(
                    type(row["usage"][key]) is int and row["usage"][key] >= 0 for key in COUNTS
                ),
                "trace_usage_schema",
            )
            if kind == "physical_traces":
                check.check(row["attempt_id"] not in physical_by_id, "unique_physical_attempt")
                physical_by_id[row["attempt_id"]] = row
                physical.append(row)
                check.check(
                    row["reasoning_effort"] == judge["reasoning_effort"]
                    and row["max_output_tokens"] == judge["max_output_tokens"],
                    "physical_parameters",
                )
                if row["status"] == "complete":
                    check.check(
                        row["response_model"] == judge["expected_response_model"],
                        "physical_snapshot",
                    )
            else:
                key = (pid, stage)
                check.check(
                    key not in logical and row["status"] == "complete", "unique_logical_stage"
                )
                logical[key] = row
    for path in sorted((directory / "request_traces").rglob("*.json.gz")):
        row = check.read(path)
        md = row["metadata"]
        key = (md["case_id"], md["stage"])
        check.check(row["identity_sha256"] == identity, "request_audit_identity")
        check.check(
            row["request_sha256"] == blind.content_hash([identity, row["request"]]), "request_hash"
        )
        check.check(
            row["cache_key_sha256"] == blind.content_hash([row["request_sha256"], md]),
            "cache_key_hash",
        )
        if row["status"] == "error":
            errors.append(row)
            continue
        check.check(row["status"] == "complete" and key not in requests, "unique_cached_request")
        check.check(row["response_sha256"] == blind.content_hash(row["response"]), "response_hash")
        response = row["response"]
        check.check(
            response["model"] == judge["expected_response_model"]
            and len(response["choices"]) == 1
            and response["choices"][0]["finish_reason"] == "stop",
            "cached_response_contract",
        )
        requests[key] = row
    check.check(set(requests) == set(logical), "all_logical_requests_cached")
    expected_keys = set()
    for pid, checkpoint in complete.items():
        attempt_count = checkpoint["schema_attempt"]
        check.check(type(attempt_count) is int and 1 <= attempt_count <= 2, "schema_attempt_cap")
        prompt = blind.render_prompt(packet_map[pid])
        for attempt in range(1, attempt_count + 1):
            key = (pid, f"BLIND_AUDIT/attempt_{attempt}")
            expected_keys.add(key)
            check.check(key in requests, "checkpoint_cached_request")
            trace = requests[key]
            request = {
                "model": judge["model"],
                "messages": [{"role": "user", "content": prompt}],
                "max_completion_tokens": judge["max_output_tokens"],
                "response_format": {"type": "json_object"},
                "reasoning_effort": judge["reasoning_effort"],
            }
            check.check(trace["request"] == request, "exact_blind_prompt_request")
            text = trace["response"]["choices"][0]["message"]["content"]
            try:
                validated = blind.validate_judgment(
                    text, packet_map[pid], set(mappings[pid]["source_ids"])
                )
            except blind.AuditResponseError as exc:
                check.check(attempt < attempt_count, "final_judgment_valid")
                prompt += (
                    "\n\nFORMAT VALIDATION FEEDBACK (repair the JSON response only): "
                    + str(exc)
                    + "\nReturn all five assessments again."
                )
            else:
                check.check(attempt == attempt_count, "retry_only_after_schema_error")
                check.check(validated == checkpoint["judgment"], "checkpoint_response_binding")
                check.check(
                    checkpoint["response_sha256"] == blind.content_hash(text)
                    and checkpoint["prompt_sha256"] == blind.content_hash(prompt),
                    "checkpoint_prompt_response_hash",
                )
    check.check(set(requests) == expected_keys, "no_extra_logical_requests")
    for key, row in logical.items():
        original = physical_by_id.get(row["source_physical_attempt_id"])
        check.check(
            original is not None and original["status"] == "complete", "logical_physical_origin"
        )
        for field in (
            "metadata",
            "request_sha256",
            "cache_key_sha256",
            "response_sha256",
            "usage",
            "elapsed_seconds",
        ):
            check.check(row[field] == original[field], "logical_origin_content")
        for field in ("metadata", "request_sha256", "cache_key_sha256", "response_sha256"):
            check.check(row[field] == requests[key][field], "logical_cached_content")
    failures = [row for row in physical if row["status"] == "error"]
    for row in physical:
        key = (row["metadata"]["case_id"], row["metadata"]["stage"])
        check.check(key in requests, "physical_final_request")
        for field in ("metadata", "request_sha256", "cache_key_sha256"):
            check.check(row[field] == requests[key][field], "physical_exact_request_binding")
    check.check(
        Counter(row["cache_key_sha256"] for row in errors)
        == Counter(row["cache_key_sha256"] for row in failures),
        "physical_error_trace_counts",
    )
    return {
        "logical_successful_requests": safe_usage(list(logical.values())),
        "physical_all_attempts": safe_usage(physical),
        "physical_successes": safe_usage([row for row in physical if row["status"] == "complete"]),
        "physical_failures": safe_usage(failures),
        "completed_judgments": len(complete),
        "judgments_using_schema_retry": sum(
            row["schema_attempt"] == 2 for row in complete.values()
        ),
        "failed_physical_attempts": len(failures),
        "scope": "Physical errors and schema retries are retained; unknown token totals are null.",
    }


def analyze(directory, plan_path=PLAN, protocol_path=blind.DEFAULT_PROTOCOL):
    directory = Path(directory).resolve()
    check = Inspector()
    plan = check.read(Path(plan_path))
    check.check(blind.file_sha(plan_path) == PLAN_SHA256, "frozen_analysis_plan_hash")
    check.check(plan["study"] == STUDY and tuple(plan["arms"]) == ARMS, "analysis_plan_identity")
    info = {"study": STUDY, "analysis_plan_sha256": PLAN_SHA256, "audit_input": str(directory)}
    for path in (Path(__file__), Path(blind.__file__), Path(protocol_path)):
        check.files[str(path.resolve())] = blind.file_sha(path)
    required = (
        "sample.json",
        "attachment.json",
        "blind_packets.jsonl",
        "private_mapping.jsonl",
        "audit_summary.json",
    )
    absent = [name for name in required if not (directory / name).exists()]
    if absent:
        return {"status": "pending", **info, "missing_files": absent, "estimates": None}
    attachment, packets, mappings, protocol = blind._load_attachment(directory, protocol_path)
    for name in required:
        check.files[str((directory / name).resolve())] = blind.file_sha(directory / name)
    sample = check.read(directory / "sample.json")
    summary = check.read(directory / "audit_summary.json")
    complete, missing = blind._checked_judge_results(
        directory,
        attachment,
        packets,
        mappings,
        protocol,
    )
    if missing or summary.get("status") != "complete":
        return {
            "status": "pending",
            **info,
            "missing_judgments": sorted(missing),
            "source_summary_status": summary.get("status"),
            "estimates": None,
        }
    for pid in complete:
        path = directory / "judge_checkpoints" / f"{pid}.json"
        check.files[str(path.resolve())] = blind.file_sha(path)
    questions = checked_questions(sample, attachment, packets, mappings, complete, protocol, check)
    diagnostic = diagnostics(questions)
    reverse = reverse_diagnostic(questions, packets, mappings, complete)
    verify_numeric_tree(
        reverse, summary["reverse_order_position_diagnostic"], check, "summary_reverse_diagnostic"
    )
    diagnostic["reverse_order_position_diagnostic"] = {
        "arms": reverse,
        "interpretation": (
            "Unweighted agreement on the fixed 50-case diagnostic subsample; "
            "excluded from all population estimates and bootstrap draws."
        ),
    }
    verify_summary(
        questions, summary, blind.file_sha(directory / "attachment.json"), diagnostic, check
    )
    usage = verify_traces(directory, attachment, packets, mappings, complete, protocol, check)
    result = estimate(questions, plan)
    # Hash readback prevents a concurrent writer from mixing different audit snapshots.
    for path, sha in check.files.items():
        check.check(blind.file_sha(Path(path)) == sha, "stable_input_snapshot")
    return {
        "status": "complete",
        **info,
        "main_questions": len(questions),
        "reverse_questions_excluded": 50,
        "population_weight": math.fsum(q["weight"] for q in questions),
        "estimates": result,
        "diagnostics": diagnostic,
        "usage": usage,
        "bootstrap": plan["estimation"]["bootstrap"],
        "reporting_limits": plan["reporting_limits"],
        "primary_endpoint_definitions": plan["outcomes"],
        "secondary_endpoint_definitions": plan["secondary_conditional_rates"],
        "source_audit_summary_sha256": blind.file_sha(directory / "audit_summary.json"),
        "integrity": {
            "checks_performed": sum(check.checks.values()),
            "checks": dict(sorted(check.checks.items())),
            "file_sha256": check.files,
        },
    }


def output_path_checked(output, source):
    output, source = Path(output).resolve(), Path(source).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Output must be separate from the audit inputs")
    if output.is_relative_to(ROOT / "data") or any(
        path.name == "runtime" or (path / "campaign.json").exists()
        for path in (output, *output.parents)
    ):
        raise ValueError("Output cannot be inside data, a frozen campaign, or its runtime")
    if output.exists():
        if not output.is_dir():
            raise ValueError("Output must be an artifact directory")
        if any(output.iterdir()):
            try:
                existing = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise ValueError("Nonempty output lacks an existing analysis identity") from None
            if (
                existing.get("study") != STUDY
                or existing.get("analysis_plan_sha256") != PLAN_SHA256
                or existing.get("audit_input") != str(source)
            ):
                raise ValueError("Output contains a different artifact or audit analysis")
    return output


def markdown(report):
    if report["status"] != "complete":
        return "Blind factorial analysis is pending. No estimates were computed.\n"
    lines = [
        "Exploratory blind-audit source × locality analysis",
        "",
        f"250 primary questions; {report['population_weight']:g} population weight. "
        "The 50 reverse repetitions are excluded.",
        "",
        "Intervals use 50,000 paired whole-conversation IPW ratio resamples. "
        "They are conditional on the fixed sampled questions and one judge realization.",
        "",
        "The ten conversations are fixed sampling strata. These intervals describe "
        "exploratory variation across conversations; they are not design-based "
        "within-stratum finite-population sampling intervals and do not cover "
        "repeated judging or regenerated answers.",
        "",
    ]

    def percent(value):
        return "undefined" if value is None else f"{value * 100:.2f}%"

    same = report["diagnostics"]["same_answer_primary_consistency"]
    dimensions = same["dimensions"]
    agreement = {
        name: percent(value["weighted_pair_agreement_rate"])
        for name, value in dimensions.items()
    }
    lines.extend(
        [
            f"Primary identical-answer agreement across {same['raw_same_answer_pairs']} "
            f"anonymous pairs (IPW pair weight {same['weighted_same_answer_pairs']:g}): "
            f"factual support {agreement['factual_support']}, "
            f"sufficiency {agreement['answer_sufficiency']}, "
            f"adequacy {agreement['audit_adequacy']}.",
            "",
            "The adequacy endpoint below retains these original judgments. Unchanged-text "
            "transitions are judge disagreement and are excluded from "
            "the changed-transition endpoints.",
            "",
            "| Arm | Unchanged answers | Adequate → inadequate (raw / IPW count) | "
            "Inadequate → adequate (raw / IPW count) |",
            "|---|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        unchanged = report["diagnostics"]["transitions_vs_ar"][arm]["unchanged"]
        adverse = unchanged["matrix"]["adequate"]["inadequate"]
        favorable = unchanged["matrix"]["inadequate"]["adequate"]
        lines.append(
            f"| {arm} | {unchanged['raw_question_denominator']} | "
            f"{adverse['raw_count']} / {adverse['weighted_count']:.3f} | "
            f"{favorable['raw_count']} / {favorable['weighted_count']:.3f} |"
        )
    lines.extend(
        [
            "",
            "| Endpoint | Contrast | Difference (pp) | 95% interval (pp) | Valid draws |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for endpoint, result in report["estimates"]["endpoints"].items():
        for contrast, effect in result["contrasts"].items():
            point = "undefined" if effect["delta_pp"] is None else f"{effect['delta_pp']:.3f}"
            ci = effect["ci95_pp"]
            interval_text = "undefined" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            lines.append(
                f"| {endpoint} | {contrast} | {point} | {interval_text} | {effect['valid_draws']} |"
            )
    lines.extend(["", *report["reporting_limits"], ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--analysis-plan", type=Path, default=PLAN)
    parser.add_argument("--protocol", type=Path, default=blind.DEFAULT_PROTOCOL)
    args = parser.parse_args(argv)
    output = output_path_checked(args.output_dir, args.audit_dir)
    report = analyze(args.audit_dir, args.analysis_plan, args.protocol)
    output.mkdir(parents=True, exist_ok=True)
    blind.atomic_write_json(output / "summary.json", report)
    (output / "SUMMARY.md").write_text(markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(output),
                "analysis_plan_sha256": report["analysis_plan_sha256"],
            }
        )
    )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
