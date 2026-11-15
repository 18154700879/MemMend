#!/usr/bin/env python3
"""Analyze the frozen seven-arm LongMemEval-V2 trajectory transfer study.

No APIs are used. All complete registered cells are required; partial cohorts
need explicit smoke scope. Cost mixtures are selected using cost alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ARMS = (
    "BASE",
    "SELECTIVE_PATCH",
    "ALL_PATCH",
    "SELECTIVE_REWRITE",
    "GENERIC_1",
    "GENERIC_2",
    "CRITIQUE_REWRITE",
)
MAIN = "SELECTIVE_PATCH"
CONTRASTS = tuple(x for x in ARMS if x != MAIN)
FAMILIES = {"generic": ("BASE", "GENERIC_1", "GENERIC_2"), "critique": ("BASE", "CRITIQUE_REWRITE")}
SEED, DRAWS = 20261112, 50_000
TOKEN_KEYS = ("input_tokens", "output_tokens", "reasoning_tokens")
UNCERTAINTY = (
    "Exploratory 95% percentile intervals from 50,000 paired question bootstraps, "
    "seed 20261112, within each domain at its observed size. Conditional on the "
    "fixed questions, evidence and generated outputs. Shared histories preclude "
    "independent-source interpretation; these intervals do not estimate unseen-source "
    "generalization or model-generation variability. No multiplicity adjustment."
)
MIXTURE_NOTE = (
    "Retrospective expected-cost policies over fixed outputs, not new realized-budget "
    "runs. Adjacent cost-ordered points and weights use cost alone. Weights are fixed "
    "during question bootstrap; randomized assignment variability is not included."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def normalize_unknown_usage(value):
    """Never interpret a transport's partial token sum as complete usage."""
    if not isinstance(value, dict):
        return value
    result = {k: normalize_unknown_usage(v) for k, v in value.items()}
    if value.get("usage_complete") is False:
        result["observed_partial_token_sums"] = value.get(
            "observed_partial_token_sums", {k: value.get(k) for k in TOKEN_KEYS}
        )
        for key in TOKEN_KEYS:
            result[key] = None
    return result


def sum_usage(usages):
    values = [normalize_unknown_usage(v) for v in usages]
    result = {
        "calls": 0,
        "summed_request_seconds": 0.0,
        "observed_partial_token_sums": {k: 0 for k in TOKEN_KEYS},
    }
    for value in values:
        require(
            type(value.get("calls")) is int and value["calls"] >= 0,
            "Logical request count is missing",
        )
        result["calls"] += value["calls"]
    for key in TOKEN_KEYS:
        known = all(type(v.get(key)) is int and v[key] >= 0 for v in values)
        result[key] = sum(v[key] for v in values) if known else None
        partial = [v.get("observed_partial_token_sums", {}).get(key, v.get(key)) for v in values]
        result["observed_partial_token_sums"][key] = sum(
            v for v in partial if type(v) is int and v >= 0
        )
    elapsed = [v.get("elapsed_seconds") for v in values]
    result["summed_request_seconds"] = (
        sum(elapsed) if all(finite_number(v) for v in elapsed) else None
    )
    result["input_plus_output_tokens"] = (
        result["input_tokens"] + result["output_tokens"]
        if all(result[k] is not None for k in ("input_tokens", "output_tokens"))
        else None
    )
    result["token_usage_complete"] = all(result[k] is not None for k in TOKEN_KEYS)
    return result


def cost_summary(rows):
    revision = sum_usage([r["usage"] for r in rows])
    baseline = sum_usage([r["baseline_usage"] for r in rows])
    total = sum_usage([u for r in rows for u in (r["baseline_usage"], r["usage"])])
    for summary in (revision, baseline, total):
        summary["per_question"] = {
            k: summary[k] / len(rows) if summary[k] is not None else None
            for k in (
                "calls",
                "input_tokens",
                "output_tokens",
                "input_plus_output_tokens",
                "summed_request_seconds",
            )
        }
    return {
        "revision_only": revision,
        "fresh_reader": baseline,
        "fresh_reader_plus_revision": total,
        "historical_retrieval_cost": None,
    }


def validate_rows(rows, case_ids, targets, *, smoke=False):
    """Pair complete cells by ID, never by line order or surviving rows."""
    require(len(case_ids) == len(set(case_ids)) and case_ids, "Invalid frozen case identities")
    if not smoke:
        require(
            len(case_ids) == 451,
            "Primary analysis requires all 451 frozen cases; use --smoke explicitly",
        )
        require(
            Counter(targets[c]["domain"] for c in case_ids) == {"enterprise": 211, "web": 240},
            "Primary domain coverage differs from the frozen design",
        )
    expected = {(case, arm) for case in case_ids for arm in ARMS}
    by_key = {}
    for raw in rows:
        key = raw.get("case_id"), raw.get("arm")
        require(key in expected and key not in by_key, "Unexpected or duplicate scored cell")
        require(
            raw.get("status") == "complete" and type(raw.get("correct")) is bool,
            "Incomplete or nonbinary scored cell",
        )
        require(isinstance(raw.get("answer"), str) and raw["answer"], "Missing canonical answer")
        require(raw.get("answer_sha256") == content_hash(raw["answer"]), "Answer hash mismatch")
        require(
            isinstance(raw.get("score_key"), str) and raw["score_key"],
            "Missing frozen score identity",
        )
        require(
            type(raw.get("additional_logical_calls")) is int
            and 0 <= raw["additional_logical_calls"] <= 2,
            "Invalid additional call count",
        )
        require(
            raw.get("usage", {}).get("calls") == raw["additional_logical_calls"],
            "Logical stage and request counts disagree",
        )
        require(
            len(raw.get("stages", [])) == raw["additional_logical_calls"],
            "Logical stage list disagrees with its count",
        )
        target = targets[key[0]]
        row = dict(raw)
        for field in ("domain", "category", "question_type", "is_abstention_problem", "eval_name"):
            require(
                field not in raw or raw[field] == target[field],
                "Scoring metadata differs from frozen target",
            )
            row[field] = target[field]
        unknown = row["answer"].strip().lower() == "unknown"
        require(
            "is_unknown" not in raw or raw["is_unknown"] == unknown,
            "UNKNOWN flag differs from canonical answer",
        )
        require(
            not unknown or not row["correct"], "Native UNKNOWN must not receive correctness credit"
        )
        row["is_unknown"] = unknown
        by_key[key] = row
    require(set(by_key) == expected, "Missing registered case-by-arm scored cells")
    for case in case_ids:
        group = {a: by_key[case, a] for a in ARMS}
        base = group["BASE"]
        require(
            base["additional_logical_calls"] == 0 and base["stages"] == [],
            "BASE includes revision work",
        )
        require(
            type(base["baseline_usage"].get("calls")) is int
            and 1 <= base["baseline_usage"]["calls"] <= 2,
            "Missing or unexpected shared Reader requests",
        )
        answers = {}
        for row in group.values():
            require(
                row["baseline_usage"] == base["baseline_usage"],
                "Shared Reader costs differ across arms",
            )
            require(
                row["baseline_answer_sha256"] == base["answer_sha256"],
                "Arm has a different baseline answer",
            )
            require(
                type(row.get("routed")) is bool and row["routed"] == base["routed"],
                "Gate differs across arms",
            )
            score_identity = row["correct"], row["score_key"]
            if row["answer_sha256"] in answers:
                require(
                    answers[row["answer_sha256"]] == score_identity,
                    "Identical answers received different scores",
                )
            answers[row["answer_sha256"]] = score_identity
        patch, all_patch = group[MAIN], group["ALL_PATCH"]
        if base["routed"]:
            for key in ("answer_sha256", "stages", "usage", "additional_logical_calls"):
                require(
                    patch[key] == all_patch[key],
                    "Routed selective/all patch do not share exact executed work",
                )
        else:
            for arm in (MAIN, "SELECTIVE_REWRITE"):
                require(
                    group[arm]["answer_sha256"] == base["answer_sha256"]
                    and group[arm]["additional_logical_calls"] == 0,
                    "Unrouted selective arm changes answer or incurs revision calls",
                )
        require(
            group["GENERIC_1"]["additional_logical_calls"] == 1
            and group["GENERIC_2"]["additional_logical_calls"] == 2,
            "Generic revision operating point has wrong call count",
        )
        require(
            group["GENERIC_2"]["stages"][:1] == group["GENERIC_1"]["stages"],
            "GENERIC_1 is not the actual GENERIC_2 intermediate",
        )
        require(
            group["CRITIQUE_REWRITE"]["additional_logical_calls"] == 2,
            "Critique/rewrite does not contain two calls",
        )
    return by_key


def paired_bootstrap(outcomes, domains, *, draws=DRAWS, seed=SEED):
    """Exact paired question bootstrap via counts of joint binary-arm patterns."""
    outcomes = np.asarray(outcomes, dtype=np.int8)
    require(
        outcomes.ndim == 2 and outcomes.shape[1] == len(ARMS) and len(outcomes) == len(domains),
        "Malformed bootstrap outcome matrix",
    )
    require(np.isin(outcomes, (0, 1)).all(), "Bootstrap outcomes must be binary")
    rng = np.random.default_rng(seed)
    totals = np.zeros((draws, len(ARMS)), dtype=np.float64)
    for domain in sorted(set(domains)):
        subset = outcomes[np.asarray(domains) == domain]
        patterns, counts = np.unique(subset, axis=0, return_counts=True)
        # Multinomial joint-pattern counts are exactly equivalent to resampling
        # question indices within this domain, preserving every paired arm.
        for start in range(0, draws, 2000):
            stop = min(draws, start + 2000)
            sampled = rng.multinomial(len(subset), counts / len(subset), size=stop - start)
            totals[start:stop] += sampled @ patterns
    return totals / len(outcomes)


def interval(values):
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def metric(rows):
    return {
        "count": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None,
        "unknown_count": sum(r["is_unknown"] for r in rows),
    }


def cost_only_mixture(points, target_cost):
    """Return adjacent-bracket weights without ever accepting quality values."""
    if target_cost is None or any(value is None for _, value in points):
        return {"available": False, "reason": "unknown_cost"}
    require(
        finite_number(target_cost) and all(finite_number(v) for _, v in points),
        "Invalid mixture costs",
    )
    ordered = sorted(enumerate(points), key=lambda item: (item[1][1], item[0]))
    ordered = [point for _, point in ordered]
    for arm, value in ordered:
        if math.isclose(target_cost, value, rel_tol=1e-12, abs_tol=1e-12):
            return {
                "available": True,
                "weights": {arm: 1.0},
                "bracket_costs": [value, value],
                "expected_cost": value,
            }
    for (lower, low_cost), (upper, high_cost) in zip(ordered, ordered[1:]):
        if low_cost < target_cost < high_cost:
            weight = (target_cost - low_cost) / (high_cost - low_cost)
            return {
                "available": True,
                "weights": {lower: 1 - weight, upper: weight},
                "bracket_costs": [low_cost, high_cost],
                "expected_cost": (1 - weight) * low_cost + weight * high_cost,
            }
    return {"available": False, "reason": "target_not_bracketed"}


def summarize(rows, case_ids, targets, empty_context, *, smoke=False, draws=DRAWS, seed=SEED):
    paired = validate_rows(rows, case_ids, targets, smoke=smoke)
    domains = [targets[c]["domain"] for c in case_ids]
    outcomes = np.asarray(
        [[paired[c, a]["correct"] for a in ARMS] for c in case_ids], dtype=np.int8
    )
    boot = paired_bootstrap(outcomes, domains, draws=draws, seed=seed)
    main_index = ARMS.index(MAIN)
    operating_points = {}
    for index, arm in enumerate(ARMS):
        group = [paired[c, arm] for c in case_ids]
        predicates = {
            "domain": lambda r: r["domain"],
            "native_category": lambda r: r["category"],
            "combined_category": lambda r: r["category"].removesuffix("-abs"),
            "question_type": lambda r: r["question_type"],
            "premise": lambda r: "abstention" if r["is_abstention_problem"] else "ordinary",
            "frozen_evidence": lambda r: "empty" if empty_context[r["case_id"]] else "nonempty",
        }
        splits = {
            name: {
                label: metric([r for r in group if key(r) == label])
                for label in sorted({key(r) for r in group})
            }
            for name, key in predicates.items()
        }
        operating_points[arm] = {
            **metric(group),
            "accuracy_ci95": interval(boot[:, index]),
            "splits": splits,
            "cost": cost_summary(group),
            "changed_from_base": sum(
                r["answer_sha256"] != r["baseline_answer_sha256"] for r in group
            ),
            "routed_count": sum(r["routed"] for r in group),
            "operation_status_counts": dict(Counter(r["operation_status"] for r in group)),
        }
    contrasts = {}
    for comparator in CONTRASTS:
        index = ARMS.index(comparator)
        wins = int(np.sum((outcomes[:, main_index] == 1) & (outcomes[:, index] == 0)))
        losses = int(np.sum((outcomes[:, main_index] == 0) & (outcomes[:, index] == 1)))
        contrasts[comparator] = {
            "main_arm": MAIN,
            "comparator": comparator,
            "paired_wins": wins,
            "paired_losses": losses,
            "net_correct": wins - losses,
            "delta_accuracy": (wins - losses) / len(case_ids),
            "delta_accuracy_ci95": interval(boot[:, main_index] - boot[:, index]),
            "both_correct": int(np.sum((outcomes[:, main_index] == 1) & (outcomes[:, index] == 1))),
            "both_wrong": int(np.sum((outcomes[:, main_index] == 0) & (outcomes[:, index] == 0))),
        }
    mixtures = {}
    for family, arms in FAMILIES.items():
        for budget in ("calls", "input_plus_output_tokens"):
            costs = [
                (
                    arm,
                    operating_points[arm]["cost"]["fresh_reader_plus_revision"]["per_question"][
                        budget
                    ],
                )
                for arm in arms
            ]
            target_cost = operating_points[MAIN]["cost"]["fresh_reader_plus_revision"][
                "per_question"
            ][budget]
            value = {
                "family": family,
                "budget": budget,
                "cost_scope": "fresh_reader_plus_revision_per_question",
                "target_cost": target_cost,
                "family_costs": dict(costs),
                **cost_only_mixture(costs, target_cost),
            }
            if value["available"]:
                weights = value["weights"]
                accuracy = sum(w * operating_points[a]["accuracy"] for a, w in weights.items())
                mixture_boot = sum(w * boot[:, ARMS.index(a)] for a, w in weights.items())
                value.update(
                    accuracy=accuracy,
                    expected_correct=accuracy * len(case_ids),
                    accuracy_ci95=interval(mixture_boot),
                    main_minus_mixture=operating_points[MAIN]["accuracy"] - accuracy,
                    main_minus_mixture_ci95=interval(boot[:, main_index] - mixture_boot),
                )
            mixtures[f"{family}_{budget}"] = value
    return {
        "schema_version": 1,
        "status": "complete",
        "scope": "smoke_interface_check" if smoke else "primary_small451",
        "case_count": len(case_ids),
        "domain_counts": dict(Counter(domains)),
        "main_arm": MAIN,
        "arms": list(ARMS),
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "method": (
                "paired domain-stratified question bootstrap via equivalent "
                "joint-pattern multinomial draws"
            ),
            "interpretation": UNCERTAINTY,
        },
        "operating_points": operating_points,
        "paired_contrasts": contrasts,
        "expected_cost_mixtures": mixtures,
        "mixture_interpretation": MIXTURE_NOTE,
        "cost_interpretation": (
            "Logical standalone-arm costs charge shared work to each arm; physical requests "
            "are reported separately. Historical retrieval cost is unknown/excluded. Tokens "
            "are not currency prices. Summed request durations are not end-to-end latency."
        ),
    }


def load_complete_run(run, smoke=False):
    run = Path(run).resolve()
    manifest, progress = read_json(run / "manifest.json"), read_json(run / "progress.json")
    identity = manifest["identity"]
    require(manifest["identity_sha256"] == content_hash(identity), "Generation identity mismatch")
    require(
        progress.get("status") == "complete"
        and progress.get("identity_sha256") == manifest["identity_sha256"],
        "Generation is incomplete or has a different identity",
    )
    require(
        file_hash(run / "results.jsonl") == progress["results_sha256"], "Generation results changed"
    )
    protocol = identity["protocol"]
    analysis = protocol["analysis"]
    require(
        protocol.get("arms") == list(ARMS) and analysis.get("paired_contrasts") == list(CONTRASTS),
        "Analysis arm registration changed",
    )
    require(
        "50,000" in analysis["uncertainty"] and "20261112" in analysis["uncertainty"],
        "Registered bootstrap design changed",
    )
    require(
        smoke or (identity.get("limit") is None and not identity.get("preflight_case_ids")),
        "Preflight/subset run needs explicit --smoke",
    )
    data = Path(manifest["data"])
    data_manifest = read_json(data / "manifest.json")
    require(
        file_hash(data / "manifest.json") == identity["data_manifest_sha256"],
        "Frozen data manifest changed",
    )
    require(
        file_hash(data / "inputs.jsonl")
        == identity["inputs_sha256"]
        == data_manifest["inputs_sha256"],
        "Frozen native inputs changed",
    )
    require(
        file_hash(data / "targets.jsonl") == data_manifest["targets_sha256"],
        "Frozen targets changed",
    )
    targets = {r["case_id"]: r for r in read_jsonl(data / "targets.jsonl")}
    empty = {}
    with (data / "inputs.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            empty[row["case_id"]] = not row["memory_context"]
    evaluation = run / "evaluation"
    score_manifest, score_progress = (
        read_json(evaluation / "manifest.json"),
        read_json(evaluation / "progress.json"),
    )
    require(
        score_manifest["identity_sha256"] == content_hash(score_manifest["identity"]),
        "Scoring identity mismatch",
    )
    require(
        score_manifest["generation_identity_sha256"] == manifest["identity_sha256"],
        "Scoring belongs to a different generation run",
    )
    require(
        score_manifest["identity"]["generation_results_sha256"] == progress["results_sha256"],
        "Scoring refers to different generation outputs",
    )
    require(
        score_manifest["identity"]["targets_sha256"] == data_manifest["targets_sha256"],
        "Scoring target hash differs",
    )
    require(
        score_progress.get("status") == "complete" and score_progress.get("complete") is True,
        "Native scoring is incomplete",
    )
    require(
        score_progress.get("identity_sha256") == score_manifest["identity_sha256"]
        and score_progress.get("generation_identity_sha256") == manifest["identity_sha256"],
        "Scoring progress identity mismatch",
    )
    require(
        file_hash(evaluation / "results_scored.jsonl") == score_progress["results_scored_sha256"],
        "Scored results changed",
    )
    rows = read_jsonl(evaluation / "results_scored.jsonl")
    generated = {(r["case_id"], r["arm"]): r for r in read_jsonl(run / "results.jsonl")}
    require(
        len(generated) == len(identity["case_ids"]) * len(ARMS),
        "Generation export lacks registered cells",
    )
    for row in rows:
        require(
            row.get("scoring_identity_sha256") == score_manifest["identity_sha256"],
            "Scored row identity mismatch",
        )
        original = generated.get((row.get("case_id"), row.get("arm")))
        require(
            original is not None and all(row.get(k) == v for k, v in original.items()),
            "Scored row changed generation values",
        )
    provenance = {
        "run": str(run),
        "generation_identity_sha256": manifest["identity_sha256"],
        "generation_results_sha256": progress["results_sha256"],
        "scoring_identity_sha256": score_manifest["identity_sha256"],
        "results_scored_sha256": score_progress["results_scored_sha256"],
        "inputs_sha256": data_manifest["inputs_sha256"],
        "targets_sha256": data_manifest["targets_sha256"],
        "analysis_protocol": analysis,
        "analysis_script_sha256": file_hash(__file__),
    }
    physical = {
        "reader": normalize_unknown_usage(progress.get("physical_usage")),
        "judge": normalize_unknown_usage(score_progress.get("physical_usage")),
    }
    return rows, identity["case_ids"], targets, empty, provenance, physical


def fmt(value, decimals=2):
    return "unknown" if value is None else f"{value:,.{decimals}f}"


def render_markdown(summary):
    lines = [
        "# LongMemEval-V2 trajectory transfer",
        "",
        f"Scope: **{summary['scope']}**; {summary['case_count']} paired questions, "
        "all seven registered arms.",
        "",
        "| Arm | Correct / N | Accuracy | Revision calls / Q | Reader + revision calls / Q "
        "| Reader + revision tokens / Q |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, value in summary["operating_points"].items():
        cost = value["cost"]
        total_per_question = cost["fresh_reader_plus_revision"]["per_question"]
        lines.append(
            f"| {arm} | {value['correct']}/{value['count']} | {value['accuracy'] * 100:.2f}% "
            f"| {fmt(cost['revision_only']['per_question']['calls'])} "
            f"| {fmt(total_per_question['calls'])} "
            f"| {fmt(total_per_question['input_plus_output_tokens'], 0)}"
            " |"
        )
    lines.extend(
        [
            "",
            "## Paired SELECTIVE_PATCH comparisons",
            "",
            "Wins mean that SELECTIVE_PATCH is correct and the comparator is wrong; "
            "losses mean the reverse.",
            "",
            "| Comparator | Wins | Losses | Net correct | Difference (percentage points) "
            "| 95% interval |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, value in summary["paired_contrasts"].items():
        low, high = value["delta_accuracy_ci95"]
        lines.append(
            f"| {arm} | {value['paired_wins']} | {value['paired_losses']} "
            f"| {value['net_correct']:+d} | {100 * value['delta_accuracy']:+.2f} "
            f"| [{100 * low:+.2f}, {100 * high:+.2f}] |"
        )
    lines.extend(
        [
            "",
            UNCERTAINTY,
            "",
            "## Expected-cost controls",
            "",
            "| Family | Matched cost | Fixed weights | Expected accuracy "
            "| SELECTIVE_PATCH difference (pp) | 95% interval (pp) |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for value in summary["expected_cost_mixtures"].values():
        if value["available"]:
            weights = "; ".join(f"{a}: {w:.4f}" for a, w in value["weights"].items())
            low, high = value["main_minus_mixture_ci95"]
            lines.append(
                f"| {value['family']} | {value['budget']} | {weights} "
                f"| {100 * value['accuracy']:.2f}% | {100 * value['main_minus_mixture']:+.2f} "
                f"| [{100 * low:+.2f}, {100 * high:+.2f}] |"
            )
        else:
            lines.append(
                f"| {value['family']} | {value['budget']} "
                f"| unavailable: {value['reason']} | — | — | — |"
            )
    lines.extend(["", MIXTURE_NOTE, "", "## Native strata", ""])
    for name in ("domain", "combined_category", "premise", "frozen_evidence"):
        labels = summary["operating_points"]["BASE"]["splits"][name]
        lines.extend(
            [
                f"### {name}",
                "",
                "| Arm | " + " | ".join(labels) + " |",
                "|---|" + "---:|" * len(labels),
            ]
        )
        for arm, value in summary["operating_points"].items():
            cells = [value["splits"][name][label] for label in labels]
            lines.append(
                "| "
                + arm
                + " | "
                + " | ".join(
                    f"{v['correct']}/{v['count']} ({100 * v['accuracy']:.2f}%)" for v in cells
                )
                + " |"
            )
        lines.append("")
    lines.extend(
        [
            "## Resource accounting",
            "",
            summary["cost_interpretation"],
            "",
            "The JSON contains separate logical input/output token totals, observed partial "
            "token sums, all native category/type strata, and Reader/Judge physical usage "
            "including failures. Unknown token usage is null, not zero.",
            "",
            "This study uses previously exposed Small questions and fixed historical multimodal "
            "evidence. It evaluates final-chain transfer, not unseen data, fresh retrieval, "
            "Medium performance or joint Label-aware navigation.",
            "",
        ]
    )
    return "\n".join(lines)


def plot_quality_cost(summary, path):
    cache_root = Path(tempfile.gettempdir()) / "evimem_trajectory_plot_cache"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.fonttype": "none", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    colors = plt.get_cmap("tab10").colors
    # Fixed arm styles expose coincident operating points without moving data.
    styles = {
        "BASE": {"marker": "o", "s": 40, "zorder": 3},
        "SELECTIVE_PATCH": {"marker": "*", "s": 100, "zorder": 10},
        "ALL_PATCH": {"marker": "^", "s": 50, "zorder": 4},
        "SELECTIVE_REWRITE": {"marker": "o", "s": 160, "zorder": 5},
        "GENERIC_1": {"marker": "s", "s": 40, "zorder": 4},
        "GENERIC_2": {"marker": "D", "s": 100, "zorder": 5},
        "CRITIQUE_REWRITE": {"marker": "x", "s": 60, "zorder": 6},
    }
    for axis, budget, label in zip(
        axes,
        ("calls", "input_plus_output_tokens"),
        ("Fresh Reader + revision calls / question", "Fresh Reader + revision tokens / question"),
    ):
        missing = []
        for index, (arm, value) in enumerate(summary["operating_points"].items()):
            x = value["cost"]["fresh_reader_plus_revision"]["per_question"][budget]
            if x is None:
                missing.append(arm)
                continue
            outline = arm in {"SELECTIVE_REWRITE", "GENERIC_2"}
            color = (
                {"facecolors": "none", "edgecolors": colors[index]}
                if outline
                else {"color": colors[index]}
            )
            axis.scatter(
                x,
                100 * value["accuracy"],
                **styles[arm],
                **color,
                label=arm,
                gid=f"operating_point_{budget}_{arm}",
            )
        for index, family in enumerate(FAMILIES):
            mix = summary["expected_cost_mixtures"][f"{family}_{budget}"]
            if mix["available"]:
                axis.scatter(
                    mix["expected_cost"],
                    100 * mix["accuracy"],
                    marker="D" if index == 0 else "s",
                    facecolors="none",
                    edgecolors="black",
                    s=240 if index == 0 else 340,
                    label=f"{family.upper()} expected-cost mixture",
                    zorder=2,
                )
        axis.set(xlabel=label, ylabel="Native accuracy (%)", ylim=(0, 100))
        axis.grid(alpha=0.25)
        if missing:
            axis.text(
                0.01,
                0.02,
                "Unknown cost: " + ", ".join(missing),
                transform=axis.transAxes,
                fontsize=7,
                wrap=True,
            )
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=7)
    for handle in legend.legend_handles:
        if hasattr(handle, "set_sizes"):
            handle.set_sizes([45])
    fig.suptitle(
        f"LongMemEval-V2 Small: {summary['case_count']} paired questions ({summary['scope']})",
        fontsize=11,
    )
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def analyze(run, output, *, smoke=False):
    output = Path(output)
    require(not output.exists(), "Analysis output already exists; use a new directory")
    rows, case_ids, targets, empty, provenance, physical = load_complete_run(run, smoke)
    result = summarize(rows, case_ids, targets, empty, smoke=smoke)
    result.update(provenance=provenance, physical_usage=physical)
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (output / "SUMMARY.md").write_text(render_markdown(result))
    plot_quality_cost(result, output / "quality_cost.svg")
    return {
        "status": "complete",
        "scope": result["scope"],
        "cases": len(case_ids),
        "output": str(output.resolve()),
        "main_correct": result["operating_points"][MAIN]["correct"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Explicit interface-check scope; never a primary result",
    )
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.run, args.output, smoke=args.smoke)))


if __name__ == "__main__":
    main()
