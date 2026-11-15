#!/usr/bin/env python3
"""Audit the eight prespecified mechanism extensions; never call models or Judges.

Run --freeze-plan before analyzing the new arms. --allow-incomplete writes a
diagnostic progress report; formal output requires all 18 arms and 1,986 rows each.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from agents_memory.checkpoint import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "data/mechanism_extension_20260916"
DATASET = ROOT / "data/locomo10.json"
SAMPLES = 50000
SEED = 20260916
SPEC = importlib.util.spec_from_file_location(
    "mechanism_analysis", ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)

HISTORICAL = {
    "A3": "data/a16_full_20260912/full1986_paced90/a3_raw_sessions_adjacent_results.json",
    "A16": "data/a16_full_20260912/full1986_paced90/a16_source_list_review_results.json",
    "A18": "data/a18_reuse_a16_20260913/full1986/a18_a16_scope_review_results.json",
    "A19": "data/a19_premise_guard_20260914/full1986/a19_a18_premise_guard_results.json",
    "P1": "data/a20_path_ablation_20260915/full1986_p1_p2/"
    "a20_p1_abstain_only/a20_p1_abstain_only_results.json",
    "P2": "data/a20_path_ablation_20260915/full1986_p1_p2/"
    "a20_p2_restore_only/a20_p2_restore_only_results.json",
    "a18_plus_p1": "data/mechanism_ablation_20260915/paths/a18_plus_p1/a18_plus_p1_results.json",
    "p1_full_only": "data/mechanism_ablation_20260915/scope/p1_full_only/p1_full_only_results.json",
    "p1_retrieved_only": "data/mechanism_ablation_20260915/scope/"
    "p1_retrieved_only/p1_retrieved_only_results.json",
    "p1_frozen_proposals_no_verifier": "data/mechanism_ablation_20260915/paths/"
    "p1_frozen_proposals_no_verifier/p1_frozen_proposals_no_verifier_results.json",
}
FOCUS_ARMS = (
    "focus_proposer_only",
    "focus_verifier_only",
    "random_focus",
    "verifier_with_rationale",
    "focus_only",
    "no_focus_no_verifier",
)
CASCADE_ARMS = ("a3_a19_p1", "a16_a19_p1")
NEW_ARMS = (*FOCUS_ARMS, *CASCADE_ARMS)
STAGE_ARMS = ("A3", "A16", "A18", "A19", "P1", "P2", *CASCADE_ARMS)
FACTORIALS = {
    "a19_x_p1": {
        "factors": ["A19", "P1"],
        "arms": ["A18", "a18_plus_p1", "A19", "P1"],
        "scope": "Retrospective analysis of four previously completed arms.",
    },
    "proposer_focus_x_verifier_focus": {
        "factors": ["proposer_focus", "verifier_focus"],
        "arms": ["p1_full_only", "focus_verifier_only", "focus_proposer_only", "P1"],
        "scope": "Full history retained in all four arms; stage-specific focused excerpts.",
    },
    "focus_x_verifier": {
        "factors": ["focused_excerpts", "independent_verification"],
        "arms": ["no_focus_no_verifier", "p1_full_only", "p1_frozen_proposals_no_verifier", "P1"],
        "scope": "Verification-disabled cells condition on their corresponding frozen proposals.",
    },
}
CONTRASTS = {
    "x_main_effect": [-0.5, -0.5, 0.5, 0.5],
    "y_main_effect": [-0.5, 0.5, -0.5, 0.5],
    "interaction": [1, -1, -1, 1],
    "x_at_y0": [-1, 0, 1, 0],
    "x_at_y1": [0, -1, 0, 1],
    "y_at_x0": [-1, 1, 0, 0],
    "y_at_x1": [0, 0, -1, 1],
}
PAIRS = [
    ("A3", "A16"),
    ("A16", "A18"),
    ("A18", "A19"),
    ("A19", "P1"),
    ("A19", "P2"),
    ("P1", "P2"),
    ("a3_a19_p1", "a16_a19_p1"),
    *(
        ("P1", name)
        for name in (
            "a18_plus_p1",
            "p1_full_only",
            "p1_retrieved_only",
            "p1_frozen_proposals_no_verifier",
            *NEW_ARMS,
        )
    ),
]
DISPLAY_METRICS = (
    "memeval_f1_macro",
    "judge_mean",
    "nemori_f1_cat1_4",
    "nemori_bleu1_cat1_4",
)


def input_paths(campaign):
    paths = {name: ROOT / path for name, path in HISTORICAL.items()}
    paths.update(
        {name: campaign / "focus_mechanisms" / name / f"{name}_results.json" for name in FOCUS_ARMS}
    )
    paths.update(
        {name: campaign / "stage_cascade" / name / f"{name}_results.json" for name in CASCADE_ARMS}
    )
    return paths


def analysis_plan(campaign):
    """Freeze only configuration and existing controls, never inspect new scores."""
    return {
        "schema_version": 1,
        "n_expected_questions": 1986,
        "n_expected_conversations": 10,
        "dataset_sha256": analysis.sha(DATASET),
        "protocol_sha256": analysis.sha(campaign / "PROTOCOL.md"),
        "historical_input_sha256": {
            name: analysis.sha(ROOT / path) for name, path in HISTORICAL.items()
        },
        "input_paths": {name: str(path) for name, path in input_paths(campaign).items()},
        "new_arms": list(NEW_ARMS),
        "stage_table_order": list(STAGE_ARMS),
        "pairs_baseline_candidate": [list(pair) for pair in PAIRS],
        "factorials": FACTORIALS,
        "contrasts_in_00_01_10_11_order": CONTRASTS,
        "bootstrap": {"samples": SAMPLES, "seed": SEED, "unit": "whole_conversation"},
        "primary_metrics": list(DISPLAY_METRICS),
        "independent_test_set": False,
        "new_model_calls": 0,
    }


def freeze_or_validate_plan(campaign, create=False):
    path = campaign / "analysis_plan.json"
    expected = analysis_plan(campaign)
    if path.exists():
        existing = analysis.read(path)
        if existing.get("plan") != expected:
            raise ValueError(
                "Frozen analysis plan or historical inputs changed; do not overwrite it"
            )
        return existing
    if not create:
        raise ValueError("Missing frozen plan: first run --freeze-plan before new-arm analysis")
    record = {"frozen_at": datetime.now(timezone.utc).isoformat(), "plan": expected}
    atomic_write_json(path, record)
    return record


def aligned_rows(scored, arms, allow_incomplete=False):
    runs = {name: {r["question_id"]: r for r in scored[name]} for name in arms}
    if any(len(runs[name]) != len(scored[name]) for name in arms):
        raise ValueError("Duplicate question IDs in factorial arm")
    inventories = [set(run) for run in runs.values()]
    if not allow_incomplete and any(ids != inventories[0] for ids in inventories):
        raise ValueError("Factorial arms must have the same question inventory")
    common = sorted(set.intersection(*inventories))
    for qid in common:
        reference = runs[arms[0]][qid]
        if any(
            any(
                run[qid][k] != reference[k]
                for k in ("sample_id", "question", "ground_truth", "category")
            )
            for run in runs.values()
        ):
            raise ValueError(f"Factorial question identities differ: {qid}")
    return runs, common


def factorial(scored, arms, samples=SAMPLES, seed=SEED, allow_incomplete=False):
    """Preserve macro/micro estimands, including denominators under resampling."""
    if len(arms) != 4 or len(set(arms)) != 4:
        raise ValueError("A factorial requires four distinct arms in 00,01,10,11 order")
    if samples < 1:
        raise ValueError("Bootstrap samples must be positive")
    runs, ids = aligned_rows(scored, arms, allow_incomplete)
    if not ids:
        return {"n_questions": 0, "n_conversations": 0, "contrasts": {}, "arm_order": arms}
    groups = sorted({runs[arms[0]][qid]["sample_id"] for qid in ids})
    group_index = {name: i for i, name in enumerate(groups)}
    draws = np.random.default_rng(seed).integers(0, len(groups), (samples, len(groups)))
    definitions = {
        "memeval_f1_macro": (lambda r: r["memeval_f1"], lambda r: True, True),
        "judge_mean": (lambda r: r["judge_mean"], lambda r: True, False),
        "nemori_f1_cat1_4": (
            lambda r: r["nemori_f1"],
            lambda r: r["category"] in (1, 2, 3, 4),
            False,
        ),
        "nemori_bleu1_cat1_4": (
            lambda r: r["nemori_bleu1"],
            lambda r: r["category"] in (1, 2, 3, 4),
            False,
        ),
        "refusal_recall": (lambda r: r["refusal"], lambda r: r["empty_reference"], False),
        "false_refusal_rate_answerable_reference": (
            lambda r: r["refusal"],
            lambda r: not r["empty_reference"],
            False,
        ),
        "refusal_precision": (lambda r: r["empty_reference"], lambda r: r["refusal"], False),
    }
    point, bootstrap, valid_draws = {}, {}, {}
    for metric, (value, include, macro) in definitions.items():
        sums = np.zeros((4, len(groups)))
        counts = np.zeros_like(sums)
        for arm_index, name in enumerate(arms):
            for qid in ids:
                row = runs[name][qid]
                if not include(row):
                    continue
                number = value(row)
                if number is None or not math.isfinite(number):
                    raise ValueError(f"Missing or nonfinite factorial metric {metric}: {qid}")
                group = group_index[row["sample_id"]]
                sums[arm_index, group] += number
                counts[arm_index, group] += 1
        if np.any(counts.sum(axis=1) == 0):
            continue
        if macro:
            cluster_means = sums / counts
            point[metric] = cluster_means.mean(axis=1)
            bootstrap[metric] = cluster_means[:, draws].mean(axis=2)
        else:
            point[metric] = sums.sum(axis=1) / counts.sum(axis=1)
            denominator = counts[:, draws].sum(axis=2)
            valid = np.all(denominator > 0, axis=0)
            bootstrap[metric] = sums[:, draws].sum(axis=2)[:, valid] / denominator[:, valid]
        valid_draws[metric] = bootstrap[metric].shape[1]
    contrasts = {}
    for name, weights in CONTRASTS.items():
        weight = np.asarray(weights)
        contrasts[name] = {
            "weights_in_arm_order": weights,
            "metrics": {
                metric: {
                    "delta": float(weight @ point[metric]),
                    "ci95": np.quantile(weight @ bootstrap[metric], [0.025, 0.975]).tolist(),
                    "valid_bootstrap_samples": valid_draws[metric],
                }
                for metric in point
                if valid_draws[metric]
            },
        }
    first = [runs[arms[0]][qid] for qid in ids]
    return {
        "arm_order": list(arms),
        "arm_levels": ["00", "01", "10", "11"],
        "n_questions": len(ids),
        "n_conversations": len(groups),
        "n_ordinary_qa": sum(r["category"] in (1, 2, 3, 4) for r in first),
        "empty_reference_denominator": sum(r["empty_reference"] for r in first),
        "nonempty_reference_denominator": sum(not r["empty_reference"] for r in first),
        "common_successful_subset": allow_incomplete,
        "arm_metrics": {
            name: {metric: float(values[i]) for metric, values in point.items()}
            for i, name in enumerate(arms)
        },
        "contrasts": contrasts,
        "bootstrap": {
            "unit": "paired_whole_conversation",
            "samples": samples,
            "seed": seed,
            "all_four_arms_share_each_resample": True,
        },
        "scope": "Fixed generated answers; excludes generation and repeated-Judge variance.",
    }


def diagnostic_summary(rows):
    """Count actual recorded evidence and stages; missing diagnostics are explicit."""
    focuses, stages = [], defaultdict(list)
    for row in rows:
        diagnostics = row.get("answer_diagnostics", {})
        focus = diagnostics.get("quality_review", {}).get("source_focus")
        if isinstance(focus, dict) and "token_residual" in focus:
            focuses.append(focus)
        cascade = diagnostics.get("stage_cascade", {})
        for name in ("a19", "p1"):
            if isinstance(cascade.get(name), dict):
                stages[name].append(cascade[name])
    residuals = np.asarray([float(f["token_residual"]) for f in focuses])
    evidence = {
        "n_rows": len(rows),
        "n_recorded_focus_diagnostics": len(focuses),
        "n_rows_without_focus_diagnostics": len(rows) - len(focuses),
        "scope": "Saved routed evidence diagnostics; absent rows are not length-matched zeros.",
    }
    if len(residuals):
        if not np.isfinite(residuals).all():
            raise ValueError("Nonfinite evidence token residual")
        evidence.update(
            {
                "token_residual_definition": "random actual minus relevant target",
                "median_signed_residual": float(np.median(residuals)),
                "median_absolute_residual": float(np.median(np.abs(residuals))),
                "p95_absolute_residual": float(np.quantile(np.abs(residuals), 0.95)),
                "max_absolute_residual": float(np.max(np.abs(residuals))),
                "n_turn_count_mismatch": sum(
                    f.get("selected_turn_count") != f.get("target_turn_count") for f in focuses
                ),
                "n_above_target_tokens": sum(f.get("cap_satisfied") is False for f in focuses),
                "n_fallback_original_focus": sum(
                    f.get("fallback_original_focus_for_budget") is True for f in focuses
                ),
                "n_same_sources_as_relevant": sum(
                    f.get("same_sources_as_relevant") is True for f in focuses
                ),
                "overlap_with_relevant_values": [f.get("overlap_with_relevant") for f in focuses],
                "seeds": sorted({str(f.get("seed")) for f in focuses}),
            }
        )
        overlaps = [f.get("overlap_with_relevant") for f in focuses]
        if all(isinstance(value, (int, float)) for value in overlaps):
            evidence["mean_overlap_with_relevant"] = float(np.mean(overlaps))
            evidence["n_with_any_relevant_source_overlap"] = sum(value > 0 for value in overlaps)
    return {
        "evidence": evidence,
        "stages": {
            name: {
                "n_recorded": len(items),
                "origin_counts": dict(Counter(item.get("origin", "unrecorded") for item in items)),
                "new_calls": sum(call_count(item.get("new_calls", 0)) for item in items),
                "reused_calls": sum(call_count(item.get("reused_calls", 0)) for item in items),
                "scope": "Calls declared by stage diagnostics; not an independent trace audit.",
            }
            for name, items in stages.items()
        },
    }


def call_count(value):
    """Stage runners retain full call records; older diagnostics may retain counts."""
    if isinstance(value, list):
        return len(value)
    if isinstance(value, int) and value >= 0:
        return value
    raise ValueError("Stage call accounting must be a nonnegative count or call-record list")


def audit_rows(rows, expected, allow_incomplete=False):
    successful, audit = analysis.audit_rows(rows, expected, allow_incomplete)
    failed_reviews = set()
    for row in rows:
        diagnostics = row.get("answer_diagnostics", {})
        if (
            diagnostics.get("quality_review", {}).get("status") == "request_error"
            or diagnostics.get("premise_guard", {}).get("review_status") == "request_error"
        ):
            failed_reviews.add(row["question_id"])
    if failed_reviews:
        if not allow_incomplete:
            raise ValueError("Incomplete review requests cannot be scored as completed answers")
        newly_failed = sum(
            row["answer_status"] == "ok" for row in rows if row["question_id"] in failed_reviews
        )
        successful = [row for row in successful if row["question_id"] not in failed_reviews]
        audit.update(
            status="partial",
            n_successful=len(successful),
            answer_failures=audit["answer_failures"] + newly_failed,
        )
    audit["review_request_failures"] = len(failed_reviews)
    return successful, audit


def missing_run(path, n_expected):
    return {
        "n_questions": 0,
        "metrics": {},
        "refusal_counts": {},
        "audit": {
            "status": "missing",
            "n_expected": n_expected,
            "n_rows": 0,
            "n_successful": 0,
            "n_missing": n_expected,
            "answer_failures": 0,
            "judge_failures": 0,
        },
        "provenance": {"path": str(path), "sha256": None, "experiment_type": "not_run"},
        "execution_origins": {},
        "diagnostics": diagnostic_summary([]),
    }


def pct(value):
    return "—" if value is None else f"{100 * value:.4f}"


def interval(stat):
    if not stat:
        return "—"
    return f"{100 * stat['delta']:+.4f} [{100 * stat['ci95'][0]:.4f}, {100 * stat['ci95'][1]:.4f}]"


def write_outputs(output, report, scored):
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "metric_summary.json", report)
    atomic_write_json(output / "per_question_metrics.json", scored)
    atomic_write_json(output / "paired_summary.json", report["paired_comparisons"])
    atomic_write_json(output / "factorial_summary.json", report["factorials"])
    atomic_write_json(
        output / "evidence_stage_diagnostics.json",
        {name: run["diagnostics"] for name, run in report["variants"].items()},
    )
    metric_keys = sorted({key for run in report["variants"].values() for key in run["metrics"]})
    for filename, names in (
        ("metric_summary.csv", list(report["variants"])),
        ("stage_summary.csv", STAGE_ARMS),
    ):
        with (output / filename).open("w", newline="", encoding="utf-8") as handle:
            columns = [
                "variant",
                "experiment_type",
                "status",
                "n_questions",
                "n_expected",
                "n_missing",
                "answer_failures",
                "judge_failures",
                "correct_abstentions",
                "empty_reference_denominator",
                "false_abstentions",
                "nonempty_reference_denominator",
            ] + [key + "_percent" for key in metric_keys]
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for name in names:
                run = report["variants"][name]
                writer.writerow(
                    {
                        "variant": name,
                        "experiment_type": run["provenance"]["experiment_type"],
                        "n_questions": run["n_questions"],
                        **{key: run["audit"][key] for key in columns if key in run["audit"]},
                        "correct_abstentions": run["refusal_counts"].get("true_positive"),
                        "false_abstentions": run["refusal_counts"].get("false_positive"),
                        "empty_reference_denominator": run.get("empty_reference_denominator"),
                        "nonempty_reference_denominator": run.get("nonempty_reference_denominator"),
                        **{
                            key + "_percent": None
                            if run["metrics"].get(key) is None
                            else 100 * run["metrics"][key]
                            for key in metric_keys
                        },
                    }
                )
    with (output / "factorial_contrasts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "factorial",
                "contrast",
                "n_questions",
                "metric",
                "delta_pp",
                "ci95_low_pp",
                "ci95_high_pp",
                "valid_bootstrap_samples",
            ],
        )
        writer.writeheader()
        for name, design in report["factorials"].items():
            for contrast, value in design["contrasts"].items():
                for metric, stat in value["metrics"].items():
                    writer.writerow(
                        {
                            "factorial": name,
                            "contrast": contrast,
                            "n_questions": design["n_questions"],
                            "metric": metric,
                            "delta_pp": 100 * stat["delta"],
                            "ci95_low_pp": 100 * stat["ci95"][0],
                            "ci95_high_pp": 100 * stat["ci95"][1],
                            "valid_bootstrap_samples": stat["valid_bootstrap_samples"],
                        }
                    )
    lines = [
        "# 补充机制消融：离线评估",
        "",
        f"状态：`{report['status']}`。",
        "本报告没有模型或 Judge 调用。完整 LoCoMo 包含研发题，不能称为独立测试集。",
        "宏 F1 与 Judge 覆盖 1,986 题；Nemori F1/BLEU-1 只对普通 QA 1,540 题评分。",
        "不同评分器的 F1 不混写；拒答分母为空参考 444、非空参考 1,542。",
        "",
    ]
    if report["status"] != "complete":
        lines += [
            "**仅供进度检查：成功子集和共同成功子集不代表全量结果，不据此排名或写论文结论。**",
            "尚未完整的实验：" + "、".join(report["pending_experiments"]) + "。",
            "",
        ]
    lines += [
        "| 配置 | 完成/应有 | 宏 F1 | Judge | Nemori 普通 QA F1 | Nemori BLEU-1 | "
        "正确拒答/空参考 | 误拒答/非空参考 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, run in report["variants"].items():
        count = run["refusal_counts"]
        cells = [pct(run["metrics"].get(metric)) for metric in DISPLAY_METRICS]
        cells += [
            f"{count.get('true_positive', '—')}/{run.get('empty_reference_denominator', '—')}",
            f"{count.get('false_positive', '—')}/{run.get('nonempty_reference_denominator', '—')}",
        ]
        lines.append(
            f"| {name} | {run['n_questions']}/{run['audit']['n_expected']} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "阶段累加顺序是 A3→A16→A18→A19→P1；P2 从 A19 出发，是并列恢复路径。",
        "阶段、生成与评分复用来源见 JSON；调用数来自保存的阶段诊断，不能代替请求轨迹审计。",
        "",
        "| 配对：候选 − 基线 | 配对题数 | Δ宏 F1 [95% 区间] | ΔJudge [95% 区间] |",
        "|---|---:|---:|---:|",
    ]
    for pair in report["paired_comparisons"].values():
        cells = [interval(pair["metrics"].get(key)) for key in DISPLAY_METRICS[:2]]
        lines.append(
            f"| {pair['candidate']} − {pair['baseline']} | {pair['n_pairs']} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "| 四格交互（11−10−01+00） | 共同题数 | Δ宏 F1 [95% 区间] | ΔJudge [95% 区间] |",
        "|---|---:|---:|---:|",
    ]
    for name, design in report["factorials"].items():
        metrics = design["contrasts"].get("interaction", {}).get("metrics", {})
        cells = [interval(metrics.get(key)) for key in DISPLAY_METRICS[:2]]
        lines.append(f"| {name} | {design['n_questions']} | " + " | ".join(cells) + " |")
    random = report["variants"]["random_focus"]["diagnostics"]["evidence"]
    lines += [
        "",
        "随机片段保持同对话原文和片段数；匹配目标长度并允许正负残差、来源重叠。",
        f"已记录随机证据诊断 {random['n_recorded_focus_diagnostics']} 题，缺失诊断不计作零残差。",
    ]
    if random["n_recorded_focus_diagnostics"]:
        lines += [
            f"实际 token 绝对残差：中位 {random['median_absolute_residual']:.2f}、"
            f"P95 {random['p95_absolute_residual']:.2f}、"
            f"最大 {random['max_absolute_residual']:.2f}；"
            f"原相关片段回退 {random['n_fallback_original_focus']} 题，"
            f"来源完全一致 {random['n_same_sources_as_relevant']} 题。"
        ]
    lines += [
        "",
        f"配对区间使用 {report['bootstrap']['samples']:,} 次整对话重采样，"
        "保留各指标宏/逐题权重；四格共用重采样。",
        "区间以固定答案为条件，不包含生成或 Judge 重跑波动；10 个对话的独立单位有限。",
        "完整主效应、条件效应、交互及普通 QA 区间保存在 JSON/CSV。多项比较用于机制探索，"
        "不进行事后择优的显著性声明。公开外部方法未重跑，不提供外部配对显著性。",
        "",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=CAMPAIGN)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=SAMPLES)
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1 or (
        not args.allow_incomplete and args.bootstrap_samples != SAMPLES
    ):
        raise ValueError(
            "Formal analysis requires 50000 samples; progress samples must be positive"
        )
    campaign = args.campaign_dir.resolve()
    frozen = freeze_or_validate_plan(campaign, args.freeze_plan)
    if args.freeze_plan:
        print(f"Frozen plan: {campaign / 'analysis_plan.json'}", flush=True)
        return frozen
    output = (
        args.output_dir
        or campaign / ("progress_analysis" if args.allow_incomplete else "final_analysis")
    ).resolve()
    inputs = input_paths(campaign)
    if any(path == output or output in path.parents for path in inputs.values()):
        raise ValueError("Analysis output must not contain result input files")
    expected = analysis.expected_questions(analysis.read(DATASET))
    if len(expected) != 1986 or len({row["sample_id"] for row in expected.values()}) != 10:
        raise ValueError(
            "The frozen LoCoMo inventory must contain 1986 questions and 10 conversations"
        )
    missing = [name for name, path in inputs.items() if not path.exists()]
    if missing and not args.allow_incomplete:
        raise ValueError(f"Missing experiment arms: {', '.join(missing)}; no formal report written")
    native = analysis.lexical.native_evaluator(
        ROOT / "data/a20_locomo_metrics_20260914/upstream_locomo"
    )
    nemori, nemori_source = analysis.nemori_evaluator(
        ROOT / "data/a20_locomo_metrics_20260914/web_references"
    )
    runs, scored = {}, {}
    for name, path in inputs.items():
        if not path.exists():
            runs[name], scored[name] = missing_run(path, len(expected)), []
            continue
        before_hash = analysis.sha(path)
        payload = analysis.read(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ValueError(f"Not a standard results artifact: {path}")
        source = analysis.provenance(path, payload, name in HISTORICAL)
        if source["sha256"] != before_hash:
            raise ValueError(f"Input changed while reading: {path}")
        rows, audit = audit_rows(payload["results"], expected, args.allow_incomplete)
        declared = source["declared_execution_status"]
        complete_statuses = {"complete", "completed"}
        if name in HISTORICAL:
            complete_statuses.add("unrecorded")
        if declared not in complete_statuses:
            if not args.allow_incomplete:
                raise ValueError(f"Run manifest is not complete ({declared}): {path}")
            audit["status"] = "partial"
        if (
            name in NEW_ARMS
            and source["experiment_type"] == "unrecorded"
            and not args.allow_incomplete
        ):
            raise ValueError(f"New experiment must record experiment_metadata.type: {path}")
        scored[name] = analysis.score_rows(rows, native, nemori) if rows else []
        runs[name] = {
            **analysis.summarize(scored[name]),
            "audit": audit,
            "provenance": source,
            "execution_origins": analysis.execution_origins(payload["results"]),
            "diagnostics": diagnostic_summary(payload["results"]),
        }
        if audit["status"] == "complete":
            if (runs[name]["empty_reference_denominator"], runs[name]["n_cat1_4"]) != (444, 1540):
                raise ValueError(f"Unexpected full-LoCoMo scoring denominators: {name}")
            saved = payload.get("summary", {}).get("failure_zero_conversation_macro_f1")
            if saved is not None and abs(saved - runs[name]["metrics"]["memeval_f1_macro"]) > 1e-12:
                raise ValueError(f"Saved aggregate macro F1 does not reproduce: {name}")
        print(
            f"Scored {name}: {len(rows)}/{len(expected)} successful ({audit['status']})", flush=True
        )
    comparisons = {}
    for baseline, candidate in PAIRS:
        full = all(runs[name]["audit"]["status"] == "complete" for name in (baseline, candidate))
        comparisons[f"{candidate}_vs_{baseline}"] = {
            "baseline": baseline,
            "candidate": candidate,
            "full_inventory_comparison": full,
            **analysis.paired(
                scored[baseline],
                scored[candidate],
                args.bootstrap_samples,
                SEED,
                args.allow_incomplete,
            ),
        }
    factorials = {}
    for name, design in FACTORIALS.items():
        full = all(runs[arm]["audit"]["status"] == "complete" for arm in design["arms"])
        factorials[name] = {
            **design,
            **factorial(
                scored, design["arms"], args.bootstrap_samples, SEED, args.allow_incomplete
            ),
            "full_inventory_comparison": full,
            "design_scope": design["scope"],
        }
    for name, path in inputs.items():
        recorded = runs[name]["provenance"]["sha256"]
        if recorded is not None and analysis.sha(path) != recorded:
            raise ValueError(f"Input changed during analysis; retry with stable artifacts: {path}")
        manifest = runs[name]["provenance"].get("manifest_path")
        if manifest and analysis.sha(manifest) != runs[name]["provenance"]["manifest_sha256"]:
            raise ValueError(f"Run manifest changed during analysis; retry once stable: {manifest}")
    freeze_or_validate_plan(campaign)
    pending = [name for name, run in runs.items() if run["audit"]["status"] != "complete"]
    status = "partial_diagnostic_only" if args.allow_incomplete or pending else "complete"
    report = {
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "new_model_calls": 0,
        "independent_test_set": False,
        "pending_experiments": pending,
        "scale": "JSON fractions; CSV/Markdown percent and percentage points",
        "bootstrap": {"samples": args.bootstrap_samples, "seed": SEED},
        "variants": runs,
        "paired_comparisons": comparisons,
        "factorials": factorials,
        "stage_table_order": list(STAGE_ARMS),
        "stage_path_note": "P2 is a parallel restore-only branch from A19, not a stage after P1.",
    }
    old_manifest = output / "manifest.json"
    if args.allow_incomplete and old_manifest.exists():
        if analysis.read(old_manifest).get("status") == "complete":
            raise ValueError("A progress report must not overwrite a completed formal report")
    write_outputs(output, report, scored)
    files = (
        "metric_summary.json",
        "metric_summary.csv",
        "stage_summary.csv",
        "per_question_metrics.json",
        "paired_summary.json",
        "factorial_summary.json",
        "factorial_contrasts.csv",
        "evidence_stage_diagnostics.json",
        "RESULTS.md",
    )
    atomic_write_json(
        output / "manifest.json",
        {
            "status": status,
            "created_at": report["created_at"],
            "new_model_calls": 0,
            "pending_experiments": pending,
            "analysis_plan_sha256": analysis.sha(campaign / "analysis_plan.json"),
            "protocol_sha256": analysis.sha(campaign / "PROTOCOL.md"),
            "dataset_sha256": analysis.sha(DATASET),
            "analysis_script_sha256": analysis.sha(__file__),
            "mechanism_analysis_sha256": analysis.sha(
                ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
            ),
            "lexical_scoring_script_sha256": analysis.sha(
                ROOT / "scripts/score_locomo_frozen_answers.py"
            ),
            "memeval_evaluation_sha256": analysis.sha(ROOT / "src/agents_memory/evaluation.py"),
            "locomo_upstream_sha256": analysis.lexical.UPSTREAM_SHA,
            "nemori": nemori_source,
            "inputs": {name: run["provenance"] for name, run in runs.items()},
            "outputs": {name: analysis.sha(output / name) for name in files},
        },
    )
    print(f"Saved {output / 'RESULTS.md'} ({status})", flush=True)
    return report


if __name__ == "__main__":
    main()
