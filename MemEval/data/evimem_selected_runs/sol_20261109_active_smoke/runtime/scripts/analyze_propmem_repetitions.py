#!/usr/bin/env python3
"""Summarize historical P1 and every fresh repetition without selecting a winner."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from agents_memory.checkpoint import atomic_write_json
from agents_memory.evaluation import _is_refusal

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "mechanism_analysis", ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)
BASE = ROOT / "data/mechanism_ablation_20260915"


def overlap(sets):
    """Jaccard is undefined when both sets are empty; do not turn it into evidence."""
    pairs = {}
    for a, b in combinations(sets, 2):
        union, intersection = sets[a] | sets[b], sets[a] & sets[b]
        pairs[f"{a}_vs_{b}"] = {
            "intersection": len(intersection), "union": len(union),
            "jaccard": len(intersection) / len(union) if union else None,
            "intersection_question_ids": sorted(intersection),
        }
    common = set.intersection(*sets.values()) if sets else set()
    union = set.union(*sets.values()) if sets else set()
    membership = Counter(sum(qid in selected for selected in sets.values()) for qid in union)
    return {
        "per_run_size": {name: len(value) for name, value in sets.items()},
        "all_run_intersection": len(common), "all_run_union": len(union),
        "all_run_jaccard": len(common) / len(union) if union else None,
        "all_run_intersection_question_ids": sorted(common),
        "membership_histogram": dict(sorted(membership.items())), "pairwise": pairs,
    }


def distribution(values):
    return {
        "n_runs": len(values), "mean": mean(values), "minimum": min(values),
        "maximum": max(values), "range": max(values) - min(values),
        "sample_standard_deviation": stdev(values) if len(values) > 1 else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", default=f"Historical_P1={analysis.DEFAULT_BASELINES['P1']}")
    parser.add_argument("--repeat", action="append", help="NAME=RESULTS_JSON; include every run")
    parser.add_argument("--baseline", type=Path, default=analysis.DEFAULT_BASELINES["A19"])
    parser.add_argument("--output-dir", type=Path, default=BASE / "repetition_analysis")
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--bootstrap-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20260916)
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")
    historical = analysis.named_paths([args.historical])
    repeated = analysis.named_paths(args.repeat) if args.repeat else {
        f"Repeat{n}": BASE / f"scope_repeat{n}/p1_full_focus/p1_full_focus_results.json"
        for n in (2, 3)
    }
    if historical.keys() & repeated.keys():
        raise ValueError("Historical and fresh run names must be distinct")
    inputs = {**historical, **repeated}
    if len({p.resolve() for p in inputs.values()}) != len(inputs):
        raise ValueError("A repeated input file is not an independent generation run")
    expected = analysis.expected_questions(analysis.read(args.data_file))
    baseline_payload = analysis.read(args.baseline)
    baseline_rows, baseline_audit = analysis.audit_rows(baseline_payload["results"], expected)
    baseline = {row["question_id"]: row for row in baseline_rows}
    native = analysis.lexical.native_evaluator(
        ROOT / "data/a20_locomo_metrics_20260914/upstream_locomo"
    )
    baseline_scores = analysis.score_rows(baseline_rows, native)
    reports, new_sets, correct_sets, false_sets = {}, {}, {}, {}
    reference_identity = None
    for name, path in inputs.items():
        payload = analysis.read(path)
        provenance = analysis.provenance(path, payload, baseline=name in historical)
        if provenance["declared_execution_status"] != "complete":
            raise ValueError(f"Only complete repetitions can be summarized: {path}")
        identity = payload["gateway_configuration"]
        comparison_identity = {
            "source": identity["source"], "profile": identity["profile"],
            "judge_prompt": identity["judge"]["prompt_sha256"],
            "judge_max_tokens": identity["judge"]["max_output_tokens"],
        }
        if reference_identity is None:
            reference_identity = comparison_identity
        elif comparison_identity != reference_identity:
            raise ValueError(f"Repetition models, ancestor, or Judge protocol differ: {name}")
        if name in repeated:
            if not identity.get("fresh_control"):
                raise ValueError(f"Fresh repetition must disable historical control reuse: {name}")
            arm = payload.get("experiment_metadata", {}).get("arm", {})
            if arm.get("variant") != "p1_full_focus":
                raise ValueError(f"Wrong repetition arm: {name}")
        rows, audit = analysis.audit_rows(payload["results"], expected)
        scored = analysis.score_rows(rows, native)
        new = {
            row["question_id"] for row in rows
            if _is_refusal(row["predicted"])
            and not _is_refusal(baseline[row["question_id"]]["predicted"])
        }
        correct = {qid for qid in new if not str(baseline[qid]["ground_truth"]).strip()}
        new_sets[name], correct_sets[name], false_sets[name] = new, correct, new - correct
        reports[name] = {
            "run_kind": "historical_selected_P1" if name in historical else "fresh_generation",
            "provenance": provenance, "audit": audit,
            "execution_origins": analysis.execution_origins(rows),
            **analysis.summarize(scored),
            "new_refusals": {"n": len(new), "correct": len(correct),
                             "false": len(new - correct), "question_ids": sorted(new)},
            "paired_vs_A19": analysis.paired(
                baseline_scores, scored, args.bootstrap_samples, args.seed
            ),
        }
        print(f"Scored {name}: {len(rows)}; new refusals "
              f"{len(correct)} correct/{len(new-correct)} false", flush=True)
    metric_keys = (
        "memeval_f1_macro", "judge_mean", "locomo_f1_cat1_4", "judge_complete_cat1_4",
        "refusal_recall", "false_refusal_rate_answerable_reference", "refusal_precision",
    )
    distributions = {
        key: distribution([r["metrics"][key] for r in reports.values()]) for key in metric_keys
    }
    fresh_distributions = {
        key: distribution([reports[n]["metrics"][key] for n in repeated]) for key in metric_keys
    } if repeated else {}
    report = {
        "status": "complete", "new_analysis_model_calls": 0, "select_best_run": False,
        "n_runs": len(reports), "n_historical": len(historical), "n_fresh": len(repeated),
        "scale": "fractions; Markdown/CSV percent or percentage points",
        "baseline": {"path": str(args.baseline), "sha256": analysis.sha(args.baseline),
                     "audit": baseline_audit},
        "variants": reports, "all_runs_distribution": distributions,
        "fresh_runs_distribution": fresh_distributions,
        "new_refusal_overlap": overlap(new_sets),
        "correct_new_refusal_overlap": overlap(correct_sets),
        "false_new_refusal_overlap": overlap(false_sets),
        "limitations": [
            "One historical selected run and all fresh repeats are listed separately; "
            "no best-run selection.",
            "Three observed runs are too few to characterize the tails of generation variability.",
            "Exact-answer Judge caching is retained: these are not independent full Judge reruns.",
            "Per-run confidence intervals resample conversations in fixed answers, "
            "not generation seeds.",
            "The full LoCoMo dataset includes development questions "
            "and is not an independent test set.",
        ],
    }
    output = args.output_dir.resolve()
    if any(output == p.resolve() or output in p.resolve().parents for p in inputs.values()):
        raise ValueError("Output must be separate from input result artifacts")
    for name, path in inputs.items():
        if analysis.sha(path) != reports[name]["provenance"]["sha256"]:
            raise ValueError(f"Input changed during analysis: {path}")
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "repetition_summary.json", report)
    with (output / "repetition_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "kind", "new_correct_refusals",
            "new_false_refusals", *[k + "_percent" for k in metric_keys]])
        writer.writeheader()
        for name, row in reports.items():
            writer.writerow({"run": name, "kind": row["run_kind"],
                "new_correct_refusals": row["new_refusals"]["correct"],
                "new_false_refusals": row["new_refusals"]["false"],
                **{k + "_percent": 100 * row["metrics"][k] for k in metric_keys}})
    lines = ["# P1 重复运行稳定性", "",
        f"历史 P1 与 {len(repeated)} 次新生成分别列出，汇总所有运行的均值和范围，不选择最高分。"
        "冻结 A19 输入不变，保留精确答案的 Judge 缓存，因此不是完整 Judge 独立重跑。", "",
        "| 运行 | 类型 | 宏 F1 | Judge | 新正确拒答 | 新误拒答 | 正确拒答总数 | 误拒答总数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in reports.items():
        lines.append(f"| {name} | {row['run_kind']} | "
            f"{100*row['metrics']['memeval_f1_macro']:.4f} | "
            f"{100*row['metrics']['judge_mean']:.4f} | "
            f"{row['new_refusals']['correct']} | {row['new_refusals']['false']} | "
            f"{row['refusal_counts']['true_positive']} | "
            f"{row['refusal_counts']['false_positive']} |")
    lines.extend(["", "| 指标 | 所有运行均值 | 最小–最大 | 样本标准差 |",
                  "|---|---:|---:|---:|"])
    for key in ("memeval_f1_macro", "judge_mean"):
        stat = distributions[key]
        lines.append(f"| {key} | {100*stat['mean']:.4f} | "
            f"{100*stat['minimum']:.4f}–{100*stat['maximum']:.4f} | "
            f"{100*stat['sample_standard_deviation']:.4f} |")
    lines.extend(["", "| 相对 A19 | ΔF1 [95% 区间] | ΔJudge [95% 区间] |",
                  "|---|---:|---:|"])
    for name, row in reports.items():
        stats = []
        for key in ("memeval_f1_macro", "judge_mean"):
            value = row["paired_vs_A19"]["metrics"][key]
            stats.append(f"{100*value['delta']:+.4f} "
                f"[{100*value['ci95'][0]:.4f}, {100*value['ci95'][1]:.4f}]")
        lines.append(f"| {name} | " + " | ".join(stats) + " |")
    sets = report["new_refusal_overlap"]
    lines.extend(["", f"新增拒答集合共同交集 {sets['all_run_intersection']} 题，"
        f"并集 {sets['all_run_union']} 题；逐对 Jaccard 如下。", "",
        "| 运行对 | 交集 | 并集 | Jaccard |", "|---|---:|---:|---:|"])
    for name, row in sets["pairwise"].items():
        value = "未定义" if row["jaccard"] is None else f"{row['jaccard']:.4f}"
        lines.append(f"| {name} | {row['intersection']} | {row['union']} | {value} |")
    lines.extend(["", "每次区间是对固定答案的整对话配对 bootstrap，不能解释为生成重复的置信区间。"
        "LoCoMo 含开发题；少量重复仅用于观察稳定性，不支持未见数据泛化声明。", "",
        "- [完整统计与逐题集合](repetition_summary.json)",
        "- [指标 CSV](repetition_summary.csv)", ""])
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_write_json(output / "manifest.json", {
        "status": "complete", "new_analysis_model_calls": 0,
        "script_sha256": analysis.sha(__file__),
        "shared_analyzer_sha256": analysis.sha(
            ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
        ),
        "inputs": {name: row["provenance"] for name, row in reports.items()},
        "baseline": report["baseline"], "dataset_sha256": analysis.sha(args.data_file),
        "outputs": {name: analysis.sha(output / name) for name in (
            "repetition_summary.json", "repetition_summary.csv", "RESULTS.md")},
    })
    print(f"Saved {output / 'RESULTS.md'}", flush=True)
    return report


if __name__ == "__main__":
    main()
