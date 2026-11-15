#!/usr/bin/env python3
"""Paired 2x2 main effects, conditional effects and interaction from frozen scores."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

from agents_memory.checkpoint import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "mechanism_analysis", ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)
ARMS = ("proposition_seed", "proposition_adjacent", "raw_seed", "raw_adjacent")
CONTRASTS = {
    "raw_main_effect": (-0.5, -0.5, 0.5, 0.5),
    "adjacent_main_effect": (-0.5, 0.5, -0.5, 0.5),
    "raw_x_adjacent_interaction": (1, -1, -1, 1),
    "raw_minus_proposition_at_seed": (-1, 0, 1, 0),
    "raw_minus_proposition_at_adjacent": (0, -1, 0, 1),
    "adjacent_minus_seed_for_proposition": (-1, 1, 0, 0),
    "adjacent_minus_seed_for_raw": (0, 0, -1, 1),
}
LABELS = {
    "raw_main_effect": "原文主效应：raw − proposition，平均两个上下文范围",
    "adjacent_main_effect": "邻接主效应：adjacent − seed，平均两种表示",
    "raw_x_adjacent_interaction": "交互：(raw_adj − raw_seed) − (prop_adj − prop_seed)",
    "raw_minus_proposition_at_seed": "seed 条件：raw − proposition",
    "raw_minus_proposition_at_adjacent": "adjacent 条件：raw − proposition",
    "adjacent_minus_seed_for_proposition": "proposition 条件：adjacent − seed",
    "adjacent_minus_seed_for_raw": "raw 条件：adjacent − seed",
}


def factorial(scored, samples=50000, seed=20260916):
    runs = {name: {row["question_id"]: row for row in scored[name]} for name in ARMS}
    if any(len(runs[name]) != len(scored[name]) for name in ARMS):
        raise ValueError("Duplicate question IDs in factorial arm")
    ids = sorted(runs[ARMS[0]])
    if not ids or any(set(run) != set(ids) for run in runs.values()):
        raise ValueError("Factorial arms must have the same nonempty question inventory")
    for qid in ids:
        first = runs[ARMS[0]][qid]
        if any(any(run[qid][k] != first[k] for k in (
            "sample_id", "question", "ground_truth", "category"
        )) for run in runs.values()):
            raise ValueError(f"Factorial question identities differ: {qid}")
    groups = sorted({row["sample_id"] for row in runs[ARMS[0]].values()})
    index = {name: i for i, name in enumerate(groups)}
    draws = np.random.default_rng(seed).integers(0, len(groups), (samples, len(groups)))
    definitions = {
        "memeval_f1_macro": (lambda r: r["memeval_f1"], lambda r: True, True),
        "judge_mean": (lambda r: r["judge_mean"], lambda r: True, False),
        "locomo_f1_cat1_4": (lambda r: r["locomo_qa_raw"], lambda r: r["category"] != 5, False),
        "judge_complete_cat1_4": (
            lambda r: r["judge_complete"], lambda r: r["category"] != 5, False
        ),
        "refusal_recall": (
            lambda r: r["refusal"], lambda r: r["empty_reference"], False
        ),
        "false_refusal_rate_answerable_reference": (
            lambda r: r["refusal"], lambda r: not r["empty_reference"], False
        ),
        "refusal_precision": (
            lambda r: r["empty_reference"], lambda r: r["refusal"], False
        ),
    }
    if all("nemori_f1" in runs[name][ids[0]] for name in ARMS):
        definitions["nemori_f1_cat1_4"] = (
            lambda r: r["nemori_f1"], lambda r: r["category"] != 5, False
        )
    point, bootstrap = {}, {}
    for metric, (value, include, macro) in definitions.items():
        sums = np.zeros((len(ARMS), len(groups)))
        counts = np.zeros_like(sums)
        for arm_index, name in enumerate(ARMS):
            for row in runs[name].values():
                if not include(row):
                    continue
                group = index[row["sample_id"]]
                sums[arm_index, group] += value(row)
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
    contrasts = {}
    for name, weights in CONTRASTS.items():
        w = np.array(weights)
        contrasts[name] = {
            "definition": LABELS[name], "weights_in_arm_order": weights,
            "metrics": {
                metric: {"delta": float(w @ point[metric]),
                    "ci95": np.quantile(w @ bootstrap[metric], [0.025, 0.975]).tolist()}
                for metric in point
            },
        }
    return {
        "arm_order": ARMS, "n_questions": len(ids), "n_conversations": len(groups),
        "arm_metrics": {name: {key: float(value[i]) for key, value in point.items()}
                        for i, name in enumerate(ARMS)},
        "contrasts": contrasts,
        "bootstrap": {"unit": "paired_whole_conversation", "samples": samples, "seed": seed,
                      "all_four_arms_share_each_resample": True},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path,
                        default=ROOT / "data/mechanism_ablation_20260915/main_analysis")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/mechanism_ablation_20260915/representation_factorial")
    parser.add_argument("--bootstrap-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20260916)
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")
    manifest = analysis.read(args.analysis_dir / "manifest.json")
    scores_path = args.analysis_dir / "per_question_metrics.json"
    summary_path = args.analysis_dir / "metric_summary.json"
    for path in (scores_path, summary_path):
        if analysis.sha(path) != manifest["outputs"][path.name]:
            raise ValueError(f"Input analysis snapshot changed: {path}")
    summary = analysis.read(summary_path)
    if any(summary["variants"][name]["audit"]["status"] != "complete" for name in ARMS):
        raise ValueError("All four factorial arms must be complete")
    report = factorial(analysis.read(scores_path), args.bootstrap_samples, args.seed)
    report.update({
        "status": "complete", "new_analysis_model_calls": 0,
        "scale": "fractions; Markdown/CSV percent or percentage points",
        "source_analysis": str(args.analysis_dir.resolve()),
        "source_analysis_manifest_sha256": analysis.sha(args.analysis_dir / "manifest.json"),
        "arm_provenance": {name: summary["variants"][name]["provenance"] for name in ARMS},
        "limitations": [
            "Shared retrieved seed sessions; evidence representation "
            "and neighbor scope form a 2x2.",
            "Raw-adjacent can reuse exact historical A3 requests; "
            "not all four arms were freshly generated.",
            "Intervals condition on fixed generated answers "
            "and do not include generation variability.",
            "Full LoCoMo includes development questions and is not an independent test set.",
            "Macro F1, ordinary QA F1 and refusal diagnostics measure different outcomes.",
        ],
    })
    output = args.output_dir.resolve()
    if output == args.analysis_dir.resolve():
        raise ValueError("Factorial output must be separate from its input analysis")
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "factorial_summary.json", report)
    with (output / "factorial_contrasts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "contrast", "definition", "metric", "delta_pp", "ci95_low_pp", "ci95_high_pp"
        ])
        writer.writeheader()
        for name, contrast in report["contrasts"].items():
            for metric, value in contrast["metrics"].items():
                writer.writerow({"contrast": name, "definition": contrast["definition"],
                    "metric": metric, "delta_pp": 100 * value["delta"],
                    "ci95_low_pp": 100 * value["ci95"][0],
                    "ci95_high_pp": 100 * value["ci95"][1]})
    lines = ["# 表示方式 × 邻接上下文：2×2 因子分析", "",
        "固定同一导航结果，对 proposition/raw 与 seed/adjacent 两个因素计算主效应、"
        "条件效应及交互。四臂每次使用同一份整对话 bootstrap 样本。"
        "raw_adjacent 包含经请求哈希核验的历史 A3 精确复用，不是四臂同轮全新生成。", "",
        "| 对比 | Δ宏 F1 [95% 区间] | ΔJudge [95% 区间] |",
        "|---|---:|---:|",
    ]
    for value in report["contrasts"].values():
        stats = []
        for metric in ("memeval_f1_macro", "judge_mean"):
            v = value["metrics"][metric]
            stats.append(f"{100*v['delta']:+.4f} [{100*v['ci95'][0]:.4f}, {100*v['ci95'][1]:.4f}]")
        lines.append(f"| {value['definition']} | " + " | ".join(stats) + " |")
    lines.extend(["", "| 对比 | Δ普通 QA F1 | Δ普通 QA Complete | Δ拒答召回 | Δ误拒答率 |",
                  "|---|---:|---:|---:|---:|"])
    for value in report["contrasts"].values():
        stats = [f"{100*value['metrics'][k]['delta']:+.4f}" for k in (
            "locomo_f1_cat1_4", "judge_complete_cat1_4", "refusal_recall",
            "false_refusal_rate_answerable_reference",
        )]
        lines.append(f"| {value['definition']} | " + " | ".join(stats) + " |")
    lines.extend(["", "普通 QA F1 仅 categories 1–4，按题平均；拒答召回的分母为 444 个空参考，"
        "误拒答率的分母为 1,542 个非空参考。上述补充对比的置信区间保存在 JSON/CSV。", "",
        "原文表示可能改善普通 QA，同时降低拒答召回；主效应还取决于另一个因素。"
        "应分别解释条件效应、交互和指标，不能概括为原文始终更好。"
        "区间仅包含固定答案的对话重采样波动；该题集包含开发题。", "",
        "- [完整因子统计](factorial_summary.json)",
        "- [全部效应及区间 CSV](factorial_contrasts.csv)", ""])
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_write_json(output / "manifest.json", {
        "status": "complete", "new_analysis_model_calls": 0,
        "script_sha256": analysis.sha(__file__),
        "source_manifest_sha256": report["source_analysis_manifest_sha256"],
        "outputs": {name: analysis.sha(output / name) for name in (
            "factorial_summary.json", "factorial_contrasts.csv", "RESULTS.md")},
    })
    print(f"Saved {output / 'RESULTS.md'}", flush=True)
    return report


if __name__ == "__main__":
    main()
