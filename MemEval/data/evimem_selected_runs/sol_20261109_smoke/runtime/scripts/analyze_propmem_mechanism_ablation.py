#!/usr/bin/env python3
"""Audit and score frozen mechanism-ablation artifacts without API calls.

Example: --run-dir data/mechanism_ablation_20260915/paths --run-dir
data/mechanism_ablation_20260915/scope --output-dir
data/mechanism_ablation_20260915/analysis. Repeat --run NAME=FILE or
--baseline NAME=FILE for explicit inputs. Partial reports require --allow-partial.
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import nltk
import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from agents_memory.checkpoint import atomic_write_json, content_hash

ROOT = Path(__file__).resolve().parents[1]
JUDGE_KEYS = ("judge_relevant", "judge_complete", "judge_accurate")
DEFAULT_BASELINES = {
    "A19": ROOT / "data/a19_premise_guard_20260914/full1986/a19_a18_premise_guard_results.json",
    "P1": ROOT / (
        "data/a20_path_ablation_20260915/full1986_p1_p2/"
        "a20_p1_abstain_only/a20_p1_abstain_only_results.json"
    ),
}


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lexical = sibling("score_locomo_frozen_answers")
read, sha = lexical.read, lexical.sha


def named_paths(values):
    result = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError("Explicit input must use NAME=RESULTS_JSON")
        name, path = value.split("=", 1)
        if not name or name in result:
            raise ValueError(f"Empty or duplicate run name: {name}")
        result[name] = Path(path).resolve()
    return result


def discover(directories, explicit):
    result = named_paths(explicit)
    seen = set(result.values())
    for directory in directories or []:
        directory = directory.resolve()
        if not directory.is_dir():
            raise ValueError(f"Run directory is missing: {directory}")
        for path in sorted(directory.rglob("*_results.json")):
            if any(p in {"runtime_code", "analysis"} for p in path.relative_to(directory).parts):
                continue
            if path in seen:
                continue
            payload = read(path)
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                continue
            name = path.name.removesuffix("_results.json")
            if name in result:
                name = str(path.relative_to(directory).with_suffix("")).replace("/", "__")
            if name in result:
                raise ValueError(f"Ambiguous run name; use --run NAME=FILE: {path}")
            result[name] = path
            seen.add(path)
    if not result:
        raise ValueError("No standard result artifacts found")
    return result


def expected_questions(dataset):
    expected = {}
    for conversation in dataset:
        for ordinal, qa in enumerate(conversation["qa"]):
            qid = f"{conversation['sample_id']}:{ordinal}:{content_hash(qa)}"
            if qid in expected:
                raise ValueError("Duplicate dataset question identity")
            expected[qid] = {
                "sample_id": conversation["sample_id"],
                "question": qa["question"],
                "category": qa["category"],
                "ground_truth": qa.get("answer", ""),
            }
    return expected


def audit_rows(rows, expected, allow_partial=False):
    """Failures never turn into successful zero-score rows or full-run claims."""
    seen, successful = set(), []
    answer_failures = judge_failures = 0
    for row in rows:
        qid = row.get("question_id")
        if qid in seen:
            raise ValueError(f"Duplicate question_id: {qid}")
        seen.add(qid)
        if qid not in expected:
            raise ValueError(f"Unknown question_id or changed source digest: {qid}")
        if any(row.get(k) != v for k, v in expected[qid].items()):
            raise ValueError(f"Question identity/reference/category mismatch: {qid}")
        answer_ok = row.get("answer_status") == "ok"
        judge_ok = row.get("judge_status") == "ok"
        answer_failures += not answer_ok
        judge_failures += not judge_ok
        if answer_ok:
            if not isinstance(row.get("predicted"), str):
                raise ValueError(f"Successful answer must be text: {qid}")
            score = row.get("f1")
            if (
                not isinstance(score, (float, int))
                or not math.isfinite(score)
                or abs(score - lexical.compute_f1(row["predicted"], row["ground_truth"])) > 1e-12
            ):
                raise ValueError(f"Saved F1 does not reproduce: {qid}")
        if judge_ok and any(row.get(k) not in (0, 1) for k in JUDGE_KEYS):
            raise ValueError(f"Successful Judge must have three binary scores: {qid}")
        if answer_ok and judge_ok:
            successful.append(row)
    full = seen == expected.keys() and len(successful) == len(expected)
    audit = {
        "status": "complete" if full else "partial",
        "n_expected": len(expected),
        "n_rows": len(rows),
        "n_successful": len(successful),
        "n_missing": len(expected.keys() - seen),
        "answer_failures": answer_failures,
        "judge_failures": judge_failures,
        "unique_ids_and_dataset_identity_verified": True,
        "successful_f1_recomputed": True,
        "successful_judge_binary_verified": True,
    }
    if not full and not allow_partial:
        raise ValueError(f"Incomplete run; use --allow-partial for diagnostic subsets: {audit}")
    return successful, audit


def provenance(path, payload, baseline=False):
    manifest_path = next(
        (p / "manifest.json" for p in path.parents[:4] if (p / "manifest.json").exists()),
        None,
    )
    manifest = read(manifest_path) if manifest_path else {}
    metadata = payload.get("experiment_metadata", payload.get("mechanism_experiment", {}))
    if not metadata:
        metadata = manifest.get("experiment_metadata", manifest.get("mechanism_experiment", {}))
    if not isinstance(metadata, dict):
        metadata = {"description": str(metadata)}
    identity = manifest.get("identity", {})
    if identity and "gateway_configuration" in payload:
        if payload["gateway_configuration"] != identity:
            raise ValueError(f"Artifact and nearest manifest identity differ: {path}")
    config = payload.get("gateway_configuration", identity)
    if not metadata and config.get("experiment") == "a20_mechanism_interventions":
        arm = payload.get("variant", path.name.removesuffix("_results.json"))
        policy = config.get("policies", {}).get(arm, {})
        kind = (
            "fixed_proposal_counterfactual" if policy.get("new_proposals_generated") is False
            else "new_model_run_with_exact_request_reuse"
        )
        metadata = {"type": kind, "arm": arm, "source": config.get("source"),
                    "policy": policy, "metadata_source": "frozen_gateway_configuration"}
    kind = metadata.get("experiment_type", metadata.get("type", metadata.get("kind")))
    if not kind:
        kind = "historical_frozen_baseline" if baseline else "unrecorded"
    declared = manifest.get("status", payload.get("status", "unrecorded"))
    return {
        "path": str(path),
        "sha256": sha(path),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "manifest_sha256": sha(manifest_path) if manifest_path else None,
        "declared_execution_status": declared,
        "experiment_type": kind,
        "experiment_metadata": metadata,
        "source": metadata.get("source", identity.get("source", identity.get("sources"))),
        "is_baseline": baseline,
        "audit_scope": "saved rows, dataset identities, F1 and binary scores; not a trace audit",
    }


def execution_origins(rows):
    """Count saved row provenance, without claiming that reused calls were new calls."""
    origins, judge_origins = Counter(), Counter()
    for row in rows:
        diagnostic = row.get("answer_diagnostics", {})
        review = diagnostic.get("quality_review", {})
        mechanism = review.get("mechanism", {})
        origin = row.get("experiment_origin", diagnostic.get("answer_origin"))
        if not origin and mechanism.get("independent_verification_disabled"):
            origin = "fixed_proposal_counterfactual"
        elif not origin and mechanism.get("frozen_p1_reused") is True:
            origin = "frozen_review_exact_request_reuse"
        elif not origin and mechanism.get("frozen_p1_reused") is False:
            origin = "new_model_review"
        if not origin and review.get("historical_calls_reused"):
            origin = "frozen_review_exact_request_reuse"
        origins[origin or "unrecorded"] += 1
        judge_origins[row.get("judge_reuse_source", "unrecorded")] += 1
    return {"answer_origins": dict(origins), "judge_origins": dict(judge_origins),
            "unit": "saved question rows; not physical API call counts"}


def nemori_evaluator(directory):
    """Execute only the three already pinned lexical functions; never download models."""
    reference = read(directory / "nemori_same_metric_comparison.json")
    path = directory / "nemori_evaluation_locomo_metrics_utils.py"
    if sha(path) != reference["upstream_sha256"]:
        raise ValueError("Nemori lexical scorer differs from its frozen source")
    punkt = Path(str(nltk.data.find("tokenizers/punkt/PY3/english.pickle")))
    if sha(punkt) != reference["punkt_sha256"] or nltk.__version__ != reference["nltk_version"]:
        raise ValueError("Nemori tokenizer data or NLTK version differs from the frozen evaluator")
    names = {"simple_tokenize", "calculate_bleu_scores", "calculate_metrics"}
    nodes = [
        n for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    if {n.name for n in nodes} != names:
        raise ValueError("Missing frozen Nemori lexical functions")
    namespace = {
        "nltk": nltk, "Dict": Dict, "sentence_bleu": sentence_bleu,
        "SmoothingFunction": SmoothingFunction,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["calculate_metrics"], {
        "path": str(path), "sha256": sha(path), "nltk_version": nltk.__version__,
        "punkt_sha256": sha(punkt),
    }


def score_rows(rows, native, nemori=None):
    scored = lexical.score_rows(rows, native)
    if nemori:
        for row in scored:
            extra = nemori(row["predicted"], row["ground_truth"]) if row["category"] != 5 else {}
            row["nemori_f1"] = extra.get("f1")
            row["nemori_bleu1"] = extra.get("bleu1")
    return scored


def summarize(rows):
    if not rows:
        return {"n_questions": 0, "metrics": {}, "refusal_counts": {}}
    report = lexical.summary(rows)
    ordinary = [r for r in rows if r["category"] in (1, 2, 3, 4)]
    report["metrics"].update({
        "judge_complete_cat1_4": lexical.average(ordinary, "judge_complete"),
        "judge_mean_cat1_4": lexical.average(ordinary, "judge_mean"),
    })
    if "nemori_f1" in rows[0]:
        report["metrics"].update({
            "nemori_f1_cat1_4": lexical.average(ordinary, "nemori_f1"),
            "nemori_bleu1_cat1_4": lexical.average(ordinary, "nemori_bleu1"),
        })
    report["n_conversations"] = len({r["sample_id"] for r in rows})
    report["empty_reference_denominator"] = sum(r["empty_reference"] for r in rows)
    report["nonempty_reference_denominator"] = len(rows) - report["empty_reference_denominator"]
    report["by_category"] = {
        str(category): {
            "name": name, "n": len(subset),
            "memeval_f1_question_mean": lexical.average(subset, "memeval_f1"),
            "locomo_qa_raw": lexical.average(subset, "locomo_qa_raw"),
            "judge_mean": lexical.average(subset, "judge_mean"),
            "judge_complete": lexical.average(subset, "judge_complete"),
        }
        for category, name in lexical.CATEGORIES.items()
        if (subset := [r for r in rows if r["category"] == category])
    }
    return report


def paired(before, after, samples=50000, seed=20260915, allow_partial=False):
    left = {r["question_id"]: r for r in before}
    right = {r["question_id"]: r for r in after}
    if not allow_partial and left.keys() != right.keys():
        raise ValueError("Paired question_id inventories differ")
    ids = sorted(left.keys() & right.keys())
    if not ids:
        return {"n_pairs": 0, "metrics": {}}
    group_names = sorted({left[q]["sample_id"] for q in ids})
    group_index = {name: i for i, name in enumerate(group_names)}
    draws = np.random.default_rng(seed).integers(
        0, len(group_names), size=(samples, len(group_names))
    )
    fields = {
        "memeval_f1_macro": ("memeval_f1", False, True),
        "judge_mean": ("judge_mean", False, False),
        "judge_relevant": ("judge_relevant", False, False),
        "judge_complete": ("judge_complete", False, False),
        "judge_accurate": ("judge_accurate", False, False),
        "locomo_f1_cat1_4": ("locomo_qa_raw", True, False),
        "judge_complete_cat1_4": ("judge_complete", True, False),
        "bleu1_cat1_4": ("bleu1", True, False),
    }
    if "nemori_f1" in left[ids[0]] and "nemori_f1" in right[ids[0]]:
        fields.update({
            "nemori_f1_cat1_4": ("nemori_f1", True, False),
            "nemori_bleu1_cat1_4": ("nemori_bleu1", True, False),
        })
    for qid in ids:
        if any(left[qid][k] != right[qid][k] for k in (
            "sample_id", "category", "question", "ground_truth"
        )):
            raise ValueError(f"Paired question identity mismatch: {qid}")
    metrics = {}
    for name, (field, only_ordinary, macro) in fields.items():
        sums = np.zeros(len(group_names))
        counts = np.zeros(len(group_names))
        deltas = []
        for qid in ids:
            a, b = left[qid], right[qid]
            if only_ordinary and a["category"] == 5:
                continue
            if a.get(field) is None or b.get(field) is None:
                continue
            value = b[field] - a[field]
            index = group_index[a["sample_id"]]
            sums[index] += value
            counts[index] += 1
            deltas.append(value)
        if not deltas:
            continue
        if macro:
            estimates = (sums / counts)[draws].mean(axis=1)
            delta = (sums / counts).mean()
        else:
            numerators = sums[draws].sum(axis=1)
            denominators = counts[draws].sum(axis=1)
            estimates = numerators[denominators > 0] / denominators[denominators > 0]
            delta = sums.sum() / counts.sum()
        metrics[name] = {
            "delta": float(delta),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "n_pairs": len(deltas),
            "wins": sum(x > 1e-12 for x in deltas),
            "ties": sum(abs(x) <= 1e-12 for x in deltas),
            "losses": sum(x < -1e-12 for x in deltas),
        }
    refusal_deltas = {}
    for name, numerator, denominator in (
        ("refusal_recall", lambda r: r["refusal"] and r["empty_reference"],
         lambda r: r["empty_reference"]),
        ("false_refusal_rate_answerable_reference",
         lambda r: r["refusal"] and not r["empty_reference"],
         lambda r: not r["empty_reference"]),
        ("refusal_precision", lambda r: r["refusal"] and r["empty_reference"],
         lambda r: r["refusal"]),
    ):
        numer = [sum(numerator(run[q]) for q in ids) for run in (left, right)]
        denom = [sum(denominator(run[q]) for q in ids) for run in (left, right)]
        refusal_deltas[name] = (
            numer[1] / denom[1] - numer[0] / denom[0] if all(denom) else None
        )
    return {
        "n_pairs": len(ids), "n_conversations": len(group_names),
        "changed_answers": sum(left[q]["predicted"] != right[q]["predicted"] for q in ids),
        "metrics": metrics, "refusal_metric_deltas": refusal_deltas,
        "bootstrap": {"samples": samples, "seed": seed, "unit": "whole_conversation"},
        "scope": "fixed answers; no model-generation or repeated-Judge variance",
    }


def format_percent(value):
    return "—" if value is None else f"{100 * value:.4f}"


def write_outputs(output, report, scored):
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "metric_summary.json", report)
    atomic_write_json(output / "per_question_metrics.json", scored)
    keys = sorted({key for run in report["variants"].values() for key in run["metrics"]})
    with (output / "metric_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        prefix = ["variant", "experiment_type", "status", "n_questions", "n_expected",
                  "n_missing", "answer_failures", "judge_failures"]
        writer = csv.DictWriter(handle, fieldnames=prefix + [k + "_percent" for k in keys])
        writer.writeheader()
        for name, run in report["variants"].items():
            audit = run["audit"]
            writer.writerow({
                "variant": name, "experiment_type": run["provenance"]["experiment_type"],
                "n_questions": run["n_questions"],
                **{k: audit[k] for k in prefix if k in audit},
                **{k + "_percent": None if run["metrics"].get(k) is None
                   else 100 * run["metrics"][k] for k in keys},
            })
    lines = [
        "# 机制消融：冻结答案的离线审计与评估", "",
        "本报告没有模型或 Judge 调用。F1、Judge 分别报告，tokens 不参与选择。",
        "全量 LoCoMo 包含此前用于开发和选择的问题，不能称为独立测试集。", "",
        "| 方法 | 实验类型 | 完成/应有 | MemEval 宏 F1 | Judge | "
        "普通 QA F1 | 普通 QA Complete | BLEU-1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if report.get("pending_experiments"):
        pending = "、".join(report["pending_experiments"])
        lines[2:2] = [
            f"**阶段性报告：仅汇总以下已完成的实验臂；{pending} 尚未纳入，"
            "不代表全部计划实验完成。**", "",
        ]
    for name, run in report["variants"].items():
        metrics = run["metrics"]
        kind = str(run["provenance"]["experiment_type"]).replace("|", "/")
        values = [format_percent(metrics.get(k)) for k in (
            "memeval_f1_macro", "judge_mean", "locomo_f1_cat1_4", "judge_complete_cat1_4",
            "bleu1_cat1_4",
        )]
        lines.append(f"| {name} | {kind} | {run['n_questions']}/{run['audit']['n_expected']} | "
                     + " | ".join(values) + " |")
    lines.extend([
        "", "MemEval F1 按对话等权宏平均；Judge 为三项逐题通过率均值。"
        "普通 QA 指 categories 1–4，使用固定 LoCoMo 原生 F1；BLEU-1 沿用既定补充评分。"
        "Nemori F1/BLEU-1 使用另一套分词和评分函数，单独记录在 JSON/CSV。", "",
        "每臂新增答案与精确复用的逐题来源数记录在 JSON 的 execution_origins；"
        "这些是题数，不是物理 API 调用数。", "",
        "| 方法 | 正确拒答/空参考 | 拒答召回 | 误拒答/非空参考 | 误拒答率 | 拒答精确率 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, run in report["variants"].items():
        count, metrics = run["refusal_counts"], run["metrics"]
        if not count:
            continue
        lines.append(
            f"| {name} | {count['true_positive']}/{run['empty_reference_denominator']} | "
            f"{format_percent(metrics.get('refusal_recall'))} | "
            f"{count['false_positive']}/{run['nonempty_reference_denominator']} | "
            f"{format_percent(metrics.get('false_refusal_rate_answerable_reference'))} | "
            f"{format_percent(metrics.get('refusal_precision'))} |"
        )
    lines.extend([
        "", "全量分母为空参考 444、非空参考 1,542；category 5 的 446 题含两道 No 参考，"
        "不可混用分母。部分运行仅显示成功子集的实际分母，不能与全量表直接排名。", "",
        "| 配对：候选 − 基线 | 题数 | ΔF1 [95% 区间] | ΔJudge [95% 区间] |",
        "|---|---:|---:|---:|",
    ])
    for comparison in report["paired_comparisons"].values():
        if not comparison["metrics"]:
            continue
        intervals = []
        for key in ("memeval_f1_macro", "judge_mean"):
            stat = comparison["metrics"][key]
            intervals.append(
                f"{100 * stat['delta']:+.4f} "
                f"[{100 * stat['ci95'][0]:.4f}, {100 * stat['ci95'][1]:.4f}]"
            )
        lines.append(
            f"| {comparison['candidate']} − {comparison['baseline']} | "
            f"{comparison['n_pairs']} | " + " | ".join(intervals) + " |"
        )
    lines.extend(["", "区间按完整对话配对重采样，只反映固定答案的对话样本差异，"
                  "不覆盖生成采样和 Judge 重跑波动；多项比较为机制探索，"
                  "不进行事后择优的显著性声明。",
                  "固定提案反事实、精确缓存复用与新增模型运行依来源元数据分别标注，不能互称。",
                  "", "审计核对逐题 ID、参考/题型、成功输出 F1 和三项二值评分，"
                  "记录完成、缺失与失败数；这份离线报告不能代替 runner 的请求轨迹审计。", "",
                  "- [汇总 JSON](metric_summary.json)", "- [汇总 CSV](metric_summary.csv)",
                  "- [逐题指标](per_question_metrics.json)",
                  "- [输入和评分器哈希](manifest.json)", ""])
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append")
    parser.add_argument("--run", action="append", help="NAME=RESULTS_JSON; repeatable")
    parser.add_argument("--baseline", action="append", help="NAME=RESULTS_JSON; defaults to A19/P1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--skip-nemori", action="store_true")
    parser.add_argument(
        "--pending-experiment", action="append", default=[],
        help="Experiment still outside this stage report; repeatable, recorded explicitly",
    )
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")
    candidates = discover(args.run_dir, args.run)
    baselines = named_paths(args.baseline) if args.baseline else DEFAULT_BASELINES
    if candidates.keys() & baselines.keys():
        raise ValueError("Candidate and baseline names must differ")
    output = args.output_dir.resolve()
    inputs = {**baselines, **candidates}
    if any(path == output or output in path.parents for path in inputs.values()):
        raise ValueError("Analysis output directory must not contain input result artifacts")
    expected = expected_questions(read(args.data_file))
    native = lexical.native_evaluator(ROOT / "data/a20_locomo_metrics_20260914/upstream_locomo")
    nemori, nemori_provenance = (None, None) if args.skip_nemori else nemori_evaluator(
        ROOT / "data/a20_locomo_metrics_20260914/web_references"
    )
    reports, scored = {}, {}
    for name, path in inputs.items():
        payload = read(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ValueError(f"Not a standard results artifact: {path}")
        source = provenance(path, payload, name in baselines)
        rows, audit = audit_rows(payload["results"], expected, args.allow_partial)
        status = source["declared_execution_status"]
        if status not in {"complete", "completed", "unrecorded"} and not args.allow_partial:
            raise ValueError(f"Run manifest is not complete ({status}): {path}")
        if status not in {"complete", "completed", "unrecorded"}:
            audit["status"] = "partial"
        scored[name] = score_rows(rows, native, nemori) if rows else []
        reports[name] = {
            **summarize(scored[name]), "audit": audit, "provenance": source,
            "execution_origins": execution_origins(payload["results"]),
        }
        if audit["status"] == "complete" and len(expected) == 1986:
            if reports[name]["empty_reference_denominator"] != 444:
                raise ValueError("Unexpected full-LoCoMo empty-reference denominator")
        stored = payload.get("summary", {}).get("failure_zero_conversation_macro_f1")
        if stored is not None and audit["status"] == "complete":
            if abs(stored - reports[name]["metrics"]["memeval_f1_macro"]) > 1e-12:
                raise ValueError(f"Saved aggregate macro F1 does not reproduce: {name}")
        print(f"Scored {name}: {len(rows)}/{len(expected)} successful", flush=True)
    pairs = [(baseline, candidate) for candidate in candidates for baseline in baselines]
    candidate_names = list(candidates)
    pairs += [
        (a, b) for index, a in enumerate(candidate_names) for b in candidate_names[index + 1:]
    ]
    comparisons = {}
    for a, b in pairs:
        comparisons[f"{b}_vs_{a}"] = {
            "baseline": a, "candidate": b,
            "full_inventory_comparison": all(reports[n]["audit"]["status"] == "complete"
                                             for n in (a, b)),
            **paired(scored[a], scored[b], args.bootstrap_samples, args.seed, args.allow_partial),
        }
    for name, path in inputs.items():
        if sha(path) != reports[name]["provenance"]["sha256"]:
            raise ValueError(f"Input mutated during analysis; rerun once stable: {path}")
    report = {
        "status": "complete" if all(r["audit"]["status"] == "complete" for r in reports.values())
        else "partial_diagnostic_only",
        "scale": "fractions; CSV and Markdown use percent/percentage points",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "new_model_calls": 0, "independent_test_set": False,
        "pending_experiments": args.pending_experiment,
        "variants": reports, "paired_comparisons": comparisons,
    }
    write_outputs(output, report, scored)
    manifest = {
        "status": report["status"], "created_at": report["created_at"], "new_model_calls": 0,
        "pending_experiments": args.pending_experiment,
        "dataset_sha256": sha(args.data_file), "analysis_script_sha256": sha(__file__),
        "memeval_evaluation_sha256": sha(ROOT / "src/agents_memory/evaluation.py"),
        "lexical_scoring_script_sha256": sha(ROOT / "scripts/score_locomo_frozen_answers.py"),
        "locomo_upstream_sha256": lexical.UPSTREAM_SHA, "nemori": nemori_provenance,
        "inputs": {n: r["provenance"] for n, r in reports.items()},
        "outputs": {name: sha(output / name) for name in (
            "metric_summary.json", "metric_summary.csv", "per_question_metrics.json", "RESULTS.md"
        )},
    }
    atomic_write_json(output / "manifest.json", manifest)
    print(f"Saved {output / 'RESULTS.md'}", flush=True)
    return report


if __name__ == "__main__":
    main()
