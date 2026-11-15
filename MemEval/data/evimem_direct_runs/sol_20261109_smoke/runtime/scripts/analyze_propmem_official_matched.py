#!/usr/bin/env python3
"""Verify a complete official PropMem run and compare with saved A3/A16/A18."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from agents_memory.checkpoint import atomic_write_json
from agents_memory.evaluation import compute_f1
from analyze_propmem_paired import macro_delta_interval

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("judge_relevant", "judge_complete", "judge_accurate")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows):
    by_conv, by_cat = defaultdict(list), defaultdict(list)
    for r in rows:
        by_conv[r["sample_id"]].append(r)
        by_cat[r["category_name"]].append(r)
    return {
        "n_questions": len(rows),
        "n_conversations": len(by_conv),
        "f1_macro": 100 * mean(mean(r["f1"] for r in group) for group in by_conv.values()),
        "f1_micro": 100 * mean(r["f1"] for r in rows),
        **{key: 100 * mean(r[key] for r in rows) for key in KEYS},
        "judge_mean": 100 * mean(mean(r[k] for k in KEYS) for r in rows),
        "judge_complete_and_accurate": 100 * mean(bool(r["judge_complete"] and r["judge_accurate"]) for r in rows),
        "categories": {name: {"n": len(group), "f1": 100 * mean(r["f1"] for r in group),
                                "judge_mean": 100 * mean(mean(r[k] for k in KEYS) for r in group)}
                       for name, group in sorted(by_cat.items())},
    }


def verify(rows, expected_count):
    if len(rows) != expected_count or len({r["question_id"] for r in rows}) != expected_count:
        raise ValueError("Incomplete or duplicate question set")
    for row in rows:
        if row["answer_status"] != "ok" or row["judge_status"] != "ok":
            raise ValueError("Execution failures remain")
        if any(row[k] not in (0, 1) for k in KEYS):
            raise ValueError("Non-binary Judge score")
        if abs(compute_f1(row["predicted"], row["ground_truth"]) - row["f1"]) > 1e-12:
            raise ValueError("Saved F1 does not reproduce")


def compare(left, right):
    by_id = {r["question_id"]: r for r in right}
    f1_groups, judge_groups = defaultdict(list), defaultdict(list)
    for a in left:
        b = by_id[a["question_id"]]
        if any(a[k] != b[k] for k in ("sample_id", "question", "ground_truth", "category")):
            raise ValueError("Question identity mismatch")
        f1_groups[a["sample_id"]].append(b["f1"] - a["f1"])
        judge_groups[a["sample_id"]].append(mean(b[k] - a[k] for k in KEYS))
    f1 = macro_delta_interval(f1_groups, seed=20260914, samples=50000)
    sums = np.asarray([sum(v) for _, v in sorted(judge_groups.items())])
    counts = np.asarray([len(v) for _, v in sorted(judge_groups.items())])
    draws = np.random.default_rng(20260914).integers(0, len(sums), size=(50000, len(sums)))
    judge_bootstrap = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    deltas = [d for group in f1_groups.values() for d in group]
    return {
        "n_pairs": len(deltas), "direction": "candidate minus official PropMem",
        "f1_macro_delta_pp": 100 * f1["delta"], "f1_macro_ci95_pp": [100 * x for x in f1["ci95"]],
        "f1_micro_delta_pp": 100 * mean(deltas),
        "f1_win_tie_loss": {"wins": sum(d > 1e-12 for d in deltas), "ties": sum(abs(d) <= 1e-12 for d in deltas),
                            "losses": sum(d < -1e-12 for d in deltas)},
        "judge_delta_pp": 100 * sum(sums) / sum(counts),
        "judge_ci95_pp": (100 * np.quantile(judge_bootstrap, [0.025, 0.975])).tolist(),
        "f1_by_conversation_delta_pp": {name: 100 * mean(v) for name, v in sorted(f1_groups.items())},
        "bootstrap": "50,000 paired whole-conversation resamples; F1 conversation weighted, Judge question weighted",
    }


def trace_summary(paths):
    models, finish_reasons = Counter(), Counter()
    total = 0
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        response = payload["response"]
        models[response.get("model")] += 1
        for choice in response.get("choices", []):
            finish_reasons[choice.get("finish_reason")] += 1
        total += 1
    return {"responses": total, "returned_models": dict(models), "finish_reasons": dict(finish_reasons)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "data/a18_reuse_a16_20260913/full1986")
    args = parser.parse_args()
    base = args.directory.resolve()
    manifest = json.loads((base / "manifest.json").read_text())
    identity = manifest["identity"]
    if manifest["status"] != "complete":
        raise ValueError("Official experiment has not completed successfully")
    for path, expected in identity["runtime_sha256"].items():
        if sha(base / "runtime_code" / path) != expected:
            raise ValueError(f"Frozen runtime changed: {path}")
    if sha(base / "official_propmem.py") != identity["upstream_propmem_sha256"]:
        raise ValueError("Official source changed")
    official = json.loads((base / "official_propmem_results.json").read_text())["results"]
    verify(official, identity["questions"])
    variants = {"Official PropMem": metrics(official)}
    paired = {}
    for label, variant in (("A3", "a3_raw_sessions_adjacent"), ("A16", "a16_source_list_review"), ("A18", "a18_a16_scope_review")):
        rows = json.loads((args.reference_dir / f"{variant}_results.json").read_text())["results"]
        verify(rows, identity["questions"])
        variants[label] = metrics(rows)
        paired[label] = compare(official, rows)
    if sha(args.reference_dir / "a18_a16_scope_review_results.json") != identity["reference_result_sha256"]:
        raise ValueError("Frozen A18 reference was modified")
    verification = {"status": "passed", "n_questions": len(official), "all_f1_recomputed": True,
                    "all_answers_and_judgments_successful": True, "all_reference_question_identities_match": True,
                    "runtime_and_official_source_hashes_match": True, "evaluator_matches_a18": True,
                    "manifest_sha256": sha(base / "manifest.json"),
                    "result_sha256": sha(base / "official_propmem_results.json"),
                    "reader": trace_summary((base / "reader_traces").glob("*.json.gz")),
                    "judge": trace_summary((base / "judge_traces").glob("*.json.gz")),
                    "extraction": trace_summary((base / "ingestion_api_cache/chat").glob("*.json.gz")),
                    "attempt_statuses": dict(Counter(f"{a['role']}:{a['status']}" for r in official for a in r.get("attempts", [])))}
    atomic_write_json(base / "completion_verification.json", verification)
    atomic_write_json(base / "full_metric_summary.json", {"metric_scale": "percent", "variants": variants})
    atomic_write_json(base / "paired_comparison.json", {"comparisons": paired,
                      "limitations": ["Ten conversation clusters; intervals do not quantify model sampling variance.",
                                       "Official PropMem uses fresh ingestion and answers; A3/A16/A18 are the existing saved runs.",
                                       "Same configured Judge model, prompt, and scoring code; this is not a rerun of the original published score."]})
    lines = ["# 官方 PropMem：使用本地 Judge 的 LoCoMo 全量结果", "",
             f"官方 PropMem 全部 {len(official):,} 题作答及判分成功。F1 和 Judge 分开报告，以下均为百分制。", "",
             "| 指标 | 官方 PropMem 本次复跑 | A3 | A16 | A18 |", "|---|---:|---:|---:|---:|"]
    for label, key in (("F1，会话宏平均", "f1_macro"), ("F1，问题微平均", "f1_micro"),
                       ("Judge 相关性", "judge_relevant"), ("Judge 完整性", "judge_complete"),
                       ("Judge 准确性", "judge_accurate"), ("Judge 三项均分", "judge_mean")):
        lines.append("| " + label + " | " + " | ".join(f"{variants[name][key]:.4f}" for name in variants) + " |")
    delta = paired["A18"]
    lines.extend(["", f"A18 相对本次官方 PropMem：宏平均 F1 **{delta['f1_macro_delta_pp']:+.4f} 个百分点**，"
                  f"Judge **{delta['judge_delta_pp']:+.4f} 个百分点**。", "",
                  f"F1 按对话配对 bootstrap 95% 区间：{delta['f1_macro_ci95_pp']} 个百分点；逐题胜/平/负：{delta['f1_win_tie_loss']}。", "",
                  "## 配置与来源", "",
                  f"- 官方实现：仓库提交 `{identity['source_revision']}` 的原始 PropMem 类，所有方法保持原样。",
                  "- 官方默认检索：propositions 使用 0.8 vector + 0.2 BM25，原文 chunks 使用 0.7 vector + 0.3 BM25；Top-30 propositions、Top-3 chunks。",
                  "- 提取/作答：gpt-4.1-mini；embedding：text-embedding-3-small；作答 temperature=0.1、max_tokens=500、JSON 输出。",
                  "- Judge：gpt-5.2，与 A18 冻结的评价代码相同，包括相关性/完整性/准确性及无答案拒答规则。",
                  "- 本次重新提取记忆和生成官方答案；A3/A16/A18 取自此前全部成功的结果。",
                  "- 网关请求按每模型 90 RPM 调度；只重试执行失败，成功答案和成功判分保持不变。上游吞掉的请求/解析异常按执行错误记录，不能获得拒答分。",
                  "- 公开 README 的 60.50 F1 / 82.30 Judge 作为历史参考；本表的官方列是这次实际运行得到的分数。",
                  "- 十个对话的区间只反映样本差异，不涵盖重复模型运行的随机性。", "",
                  "## 产物", "", "- [完整指标](full_metric_summary.json)", "- [逐题配对比较](paired_comparison.json)",
                  "- [完成核验](completion_verification.json)", "- [逐题结果](official_propmem_results.json)",
                  "- [模型与源码配置](manifest.json)", ""])
    (base / "RESULTS.md").write_text("\n".join(lines))
    print(json.dumps({"metrics": variants, "a18_vs_official": delta, "verification": verification}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
