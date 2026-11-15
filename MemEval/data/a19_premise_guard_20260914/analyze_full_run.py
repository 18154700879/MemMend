"""Verify and summarize the completed A19 run without making model requests."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from agents_memory.evaluation import _is_refusal, compute_f1

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "full1986"
JUDGE = ("judge_relevant", "judge_complete", "judge_accurate")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sample_id"]].append(row["f1"])
    dimensions = {key: mean(row[key] for row in rows) for key in JUDGE}
    return {
        "f1_question_mean": mean(row["f1"] for row in rows),
        "f1_conversation_macro": mean(mean(values) for values in groups.values()),
        **dimensions,
        "judge_mean": mean(dimensions.values()),
    }


def main():
    manifest = read(OUT / "manifest.json")
    assert manifest["status"] == "complete", "Run must finish before final analysis"
    identity = manifest["identity"]
    source = Path(identity["source"]["source_dir"])
    anchor_path = source / "a18_a16_scope_review_results.json"
    assert sha(source / "manifest.json") == identity["source"]["manifest_sha256"]
    assert sha(anchor_path) == identity["source"]["results_sha256"]
    for relative, expected in identity["code_sha256"].items():
        assert sha(OUT / "runtime_code" / relative) == expected, relative
        assert sha(ROOT / relative) == expected, relative
    before_rows = read(anchor_path)["results"]
    after_rows = read(OUT / "a19_a18_premise_guard_results.json")["results"]
    before = {row["question_id"]: row for row in before_rows}
    after = {row["question_id"]: row for row in after_rows}
    assert len(before) == len(after) == len(after_rows) == 1986
    assert set(before) == set(after) == set(identity["selection"])
    summary = read(OUT / "comparison_summary.json")
    assert summary["retryable_rows"] == 0
    changed, blocked = [], []
    validation_errors = Counter()
    for qid, row in after.items():
        original = before[qid]
        assert row["answer_status"] == row["judge_status"] == "ok"
        assert all(row[key] in (0, 1) for key in JUDGE)
        assert row["question"] == original["question"]
        assert row["ground_truth"] == original["ground_truth"]
        assert math.isclose(row["f1"], compute_f1(row["predicted"], row["ground_truth"]), abs_tol=1e-12)
        diagnostic = row["answer_diagnostics"]["premise_guard"]
        rounds = diagnostic["rounds"]
        if diagnostic["review_status"] == "invalid_review":
            validation_errors.update(rounds[-1]["validation"]["errors"])
        if row["predicted"] != original["predicted"]:
            assert row["predicted"] == "None" and diagnostic["review_status"] == "accepted"
            changed.append({
                "question_id": qid, "question": row["question"], "category": row["category"],
                "ground_truth": row["ground_truth"], "before": original["predicted"],
                "after": row["predicted"], "f1_before": original["f1"], "f1_after": row["f1"],
                "judge_before": {key: original[key] for key in JUDGE},
                "judge_after": {key: row[key] for key in JUDGE},
                "judge_delta_sum": sum(row[key] - original[key] for key in JUDGE),
                "reason": diagnostic["reason"], "conflict": diagnostic["conflict"],
            })
        else:
            assert row["judge_reused"] and all(row[key] == original[key] for key in (*JUDGE, "f1"))
            proposed = [r for r in rounds if isinstance(r.get("value"), dict) and r["value"].get("decision") == "ABSTAIN"]
            if proposed:
                blocked.append({
                    "question_id": qid, "question": row["question"], "ground_truth": row["ground_truth"],
                    "before": row["predicted"], "review_status": diagnostic["review_status"],
                    "last_proposed_reason": proposed[-1]["value"].get("reason"),
                    "proposal_validation_errors": proposed[-1]["validation"]["errors"],
                    "final_decision": (rounds[-1].get("value") or {}).get("decision"),
                })
    baseline, candidate = metrics(before_rows), metrics(after_rows)
    for report, actual in ((summary["baseline"], baseline), (summary["candidate"], candidate)):
        assert math.isclose(report["failure_zero_question_micro_f1"], actual["f1_question_mean"], abs_tol=1e-12)
        assert math.isclose(report["failure_zero_conversation_macro_f1"], actual["f1_conversation_macro"], abs_tol=1e-12)
        assert math.isclose(report["failure_zero_judge_mean"], actual["judge_mean"], abs_tol=1e-12)
        for key in JUDGE:
            assert math.isclose(report["failure_zero_judge"][key], actual[key], abs_tol=1e-12)
    assert len(changed) == summary["changed_answers"]
    by_category = {}
    for category in sorted({row["category"] for row in after_rows}):
        ids = [qid for qid, row in after.items() if row["category"] == category]
        by_category[str(category)] = {"n": len(ids), "baseline": metrics([before[qid] for qid in ids]), "candidate": metrics([after[qid] for qid in ids])}
    execution = read(OUT / "execution_metadata.json")
    elapsed = (datetime.fromisoformat(manifest["finished_at"]) - datetime.fromisoformat(execution["started_at"])).total_seconds()
    audit = {
        "verification": "Complete inventory, original anchors, frozen/current code, F1, reused Judge scores and aggregate metrics verified",
        "n": len(after), "elapsed_seconds": elapsed,
        "baseline": baseline, "candidate": candidate,
        "delta_percentage_points": {key: 100 * (candidate[key] - baseline[key]) for key in baseline},
        "summary": summary, "by_category": by_category,
        "abstentions": {"before": sum(_is_refusal(r["predicted"]) for r in before_rows), "after": sum(_is_refusal(r["predicted"]) for r in after_rows)},
        "changed_reference_empty": sum(not str(r["ground_truth"]).strip() for r in changed),
        "changed_reference_nonempty": sum(bool(str(r["ground_truth"]).strip()) for r in changed),
        "changed_cases": changed, "unaccepted_abstention_proposals": blocked,
        "final_invalid_review_errors": dict(validation_errors),
        "note": "All 1986 questions included. Only changed answers rescored; unchanged answers share the exact A18 score. Empty-reference refusals use the existing deterministic scoring rule. No full-run labels or scores were used for routing or protocol changes.",
    }
    (OUT / "paired_audit_vs_a18.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    names = {"f1_conversation_macro": "F1（会话宏平均）", "f1_question_mean": "F1（逐题平均）", "judge_relevant": "Judge 相关性", "judge_complete": "Judge 完整性", "judge_accurate": "Judge 准确性", "judge_mean": "Judge 三项平均"}
    lines = ["**A19 全量 1,986 题结果**", "", f"Reader：`{identity['roles']['reader']['model']}`；Judge：`{identity['roles']['evaluator']['model']}`；协议版本：{identity['policy']['version']}；耗时：{elapsed / 60:.1f} 分钟。", "", "| 指标 | A18 | A19 | 变化（百分点） |", "|---|---:|---:|---:|"]
    lines.extend(f"| {label} | {100 * baseline[key]:.4f}% | {100 * candidate[key]:.4f}% | {audit['delta_percentage_points'][key]:+.4f} |" for key, label in names.items())
    lines.extend(["", "Judge 三项平均为相关性、完整性、准确性的等权平均；F1 单独报告。", "", f"新增拒答 {len(changed)} 题，其中标准答案为空 {audit['changed_reference_empty']} 题、非空 {audit['changed_reference_nonempty']} 题。Judge 改善 {summary['judge_improved']} 题、下降 {summary['judge_regressed']} 题。", "", f"核验状态：`{json.dumps(summary['review_status'], ensure_ascii=False)}`。尚有 {len(blocked)} 题出现过 ABSTAIN 提议，最终未被接受；这不代表它们都应当拒答。请求或评分失败：{summary['retryable_rows']}。", "", "所有改动及原文依据、未接受的拒答提议、分类指标见 [配对审计](paired_audit_vs_a18.json)。原始模型请求与响应保存在 `reader_traces` 和 `judge_traces`。", "", "此为固定 A19 规则的全量实验；已用于开发的 24 道诊断题包含在其中，因此不构成独立留出集实验。"])
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key in ("n", "elapsed_seconds", "baseline", "candidate", "delta_percentage_points", "changed_reference_empty", "changed_reference_nonempty")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
