#!/usr/bin/env python3
"""Offline Chinese report and English SVG/PDF figures for the Sol repair study.

Uses saved metrics and confidence intervals; never imports the experiment runner
or calls a model. Plotting requires matplotlib, preferably in a separate venv.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("Full_VAR", "SC", "AR", "AR_VCR")
CANDIDATES = ("SC", "AR", "AR_VCR")
LABELS = {"Full_VAR": "Full VAR", "SC": "SC", "AR": "AR", "AR_VCR": "AR + VCR"}
COLORS = {"SC": "#4D78A0", "AR": "#D29335", "AR_VCR": "#238B78"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, inputs):
    raw = path.read_bytes()
    inputs[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def validate_stat(delta, interval):
    require(type(delta) in (int, float) and math.isfinite(delta), "Nonfinite paired effect")
    require(isinstance(interval, list) and len(interval) == 2, "Missing 95% interval")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in interval), "Nonfinite CI")
    require(interval[0] <= interval[1], "Reversed confidence interval")


def load_report(run_dir, scope):
    inputs = {}
    manifest = read(run_dir / "manifest.json", inputs)
    require(manifest["identity"].get("model") == "gpt-5.6-sol", "Expected Sol experiment")
    require(manifest["identity"].get("independent_test_set") is False, "Development scope changed")
    result = {"scope": scope, "arms": {}, "comparisons": {}, "source_files_sha256": inputs}
    if scope == "pilot":
        source = read(run_dir / "pilot_analysis/metrics.json", inputs)
        ids = source.get("question_ids", [])
        require(
            source.get("n_expected") == source.get("n_complete_all_arms") == 200,
            "Pilot report requires all fixed 200 questions; partial scores are not accepted",
        )
        require(len(ids) == len(set(ids)) == 200, "Pilot IDs must be 200 unique questions")
        require(
            set(ids) == set(manifest["identity"].get("pilot_question_ids", [])),
            "Pilot questions differ from the frozen experiment identity",
        )
        counts = Counter(qid.split(":", 1)[0] for qid in ids)
        require(len(counts) == 10 and set(counts.values()) == {20}, "Expected 20 per conversation")
        require(source.get("independent_test_set") is False, "Pilot is development data")
        result.update(n_questions=200, n_conversations=10, bootstrap=source["bootstrap"])
        for arm in ARMS:
            s = source["arms"][arm]
            require(s["n"] == 200, "Every arm must contain the same full pilot")
            result["arms"][arm] = {
                "macro_f1": s["macro_f1"],
                "judge_mean": s["judge_mean"],
                "false_refusals": s["false_refusals"],
                "correct_refusals": s["correct_refusals"],
                "nonempty_references": s["nonempty_references"],
                "empty_references": s["empty_references"],
            }
        for arm in CANDIDATES:
            s = source["comparisons"][f"{arm}_vs_Full_VAR"]
            require(s["n_pairs"] == 200, "Partial pilot comparison")
            result["comparisons"][arm] = {
                "macro_f1": {"delta": s["delta_macro_f1"], "ci95": s["delta_macro_f1_ci95"]},
                "judge_mean": {"delta": s["delta_judge"], "ci95": s["delta_judge_ci95"]},
            }
    else:
        require(manifest.get("status") == "complete", "Full source manifest is not complete")
        source = read(run_dir / "analysis/metric_summary.json", inputs)
        require(source.get("status") == "complete", "Full analysis is not complete")
        require(source.get("independent_test_set") is False, "Full LoCoMo is development data")
        pairs = source.get("paired_comparisons")
        if pairs is None:
            pairs = read(run_dir / "analysis/paired_comparisons.json", inputs)
            pairs = pairs.get("paired_comparisons", pairs)
        result.update(n_questions=1986, n_conversations=10)
        for arm in ARMS:
            s = source["variants"][arm]
            audit = s["audit"]
            require(
                s["n_questions"] == s["audit"]["n_successful"] == 1986,
                f"Full report requires 1,986 successful questions in {arm}",
            )
            require(
                audit["status"] == "complete" and audit["n_expected"] == 1986,
                f"Incomplete full audit: {arm}",
            )
            require(
                s["n_conversations"] == 10
                and not any(
                    audit.get(k, 0) for k in ("n_missing", "answer_failures", "judge_failures")
                ),
                "Full inventory failed",
            )
            path = run_dir / arm / f"{arm}_results.json"
            require(
                Path(s["provenance"]["path"]).resolve() == path.resolve(),
                "Final analyzer used a different run's answers",
            )
            require(sha(path) == s["provenance"]["sha256"], "Final source changed after analysis")
            inputs[str(path)] = s["provenance"]["sha256"]
            counts = s["refusal_counts"]
            result["arms"][arm] = {
                "macro_f1": s["metrics"]["memeval_f1_macro"],
                "judge_mean": s["metrics"]["judge_mean"],
                "false_refusals": counts["false_positive"],
                "correct_refusals": counts["true_positive"],
                "nonempty_references": s["nonempty_reference_denominator"],
                "empty_references": s["empty_reference_denominator"],
            }
        for arm in CANDIDATES:
            s = pairs[f"{arm}_vs_Full_VAR"]
            require(
                s["n_pairs"] == 1986
                and s["n_conversations"] == 10
                and s["full_inventory_comparison"],
                "Full paired comparison is incomplete",
            )
            require(
                s["baseline"] == "Full_VAR" and s["candidate"] == arm,
                "Comparison orientation differs",
            )
            if "bootstrap" in result:
                require(result["bootstrap"] == s["bootstrap"], "Bootstrap settings differ")
            result["bootstrap"] = s["bootstrap"]
            result["comparisons"][arm] = {
                "macro_f1": s["metrics"]["memeval_f1_macro"],
                "judge_mean": s["metrics"]["judge_mean"],
            }
    require(result["bootstrap"]["unit"] == "whole_conversation", "Unexpected bootstrap unit")
    for arm in ARMS:
        for metric in ("macro_f1", "judge_mean"):
            value = result["arms"][arm][metric]
            require(
                type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                "Score is not a finite fraction",
            )
    for arm in CANDIDATES:
        for metric, stat in result["comparisons"][arm].items():
            validate_stat(stat["delta"], stat["ci95"])
            difference = result["arms"][arm][metric] - result["arms"]["Full_VAR"][metric]
            require(
                math.isclose(difference, stat["delta"], abs_tol=1e-10),
                "Saved paired delta does not reproduce from matching arm scores",
            )
    return result


def caption(report):
    if report["scope"] == "pilot":
        scope = (
            "GPT-5.6 Sol on the fixed 200-question LoCoMo development pilot "
            "(20 questions per conversation). These results are not the full "
            "1,986-question evaluation and are not an independent test."
        )
    else:
        scope = (
            "GPT-5.6 Sol on all 1,986 LoCoMo questions from 10 conversations. "
            "The inventory includes questions used for development and the fixed pilot; "
            "it is not an independent test."
        )
    return (
        scope + " Changes in conversation-macro F1 and Judge score are relative to the frozen "
        "Full VAR baseline, in percentage points. Whiskers show 95% paired intervals from "
        f"{report['bootstrap']['samples']:,} whole-conversation bootstrap draws. "
        "SC is the frozen upstream answer; AR verifies restoration of SC; AR + VCR shares "
        "the same AR output and applies verified completion review. Intervals describe fixed "
        "answers and exclude generation and repeated-Judge variability."
    )


def draw(report, output):
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="sol_report_mpl_"))
    os.environ.setdefault("XDG_CACHE_HOME", os.environ["MPLCONFIGDIR"])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#89929B",
            "axes.linewidth": 0.6,
            "text.color": "#263442",
            "axes.labelcolor": "#263442",
            "xtick.color": "#4B5661",
            "ytick.color": "#263442",
            "savefig.facecolor": "white",
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.65), sharex=True, sharey=True)
    intervals = [s["ci95"] for arm in CANDIDATES for s in report["comparisons"][arm].values()]
    lo = min(0, min(v[0] for v in intervals) * 100)
    hi = max(0, max(v[1] for v in intervals) * 100)
    span = max(hi - lo, 1)
    for ax, metric, title in zip(axes, ("macro_f1", "judge_mean"), ("(a) Macro F1", "(b) Judge")):
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=14)
        ax.axvline(0, color="#364756", linewidth=0.9, zorder=2)
        ax.grid(axis="x", color="#E3E8EB", linewidth=0.6, zorder=0)
        for y, arm in enumerate(CANDIDATES):
            s = report["comparisons"][arm][metric]
            delta, lower, upper = 100 * s["delta"], 100 * s["ci95"][0], 100 * s["ci95"][1]
            ax.barh(y, delta, height=0.48, color=COLORS[arm], alpha=0.9, zorder=3)
            ax.plot([lower, upper], [y, y], color="#263442", linewidth=1, zorder=4)
            ax.vlines([lower, upper], y - 0.075, y + 0.075, color="#263442", linewidth=1, zorder=4)
            ax.scatter(
                [delta], [y], color="white", edgecolor="#263442", linewidth=0.7, s=17, zorder=5
            )
            ax.text(
                delta,
                y - 0.33,
                f"{delta:+.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=COLORS[arm],
            )
        ax.set_yticks(range(len(CANDIDATES)), [LABELS[a] for a in CANDIDATES])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", length=3, width=0.6)
        ax.set_xlim(lo - 0.07 * span, hi + 0.08 * span)
        ax.set_ylim(2.55, -0.8)
        ax.set_xlabel("Change vs. Full VAR (percentage points)", fontsize=8.5)
        ax.xaxis.set_major_locator(MultipleLocator(max(1, round(span / 5))))
    title = (
        "Fixed 200-question development pilot"
        if report["scope"] == "pilot"
        else ("Full 1,986-question development evaluation")
    )
    figure.suptitle(f"GPT-5.6 Sol  |  {title}", fontsize=11, fontweight="bold", y=0.965)
    footer = (
        "20 questions per conversation; not full evaluation or an independent test."
        if report["scope"] == "pilot"
        else "Includes development and pilot questions; not an independent test."
    )
    figure.text(0.5, 0.058, footer, ha="center", fontsize=7.5, color="#4B5661")
    figure.text(
        0.5,
        0.014,
        f"95% paired intervals: {report['bootstrap']['samples']:,} "
        "whole-conversation bootstrap draws.",
        ha="center",
        fontsize=7.5,
        color="#4B5661",
    )
    figure.subplots_adjust(left=0.105, right=0.985, top=0.76, bottom=0.25, wspace=0.23)
    stem = output / "sol_improvement_deltas"
    figure.savefig(stem.with_suffix(".svg"))
    figure.savefig(stem.with_suffix(".pdf"), metadata={"Title": title, "Subject": caption(report)})
    figure.savefig(stem.with_suffix(".png"), dpi=180)
    plt.close(figure)


def markdown(report):
    pilot = report["scope"] == "pilot"
    title = "Sol 修复实验：固定 200 题开发集预实验" if pilot else "Sol 修复实验：全量 1,986 题"
    lines = [f"# {title}", ""]
    if pilot:
        lines += [
            "本报告只包含预先固定的 **200 题开发集**：10 个对话，每个对话 20 题。"
            "四组使用完全相同的问题。**不能当作全量 1,986 题成绩或独立测试结果。**",
            "",
        ]
    else:
        lines += [
            "四组均已完成 10 个对话、1,986 题及评分。全量包含此前用于开发和预实验的问题，"
            "不能称为独立测试集。",
            "",
        ]
    lines += [
        "| 方法 | 宏 F1 (%) | Judge (%) | 误拒答 / 非空参考 | 正确拒答 / 空参考 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = report["arms"][arm]
        lines.append(
            f"| {LABELS[arm]} | {100 * s['macro_f1']:.2f} | {100 * s['judge_mean']:.2f} "
            f"| {s['false_refusals']}/{s['nonempty_references']} "
            f"| {s['correct_refusals']}/{s['empty_references']} |"
        )
    lines += [
        "",
        "宏 F1 按对话等权平均；Judge 为逐题三项二值评分的平均值。拒答计数沿用原实验"
        "的关键词判定，可能把含局部 `None` 的复合答案计作拒答；"
        "误拒答减少不等于所有恢复答案都正确。",
        "",
        "| 相对 Full VAR | Δ宏 F1 [95% 区间] | ΔJudge [95% 区间] |",
        "|---|---:|---:|",
    ]
    for arm in CANDIDATES:
        stats = []
        for metric in ("macro_f1", "judge_mean"):
            s = report["comparisons"][arm][metric]
            stats.append(
                f"{100 * s['delta']:+.2f} [{100 * s['ci95'][0]:+.2f}, {100 * s['ci95'][1]:+.2f}]"
            )
        lines.append(f"| {LABELS[arm]} | {stats[0]} | {stats[1]} |")
    lines += [
        "",
        "增量单位为百分点。区间复用已保存的整对话配对 bootstrap 结果"
        f"（{report['bootstrap']['samples']:,} 次），仅刻画固定答案的对话样本差异，"
        "不覆盖生成采样或 Judge 重跑波动。这里不作 SOTA 或独立泛化结论。",
        "",
        "SC 是冻结的上游答案；AR 对恢复 SC 答案进行独立核验；AR + VCR 共用同一份 AR 输出，"
        "再对符合预设路由的问题进行完成性修复及验证。原始 Full VAR 结果保留作为基线。",
        "",
        "![相对 Full VAR 的配对增量](sol_improvement_deltas.png)",
        "",
        "论文插图：[PDF](sol_improvement_deltas.pdf) · [SVG](sol_improvement_deltas.svg) · "
        "[LaTeX 插入片段](figure.tex)",
        "",
        "英文图注：",
        "",
        caption(report),
        "",
    ]
    return "\n".join(lines)


def wait_full(run_dir):
    """Wait at most two hours; do not mistake an abandoned run for live progress."""
    deadline = time.monotonic() + 7200
    progress_path = run_dir / "progress.json"
    lock_path = run_dir / ".run.lock"
    while True:
        progress = json.loads(progress_path.read_text())
        if progress.get("status") == "complete":
            return
        if progress.get("status") == "interrupted":
            raise RuntimeError("Full run is interrupted; no final report generated")
        require(lock_path.exists(), "Run lock is missing before completion")
        with lock_path.open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)
                final = json.loads(progress_path.read_text())
                if final.get("status") == "complete":
                    return
                raise RuntimeError("Run lock is free before completion; no final report generated")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Full report wait exceeded two hours")
        print(
            f"Waiting for final analysis: {progress.get('n_complete_all_arms', '?')}/1986; "
            f"status={progress.get('status', 'unknown')}",
            flush=True,
        )
        time.sleep(min(30, remaining))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=ROOT / "data/sol_improvement_20260917/ar_vcr_low_r1"
    )
    parser.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    parser.add_argument(
        "--wait-full", action="store_true", help="Wait up to 2h for full completion"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    args.run_dir = args.run_dir.resolve()
    output = (
        args.output_dir or ROOT / "data/sol_improvement_20260917/report" / args.scope
    ).resolve()
    require(
        output != args.run_dir and args.run_dir not in output.parents,
        "Report outputs must be outside the frozen experiment directory",
    )
    require(not args.wait_full or args.scope == "full", "--wait-full requires --scope full")
    if args.wait_full:
        wait_full(args.run_dir)
    report = load_report(args.run_dir, args.scope)
    output.mkdir(parents=True, exist_ok=True)
    (output / "plot_data.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    draw(report, output)
    report_text = markdown(report)
    if args.scope == "pilot":
        for filename, label in (
            ("changed_answers.json", "逐题改动审计"),
            ("incremental_usage.json", "新增请求用量（不含原上游生成）"),
        ):
            path = args.run_dir / "pilot_analysis" / filename
            if path.exists():
                report_text += f"\n[{label}]({os.path.relpath(path, output)})\n"
    (output / "RESULTS_ZH.md").write_text(report_text)
    (output / "caption.txt").write_text(caption(report) + "\n")
    (output / "figure.tex").write_text(
        "\\begin{figure}[t]\n\\centering\n"
        "\\includegraphics[width=\\linewidth]{sol_improvement_deltas.pdf}\n"
        "\\caption{" + caption(report).replace("%", "\\%") + "}\n"
        f"\\label{{fig:sol-improvement-{args.scope}}}\n\\end{{figure}}\n"
    )
    outputs = (
        "plot_data.json",
        "RESULTS_ZH.md",
        "caption.txt",
        "figure.tex",
        "sol_improvement_deltas.svg",
        "sol_improvement_deltas.pdf",
        "sol_improvement_deltas.png",
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "scope": args.scope,
                "n_questions": report["n_questions"],
                "new_model_calls": 0,
                "independent_test_set": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "script_sha256": sha(__file__),
                "input_sha256": report["source_files_sha256"],
                "output_sha256": {name: sha(output / name) for name in outputs},
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "scope": args.scope,
                "n_questions": report["n_questions"],
                "output_dir": str(output),
                "new_model_calls": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
