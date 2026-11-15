"""Offline paired analysis of completed P1/P2 runs; no model calls."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict

import nltk
import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent / "full1986_p1_p2"
JUDGE = ("judge_relevant", "judge_complete", "judge_accurate")
PATHS = {
    "A19": ROOT / "data/a19_premise_guard_20260914/full1986/a19_a18_premise_guard_results.json",
    "A20": ROOT
    / (
        "data/a20_quality_20260914/full1986_premise_v5/"
        "a20_premise_recheck/a20_premise_recheck_results.json"
    ),
    "P1": RUN / "a20_p1_abstain_only/a20_p1_abstain_only_results.json",
    "P2": RUN / "a20_p2_restore_only/a20_p2_restore_only_results.json",
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(before, after):
    groups = defaultdict(list)
    changed = []
    for qid, old in before.items():
        new = after[qid]
        assert all(old[k] == new[k] for k in ("question", "ground_truth", "category", "sample_id"))
        df = new["f1"] - old["f1"]
        dj = sum(new[k] - old[k] for k in JUDGE)
        groups[old["sample_id"]].append((df, dj))
        if old["predicted"] != new["predicted"]:
            changed.append(
                {
                    "question_id": qid,
                    "question": old["question"],
                    "category": old["category"],
                    "reference": old["ground_truth"],
                    "before": old["predicted"],
                    "after": new["predicted"],
                    "f1_delta": df,
                    "judge_dimension_delta": dj,
                    "verification": new["answer_diagnostics"]
                    .get("quality_review", {})
                    .get("verification"),
                }
            )
    values = [groups[sample] for sample in sorted(groups)]
    f1 = np.array([mean(v[0] for v in rows) for rows in values])
    judge_passes = np.array([sum(v[1] for v in rows) for rows in values])
    counts = np.array([len(rows) for rows in values])
    samples = np.random.default_rng(20260915).integers(0, len(values), size=(50000, len(values)))
    f1_samples = f1[samples].mean(axis=1)
    judge_samples = judge_passes[samples].sum(axis=1) / (3 * counts[samples].sum(axis=1))
    summary = {
        "n_questions": len(before),
        "n_conversations": len(groups),
        "changed_answers": len(changed),
        "f1_macro_delta": float(f1.mean()),
        "judge_delta": float(judge_passes.sum() / (3 * counts.sum())),
        "f1_macro_delta_ci95": np.quantile(f1_samples, [0.025, 0.975]).tolist(),
        "judge_delta_ci95": np.quantile(judge_samples, [0.025, 0.975]).tolist(),
        "f1_wins": sum(c["f1_delta"] > 1e-12 for c in changed),
        "f1_losses": sum(c["f1_delta"] < -1e-12 for c in changed),
        "judge_wins": sum(c["judge_dimension_delta"] > 0 for c in changed),
        "judge_losses": sum(c["judge_dimension_delta"] < 0 for c in changed),
        "net_judge_dimensions": int(judge_passes.sum()),
    }
    return summary, changed


def main():
    manifest = read(RUN / "manifest.json")
    assert manifest["status"] == "complete", "Require completed P1 and P2"
    audit = read(RUN / "trace_verification.json")
    assert audit["status"] == "verified" and audit["n_questions"] == 1986
    supplemental = read(RUN / "locomo_metrics/metric_summary.json")["variants"]
    supplemental_manifest = read(RUN / "locomo_metrics/manifest.json")
    runs = {}
    for name, path in PATHS.items():
        payload = read(path)
        rows = payload["results"]
        runs[name] = {row["question_id"]: row for row in rows}
        assert len(runs[name]) == len(rows) == 1986
        assert sha(path) == supplemental_manifest["input_runs"][name]["sha256"]
        assert all(row["judge_status"] == row["answer_status"] == "ok" for row in rows)
        if name in {"P1", "P2"}:
            assert payload["gateway_configuration"] == manifest["identity"]
    assert all(set(rows) == set(runs["A19"]) for rows in runs.values())

    web = ROOT / "data/a20_locomo_metrics_20260914/web_references"
    reference = read(web / "nemori_same_metric_comparison.json")
    source = web / "nemori_evaluation_locomo_metrics_utils.py"
    assert sha(source) == reference["upstream_sha256"]
    punkt = Path(str(nltk.data.find("tokenizers/punkt/PY3/english.pickle")))
    assert sha(punkt) == reference["punkt_sha256"]
    assert nltk.__version__ == reference["nltk_version"]
    names = {"simple_tokenize", "calculate_bleu_scores", "calculate_metrics"}
    nodes = [
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {n.name for n in nodes} == names
    namespace = {
        "nltk": nltk,
        "sentence_bleu": sentence_bleu,
        "SmoothingFunction": SmoothingFunction,
        "Dict": Dict,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    nemori, scored = {}, {}
    for name, rows in runs.items():
        scored[name] = [
            {
                "question_id": qid,
                "category": row["category"],
                **namespace["calculate_metrics"](row["predicted"], row["ground_truth"]),
            }
            for qid, row in rows.items()
            if row["category"] != 5
        ]
        assert len(scored[name]) == 1540
        nemori[name] = {k: mean(r[k] for r in scored[name]) for k in ("f1", "bleu1", "exact_match")}
        if name in {"A19", "A20"}:
            old = reference["local_frozen_answers_scored_with_nemori_code"][name]
            assert abs(nemori[name]["f1"] - old["F1"]) < 1e-12
            assert abs(nemori[name]["bleu1"] - old["BLEU1"]) < 1e-12

    comparisons, cases = {}, {}
    for candidate in ("P1", "P2"):
        for baseline in ("A19", "A20"):
            key = candidate + "_vs_" + baseline
            comparisons[key], cases[key] = paired(runs[baseline], runs[candidate])
            assert (
                abs(
                    comparisons[key]["f1_macro_delta"]
                    - (
                        supplemental[candidate]["metrics"]["memeval_f1_macro"]
                        - supplemental[baseline]["metrics"]["memeval_f1_macro"]
                    )
                )
                < 1e-12
            )
    report = {
        "status": "complete",
        "new_analysis_model_calls": 0,
        "run_manifest_sha256": sha(RUN / "manifest.json"),
        "inputs": {name: {"path": str(path), "sha256": sha(path)} for name, path in PATHS.items()},
        "paired_comparisons": comparisons,
        "nemori_metrics": nemori,
        "nemori_public_weighted_approximate": reference["nemori_weighted_from_rounded_rows"],
        "nemori_metric_source": reference["upstream"],
        "nemori_metric_source_sha256": sha(source),
        "nltk_version": nltk.__version__,
        "punkt_sha256": sha(punkt),
        "statistics": (
            "50,000 paired conversation bootstrap draws, seed 20260915; "
            "fixed answers, not generation variance"
        ),
        "run_scope": (
            "P1/P2 freshly generated on frozen A19/A18. A20 is a historical full-path run, "
            "not a contemporaneous paired proposal sample."
        ),
        "analysis_script_sha256": sha(Path(__file__)),
    }
    destination = RUN / "analysis"
    destination.mkdir(exist_ok=True)
    for filename, value in [
        ("paired_analysis.json", report),
        ("paired_cases.json", cases),
        ("nemori_per_question.json", scored),
    ]:
        (destination / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    table = []
    for name in PATHS:
        metrics = supplemental[name]["metrics"]
        table.append(
            {
                "method": name,
                **{
                    k: metrics[k] * 100
                    for k in (
                        "memeval_f1_macro",
                        "judge_mean",
                        "refusal_precision",
                        "refusal_recall",
                        "false_refusal_rate_answerable_reference",
                        "normalized_em_cat1_4",
                        "rougeL_cat1_4",
                    )
                },
                "nemori_f1": nemori[name]["f1"] * 100,
                "nemori_bleu1": nemori[name]["bleu1"] * 100,
            }
        )
    with (destination / "quality_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(
        json.dumps(
            {"quality_table": table, "paired_comparisons": comparisons},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
