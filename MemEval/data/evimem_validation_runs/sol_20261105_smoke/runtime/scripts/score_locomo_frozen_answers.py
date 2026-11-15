#!/usr/bin/env python3
"""Score frozen answers using pinned LoCoMo QA code and supplemental metrics.

Dependencies: nltk==3.8.1 rouge-score==0.1.2. No model or Judge calls.
The upstream source snapshot and its license live in --upstream-dir.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import string
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import regex
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import sentence_bleu
from rouge_score.rouge_scorer import RougeScorer

from agents_memory.evaluation import _is_refusal, compute_f1

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
UPSTREAM_SHA = "8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd"
CATEGORIES = {1: "Multi-hop", 2: "Temporal", 3: "Open-domain", 4: "Single-hop", 5: "Adversarial"}
JUDGE_KEYS = ("judge_relevant", "judge_complete", "judge_accurate")
DEFAULT_RUNS = {
    "A18": "data/a18_reuse_a16_20260913/full1986/a18_a16_scope_review_results.json",
    "A19": "data/a19_premise_guard_20260914/full1986/a19_a18_premise_guard_results.json",
    "A20": (
        "data/a20_quality_20260914/full1986_premise_v5/"
        "a20_premise_recheck/a20_premise_recheck_results.json"
    ),
    "Official_PropMem_matched": (
        "data/official_propmem_matched_20260914/"
        "full1986_parallel_embeddings/official_propmem_results.json"
    ),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def native_evaluator(directory):
    """Execute unchanged upstream function ASTs, excluding unused heavy imports."""
    path = directory / "task_eval/evaluation.py"
    if sha(path) != UPSTREAM_SHA:
        raise ValueError("LoCoMo evaluator differs from the pinned source")
    names = {"normalize_answer", "exact_match_score", "f1_score", "f1", "eval_question_answering"}
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError("Missing upstream QA functions")
    namespace = {
        "regex": regex,
        "string": string,
        "np": np,
        "Counter": Counter,
        "ps": PorterStemmer(),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def canonicalize_none(answer):
    """Protocol-only adapter, applied without question, category, or reference."""
    return "No information available" if answer.strip().casefold() == "none" else answer


def dataset_inventory(dataset):
    expected = {}
    for conversation in dataset:
        for index, qa in enumerate(conversation["qa"]):
            key = (conversation["sample_id"], index)
            if key in expected:
                raise ValueError("Duplicate conversation/index in dataset")
            expected[key] = qa
    return expected


def validate_rows(rows, expected):
    seen = set()
    qids = set()
    for row in rows:
        parts = row["question_id"].split(":", 2)
        if len(parts) != 3 or parts[0] != row["sample_id"]:
            raise ValueError("Invalid question identity")
        key = (parts[0], int(parts[1]))
        if key in seen or row["question_id"] in qids or key not in expected:
            raise ValueError("Duplicate or unknown question")
        seen.add(key)
        qids.add(row["question_id"])
        qa = expected[key]
        if (
            row["question"] != qa["question"]
            or row["category"] != qa["category"]
            or row["ground_truth"] != qa.get("answer", "")
        ):
            raise ValueError(f"Question/reference/category mismatch: {key}")
        if row.get("answer_status") != "ok" or row.get("judge_status") != "ok":
            raise ValueError(f"Incomplete answer or Judge: {key}")
        if any(row[k] not in (0, 1) for k in JUDGE_KEYS):
            raise ValueError(f"Invalid Judge score: {key}")
        if abs(row["f1"] - compute_f1(row["predicted"], row["ground_truth"])) > 1e-12:
            raise ValueError(f"Historical F1 does not reproduce: {key}")
    if seen != expected.keys():
        raise ValueError("Question inventory is incomplete")
    return qids


def supplemental(answer, reference, category, native, rouge):
    """Lexical metrics are undefined for category 5; do not reward empty targets."""
    if category == 5:
        return {k: None for k in ("normalized_em", "upstream_token_set_em", "bleu1", "rougeL")}
    target = str(reference)
    if category == 3:
        target = target.split(";")[0].strip()
    normalize = native["normalize_answer"]
    return {
        "normalized_em": float(normalize(answer) == normalize(target)),
        "upstream_token_set_em": float(native["exact_match_score"](answer, target)),
        "bleu1": sentence_bleu([target.lower().split()], answer.lower().split(), weights=(1.0,)),
        "rougeL": rouge.score(target, answer)["rougeL"].fmeasure,
    }


def score_rows(rows, native):
    def upstream_scores(adapt):
        qas = [
            {
                "answer": r["ground_truth"],
                "category": r["category"],
                "prediction": adapt(str(r["predicted"])),
            }
            for r in rows
        ]
        with redirect_stdout(io.StringIO()):
            scores, _, _ = native["eval_question_answering"](qas)
        return [float(s) for s in scores]

    raw = upstream_scores(lambda s: s)
    adapted = upstream_scores(canonicalize_none)
    rouge = RougeScorer(["rougeL"], use_stemmer=True)
    result = []
    for row, raw_score, adapted_score in zip(rows, raw, adapted, strict=True):
        answer = str(row["predicted"])
        result.append(
            {
                "question_id": row["question_id"],
                "sample_id": row["sample_id"],
                "category": row["category"],
                "official_category_name": CATEGORIES[row["category"]],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "predicted": answer,
                "memeval_f1": row["f1"],
                "locomo_qa_raw": raw_score,
                "locomo_qa_none_canonical": adapted_score,
                **{k: row[k] for k in JUDGE_KEYS},
                "judge_mean": mean(row[k] for k in JUDGE_KEYS),
                "judge_all_pass": float(all(row[k] for k in JUDGE_KEYS)),
                "refusal": _is_refusal(answer),
                "empty_reference": not str(row["ground_truth"]).strip(),
                "none_format_adapted": canonicalize_none(answer) != answer,
                **supplemental(answer, row["ground_truth"], row["category"], native, rouge),
            }
        )
    return result


def average(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return mean(values) if values else None


def summary(rows):
    by_conv = defaultdict(list)
    for row in rows:
        by_conv[row["sample_id"]].append(row)
    answerable = [r for r in rows if r["category"] != 5]
    adversarial = [r for r in rows if r["category"] == 5]
    adapter_effects = [
        r for r in answerable if abs(r["locomo_qa_none_canonical"] - r["locomo_qa_raw"]) > 1e-12
    ]
    tp = sum(r["refusal"] and r["empty_reference"] for r in rows)
    fp = sum(r["refusal"] and not r["empty_reference"] for r in rows)
    fn = sum(not r["refusal"] and r["empty_reference"] for r in rows)
    tn = len(rows) - tp - fp - fn
    return {
        "n_questions": len(rows),
        "n_cat1_4": len(answerable),
        "n_cat5": len(adversarial),
        "metrics": {
            "memeval_f1_macro": mean(average(rs, "memeval_f1") for rs in by_conv.values()),
            "memeval_f1_question_mean": average(rows, "memeval_f1"),
            **{
                k: average(rows, k)
                for k in (
                    *JUDGE_KEYS,
                    "judge_mean",
                    "judge_all_pass",
                    "locomo_qa_raw",
                    "locomo_qa_none_canonical",
                )
            },
            "locomo_f1_cat1_4": average(answerable, "locomo_qa_raw"),
            "locomo_f1_cat1_4_none_canonical": average(answerable, "locomo_qa_none_canonical"),
            **{
                f"{k}_cat1_4": average(answerable, k)
                for k in ("normalized_em", "upstream_token_set_em", "bleu1", "rougeL")
            },
            "adversarial_accuracy_raw": average(adversarial, "locomo_qa_raw"),
            "adversarial_accuracy_none_canonical": average(adversarial, "locomo_qa_none_canonical"),
            "refusal_precision": tp / (tp + fp) if tp + fp else None,
            "refusal_recall": tp / (tp + fn) if tp + fn else None,
            "false_refusal_rate_answerable_reference": fp / (fp + tn) if fp + tn else None,
        },
        "refusal_counts": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        },
        "none_format_adapted": sum(r["none_format_adapted"] for r in rows),
        "none_adapter_ordinary_effect": {
            "n_changed": len(adapter_effects),
            "sum_score_delta": sum(
                r["locomo_qa_none_canonical"] - r["locomo_qa_raw"] for r in adapter_effects
            ),
            "question_ids": [r["question_id"] for r in adapter_effects],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/a20_locomo_metrics_20260914"
    )
    parser.add_argument(
        "--upstream-dir",
        type=Path,
        default=ROOT / "data/a20_locomo_metrics_20260914/upstream_locomo",
    )
    parser.add_argument("--run", action="append", help="NAME=RESULTS_JSON; repeat for comparisons")
    args = parser.parse_args()
    runs = DEFAULT_RUNS if not args.run else dict(item.split("=", 1) for item in args.run)
    expected = dataset_inventory(read(args.data_file))
    native = native_evaluator(args.upstream_dir)
    reports, scored, provenance = {}, {}, {}
    inventory = None
    for name, relative in runs.items():
        path = (ROOT / relative).resolve()
        manifest_path = next(
            (
                p / "manifest.json"
                for p in (path.parent, path.parent.parent)
                if (p / "manifest.json").exists()
            ),
            None,
        )
        if manifest_path is None or read(manifest_path)["status"] != "complete":
            raise ValueError(f"Completed run manifest required: {path}")
        payload = read(path)
        rows = payload["results"]
        qids = validate_rows(rows, expected)
        if inventory is not None and inventory != qids:
            raise ValueError("Frozen runs have different question IDs")
        inventory = qids
        scored[name] = score_rows(rows, native)
        reports[name] = {
            **summary(scored[name]),
            "by_category": {
                str(cat): {
                    "name": label,
                    **summary([r for r in scored[name] if r["category"] == cat]),
                }
                for cat, label in CATEGORIES.items()
                if any(r["category"] == cat for r in scored[name])
            },
        }
        if (
            abs(
                reports[name]["metrics"]["memeval_f1_macro"]
                - payload["summary"]["failure_zero_conversation_macro_f1"]
            )
            > 1e-12
        ):
            raise ValueError("Historical aggregate F1 does not reproduce")
        provenance[name] = {
            "path": str(path),
            "sha256": sha(path),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha(manifest_path),
        }
        print(json.dumps({"variant": name, **reports[name]["metrics"]}), flush=True)
    pairs = {}
    if "A20" in reports:
        for name, report in reports.items():
            if name == "A20":
                continue
            pairs[f"A20_vs_{name}"] = {
                k: reports["A20"]["metrics"][k] - value
                for k, value in report["metrics"].items()
                if value is not None and reports["A20"]["metrics"][k] is not None
            }
    manifest = {
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_runs": provenance,
        "dataset_sha256": sha(args.data_file),
        "scorer_sha256": sha(__file__),
        "historical_evaluation_sha256": sha(ROOT / "src/agents_memory/evaluation.py"),
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_evaluator_sha256": UPSTREAM_SHA,
        "packages": {p: version(p) for p in ("nltk", "rouge-score", "regex", "numpy")},
        "new_model_calls": 0,
        "tokens_used_for_selection": False,
        "notes": [
            "Upstream QA functions are executed unchanged; unused BERTScore imports are excluded.",
            "LoCoMo aggregates per question, while historical main F1 aggregates per conversation.",
            "Raw QA is literal upstream scoring. Adapted QA maps only exact None to the upstream "
            "refusal phrase, for every category and every method.",
            "The global adapter may create partial overlap with 'no' in answerable references; "
            "its category-1-4 F1 and per-question effects are reported separately. "
            "Raw ordinary-QA and supplemental metrics do not use this adapter.",
            "Supplemental lexical metrics use raw answers on categories 1-4 only; category 3 "
            "references use the segment before the first semicolon, as in upstream QA.",
            "BLEU-1 is mean NLTK sentence BLEU with lowercase whitespace tokens, unigram weights, "
            "brevity penalty, no smoothing.",
            "ROUGE-L is rouge-score F measure with Porter stemming. It does not call the upstream "
            "rougel_score helper, which actually returns ROUGE-1.",
            "Normalized EM requires string equality after upstream normalization; "
            "upstream_token_set_em separately reproduces the order-insensitive helper.",
            "Refusal precision/recall use the unchanged MemEval refusal detector and empty "
            "references as positive labels; the two category-5 No references remain answerable "
            "in this diagnostic.",
            "No evidence-retrieval recall is inferred: upstream defaults missing context to 1, "
            "which would be misleading for these answer-only outputs.",
            "Historical stage comparisons are not a newly randomized factorial ablation "
            "or a fresh official-protocol generation run.",
        ],
    }
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for filename, payload in (
        (
            "metric_summary.json",
            {"scale": "fractions", "variants": reports, "paired_deltas": pairs},
        ),
        ("per_question_metrics.json", scored),
    ):
        (output / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    if scored:
        first = next(iter(scored.values()))[0]
        with (output / "per_question_metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["variant", *first])
            writer.writeheader()
            for name, rows in scored.items():
                writer.writerows({"variant": name, **row} for row in rows)
    metric_keys = list(next(iter(reports.values()))["metrics"])
    with (output / "metric_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["variant", "n_questions", "n_cat1_4", "n_cat5"]
            + [key + "_percent" for key in metric_keys],
        )
        writer.writeheader()
        for name, report in reports.items():
            writer.writerow(
                {
                    "variant": name,
                    **{key: report[key] for key in ("n_questions", "n_cat1_4", "n_cat5")},
                    **{
                        key + "_percent": None if value is None else 100 * value
                        for key, value in report["metrics"].items()
                    },
                }
            )
    manifest["output_sha256"] = {
        name: sha(output / name)
        for name in (
            "metric_summary.json",
            "metric_summary.csv",
            "per_question_metrics.json",
            "per_question_metrics.csv",
        )
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {output / 'metric_summary.json'}")


if __name__ == "__main__":
    main()
