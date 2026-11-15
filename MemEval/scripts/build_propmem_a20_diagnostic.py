#!/usr/bin/env python3
"""Freeze a Judge-informed development selection before A20 model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import run_propmem_a19_reuse as a19

from agents_memory.evaluation import _is_refusal

ROOT = a19.ROOT
A19_DIR = ROOT / "data/a19_premise_guard_20260914/full1986"
OFFICIAL_DIR = ROOT / "data/official_propmem_matched_20260914/full1986_parallel_embeddings"
KNOWN_CASES = {
    "conv-30:20": "False refusal: narrower fashion internship can satisfy design internship.",
    "conv-26:154": "Missed person conflict: agency belongs to Caroline, not Melanie.",
    "conv-26:13": "Missing career audience: transgender people.",
    "conv-26:125": "First-person owner: my slipper must name Melanie.",
    "conv-26:100": "Wrong language and omitted purpose of the place.",
    "conv-26:107": "Generic paraphrase omits source-specific reason for running.",
    "conv-26:31": "Temporal granularity: month omits the stated relative week.",
    "conv-26:29": "Judge noise control: equivalent absolute and relative dates.",
    "conv-26:52": "Incomplete pet-name set.",
    "conv-26:61": "Incomplete musician set.",
    "conv-26:68": "Unanchored duration: seven years versus since 2016.",
    "conv-30:30": "Existing refusal despite a documented planned studio date.",
    "conv-26:42": "Preference lacks a brief personal reason; Judge also shows variability.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    for source in (A19_DIR, OFFICIAL_DIR):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Diagnostic artifacts must be separate from frozen runs")
    source_path = A19_DIR / f"{a19.A19_NAME}_results.json"
    official_path = OFFICIAL_DIR / "official_propmem_results.json"
    payload = a19.read(source_path)
    rows = payload["results"]
    official = {row["question_id"]: row for row in a19.read(official_path)["results"]}
    assert {row["question_id"] for row in rows} == set(official)
    assert all(row["ground_truth"] == official[row["question_id"]]["ground_truth"] for row in rows)
    aliases = {":".join(row["question_id"].split(":")[:2]): row for row in rows}
    selected = {}

    def add(row, group, reason):
        if row["question_id"] in selected:
            raise ValueError("Duplicate diagnostic question")
        selected[row["question_id"]] = {"group": group, "reason": reason}

    for short, reason in KNOWN_CASES.items():
        add(aliases[short], "known_case", reason)

    def order(row):
        return hashlib.sha256(("a20-development-20260914:" + row["question"]).encode()).hexdigest()

    def answerable(row):
        return bool(str(row["ground_truth"]).strip())

    for sample in sorted({row["sample_id"] for row in rows} - {"conv-26", "conv-30"}):
        candidates = [
            row
            for row in rows
            if row["sample_id"] == sample
            and answerable(row)
            and not row["judge_complete"]
            and official[row["question_id"]]["judge_complete"]
        ]
        add(
            min(candidates, key=order),
            "other_conversation_gap",
            "Hash-selected answerable completeness failure where matched official passed.",
        )

    def take(count, predicate, group):
        candidates = sorted(
            (row for row in rows if row["question_id"] not in selected and predicate(row)),
            key=order,
        )
        if len(candidates) < count:
            raise ValueError(f"Not enough controls: {group}")
        for row in candidates[:count]:
            add(row, group, "Hash-selected control; selected before A20 generation.")

    def full_pass(row):
        return all(row[key] == 1 for key in a19.paired.JUDGE_KEYS)

    take(
        8,
        lambda r: (
            answerable(r)
            and full_pass(r)
            and not _is_refusal(r["predicted"])
            and a19.review_route(r["question"], r["predicted"]) == "review"
        ),
        "correct_answer_control",
    )
    take(
        5,
        lambda r: not answerable(r) and full_pass(r) and _is_refusal(r["predicted"]),
        "correct_refusal_control",
    )
    take(
        3,
        lambda r: (
            full_pass(r)
            and a19.review_route(r["question"], r["predicted"]) == "explicit_negative_answer"
        ),
        "explicit_no_control",
    )
    take(
        3,
        lambda r: (
            full_pass(r) and a19.review_route(r["question"], r["predicted"]) == "hypothetical"
        ),
        "preference_control",
    )
    assert len(selected) == 40
    unaccepted = [
        row
        for row in rows
        if row["answer_diagnostics"]["premise_guard"]["decision"] != "ABSTAIN"
        and any(
            (record.get("value") or {}).get("decision") == "ABSTAIN"
            for record in row["answer_diagnostics"]["premise_guard"]["rounds"]
        )
    ]
    n_passes = sum(row[key] for row in rows for key in a19.paired.JUDGE_KEYS)
    analysis = {
        "source_sha256": {
            str(source_path): a19.sha(source_path),
            str(official_path): a19.sha(official_path),
        },
        "a19_summary": payload["summary"],
        "n_questions": len(rows),
        "judge_dimension_passes": n_passes,
        "judge_dimension_total": len(rows) * 3,
        "net_passes_needed": {
            str(target): math.ceil(target / 100 * len(rows) * 3 - n_passes) for target in (82, 82.3)
        },
        "judge_patterns": dict(
            Counter("".join(str(row[k]) for k in a19.paired.JUDGE_KEYS) for row in rows)
        ),
        "groups": {
            name: {
                "n": len(group),
                "refusals": sum(_is_refusal(row["predicted"]) for row in group),
                "judge": {
                    key: sum(row[key] for row in group) / len(group)
                    for key in a19.paired.JUDGE_KEYS
                },
            }
            for name, group in (
                ("answerable", [r for r in rows if answerable(r)]),
                ("empty_reference", [r for r in rows if not answerable(r)]),
            )
        },
        "answerable_complete_loss_vs_official": sum(
            answerable(row)
            and not row["judge_complete"]
            and official[row["question_id"]]["judge_complete"]
            for row in rows
        ),
        "unaccepted_a19_abstain_proposals": {
            "questions": len(unaccepted),
            "answerable": sum(answerable(row) for row in unaccepted),
            "empty_reference": sum(not answerable(row) for row in unaccepted),
            "conclusion": (
                "Do not blindly accept old rejected proposals; most have nonempty references."
            ),
        },
        "selection_scope": (
            "Development diagnostics, deliberately uses historical failures and controls."
        ),
        "generation_inputs": (
            "Only question, A19/A18 answers and same-conversation original records."
        ),
        "selection_groups": dict(Counter(value["group"] for value in selected.values())),
        "selection": [
            {
                "question_id": row["question_id"],
                **selected[row["question_id"]],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "a19_answer": row["predicted"],
                "a19_f1": row["f1"],
                "a19_judge": {key: row[key] for key in a19.paired.JUDGE_KEYS},
            }
            for row in rows
            if row["question_id"] in selected
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (
        ("judge_design_analysis.json", analysis),
        ("diagnostic40_ids.json", list(selected)),
    ):
        path = output / name
        if path.exists() and a19.read(path) != value:
            raise ValueError("Refusing to overwrite a different frozen analysis or selection")
        a19.atomic_write_json(path, value)
    print(
        json.dumps(
            {
                key: analysis[key]
                for key in (
                    "n_questions",
                    "judge_dimension_passes",
                    "net_passes_needed",
                    "selection_groups",
                    "answerable_complete_loss_vs_official",
                    "unaccepted_a19_abstain_proposals",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
