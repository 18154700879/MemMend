#!/usr/bin/env python3
"""Compare matched MemEval result artifacts with paired uncertainty estimates."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

JUDGE_KEYS = ("judge_relevant", "judge_complete", "judge_accurate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260908)
    return parser.parse_args()


def load_artifact(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"Expected benchmark result artifact: {path}")
    return payload


def identity(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    config = payload.get("gateway_configuration") or {}
    return config.get("dataset_sha256"), config.get("selection_sha256")


def indexed_rows(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in payload["results"]:
        question_id = str(row.get("question_id", ""))
        if not question_id:
            raise ValueError("Result row is missing question_id")
        if question_id in rows:
            raise ValueError(f"Duplicate question_id: {question_id}")
        rows[question_id] = row
    return rows


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_bootstrap(
    deltas: list[float], samples: int, rng: random.Random
) -> list[float]:
    return [
        sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(samples)
    ]


def cluster_bootstrap(
    deltas_by_cluster: dict[str, list[float]], samples: int, rng: random.Random
) -> list[float]:
    clusters = list(deltas_by_cluster)
    estimates = []
    for _ in range(samples):
        chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        values = [value for cluster in chosen for value in deltas_by_cluster[cluster]]
        estimates.append(sum(values) / len(values))
    return estimates


def exact_mcnemar_p(baseline_only: int, candidate_only: int) -> float:
    discordant = baseline_only + candidate_only
    if discordant == 0:
        return 1.0
    tail = min(baseline_only, candidate_only)
    probability = sum(math.comb(discordant, k) for k in range(tail + 1)) / (2**discordant)
    return min(1.0, 2 * probability)


def metric_report(
    name: str,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    getter,
    samples: int,
    rng: random.Random,
) -> dict[str, Any]:
    common = []
    for baseline, candidate in pairs:
        left = getter(baseline)
        right = getter(candidate)
        if left is not None and right is not None:
            common.append((baseline, float(left), float(right)))
    if not common:
        return {"metric": name, "n_common": 0}
    deltas = [right - left for _row, left, right in common]
    bootstrap = paired_bootstrap(deltas, samples, rng)
    by_cluster = defaultdict(list)
    for row, left, right in common:
        by_cluster[str(row.get("sample_id", "unknown"))].append(right - left)
    clustered = cluster_bootstrap(by_cluster, samples, rng)
    report = {
        "metric": name,
        "n_common": len(common),
        "baseline_mean": sum(left for _row, left, _right in common) / len(common),
        "candidate_mean": sum(right for _row, _left, right in common) / len(common),
        "delta": sum(deltas) / len(deltas),
        "wins": sum(delta > 0 for delta in deltas),
        "ties": sum(delta == 0 for delta in deltas),
        "losses": sum(delta < 0 for delta in deltas),
        "paired_bootstrap_95_ci": [
            percentile(bootstrap, 0.025),
            percentile(bootstrap, 0.975),
        ],
        "conversation_cluster_bootstrap_95_ci": [
            percentile(clustered, 0.025),
            percentile(clustered, 0.975),
        ],
    }
    if name in JUDGE_KEYS:
        baseline_only = sum(left == 1 and right == 0 for _row, left, right in common)
        candidate_only = sum(left == 0 and right == 1 for _row, left, right in common)
        report["discordant"] = {
            "baseline_only": baseline_only,
            "candidate_only": candidate_only,
        }
        report["mcnemar_exact_p"] = exact_mcnemar_p(
            baseline_only, candidate_only
        )
    return report


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")
    baseline = load_artifact(args.baseline)
    candidate = load_artifact(args.candidate)
    if identity(baseline) != identity(candidate):
        raise ValueError("Dataset or selection hashes do not match")
    baseline_rows = indexed_rows(baseline)
    candidate_rows = indexed_rows(candidate)
    if baseline_rows.keys() != candidate_rows.keys():
        raise ValueError("Question ID sets do not match")
    pairs = [(baseline_rows[key], candidate_rows[key]) for key in sorted(baseline_rows)]
    rng = random.Random(args.seed)
    reports = [
        metric_report("f1", pairs, lambda row: row.get("f1"), args.bootstrap_samples, rng)
    ]
    reports.extend(
        metric_report(
            key,
            pairs,
            lambda row, key=key: (
                row.get(key) if row.get("judge_status") == "ok" else None
            ),
            args.bootstrap_samples,
            rng,
        )
        for key in JUDGE_KEYS
    )
    print(
        json.dumps(
            {
                "baseline": str(args.baseline),
                "candidate": str(args.candidate),
                "identity": {
                    "dataset_sha256": identity(baseline)[0],
                    "selection_sha256": identity(baseline)[1],
                },
                "n_questions": len(pairs),
                "metrics": reports,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
