#!/usr/bin/env python3
"""Audit a completed paired run; bootstrap the conversation-macro estimand."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

BASELINE = "a3_raw_sessions_adjacent"
JUDGE_KEYS = ("judge_relevant", "judge_complete", "judge_accurate")


def macro_delta_interval(by_conversation: dict[str, list[float]], seed=20260910, samples=50000):
    """Resample whole conversations, giving every selected conversation equal weight."""
    values = np.asarray([mean(by_conversation[key]) for key in sorted(by_conversation)])
    rng = np.random.default_rng(seed)
    estimates = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return {"delta": float(values.mean()), "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "clusters": len(values), "samples": samples, "seed": seed,
            "method": "paired percentile bootstrap of equally weighted conversation mean deltas"}


def score(row):
    return float(row.get("f1") or 0) if row.get("answer_status") == "ok" else 0.0


def judge(row):
    return mean(float(row.get(k) or 0) for k in JUDGE_KEYS) if row.get("judge_status") == "ok" else 0.0


def analyze(directory: Path, candidate: str, baseline: str = BASELINE):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Do not interpret partial runs as complete benchmark results")
    if candidate == baseline:
        raise ValueError("Candidate and baseline must differ")
    names = (baseline, candidate)
    artifacts = {n: json.loads((directory / f"{n}_results.json").read_text()) for n in names}
    indexed = {}
    for name, artifact in artifacts.items():
        if artifact["gateway_configuration"] != manifest["identity"]:
            raise ValueError("Artifact/manifest identity mismatch")
        rows = artifact["results"]
        indexed[name] = {r["question_id"]: r for r in rows}
        if len(indexed[name]) != len(rows) or len(rows) != artifact["summary"]["n_questions"]:
            raise ValueError("Incomplete or duplicate result rows")
    if indexed[baseline].keys() != indexed[candidate].keys():
        raise ValueError("Question sets differ")
    by_conversation, by_category = defaultdict(list), defaultdict(list)
    deltas = []
    source_pairs = 0
    identical_reader_sources = 0
    for qid, left in indexed[baseline].items():
        right = indexed[candidate][qid]
        for field in ("question", "sample_id", "category", "ground_truth"):
            if left[field] != right[field]:
                raise ValueError(f"Question identity mismatch: {field}")
        if left.get("answer_status") == right.get("answer_status") == "ok":
            for field in ("full_a3_evidence_sha256", "shared_memory_sha256"):
                if left["answer_diagnostics"][field] != right["answer_diagnostics"][field]:
                    raise ValueError(f"Unpaired sources: {qid}")
            source_pairs += 1
            ld, rd = left["answer_diagnostics"], right["answer_diagnostics"]
            if ld.get("reader_evidence_sha256", ld["full_a3_evidence_sha256"]) == rd.get("reader_evidence_sha256", rd["full_a3_evidence_sha256"]):
                identical_reader_sources += 1
            if "base_a3_session_ids" in rd and not set(rd["base_a3_session_ids"]) <= set(rd["raw_session_ids"]):
                raise ValueError("Candidate dropped protected A3 source sessions")
        delta = score(right) - score(left)
        deltas.append(delta)
        by_conversation[left["sample_id"]].append(delta)
        by_category[left["category_name"]].append((left, right))
    costs = {n: defaultdict(lambda: defaultdict(int)) for n in names}
    for path in directory.glob("execution_usage_*.json"):
        for phase in json.loads(path.read_text())["phases"]:
            name = phase.get("variant")
            if name in costs:
                for model, usage in phase["usage"]["by_model"].items():
                    for key, value in usage.items():
                        costs[name][model][key] += value
    stats = {}
    for name in names:
        rows = list(indexed[name].values())
        elapsed = [r.get("answer_diagnostics", {}).get("answer_elapsed_seconds") for r in rows]
        elapsed = [v for v in elapsed if v is not None]
        stats[name] = {
            "summary": artifacts[name]["summary"],
            "answer_failures": sum(r.get("answer_status") != "ok" for r in rows),
            "judge_failures": sum(r.get("judge_status") != "ok" for r in rows) if manifest["identity"]["run_judge"] else None,
            "invalid_citation_count": sum(r.get("answer_diagnostics", {}).get("invalid_citation_count", 0) for r in rows),
            "verifier_errors": sum(r.get("answer_diagnostics", {}).get("verifier_status") == "error" for r in rows),
            "shared_baseline_results": sum(bool(r.get("shared_baseline_result")) for r in rows),
            "cost_by_model": {m: dict(v) for m, v in costs[name].items()},
            "reader_latency_seconds": {"mean": mean(elapsed), "p50": float(np.median(elapsed)),
                                       "p95": float(np.quantile(elapsed, 0.95))} if elapsed else None,
        }
    report = {
        "schema_version": 1,
        "run_mode": manifest["identity"]["run_mode"],
        "manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
        "n_pairs": len(deltas), "matched_source_pairs": source_pairs,
        "identical_reader_evidence_pairs": identical_reader_sources,
        "metrics_scale": "fractions; multiply by 100 for percent/percentage points",
        "baseline": baseline, "candidate": candidate,
        "conversation_macro_f1": macro_delta_interval(by_conversation),
        "question_micro_f1_delta": mean(deltas),
        "question_win_tie_loss": {"wins": sum(d > 1e-12 for d in deltas),
                                  "ties": sum(abs(d) <= 1e-12 for d in deltas),
                                  "losses": sum(d < -1e-12 for d in deltas)},
        "by_category": {name: {"n": len(pairs), "baseline_f1": mean(score(a) for a, b in pairs),
                                "candidate_f1": mean(score(b) for a, b in pairs),
                                "f1_delta": mean(score(b) - score(a) for a, b in pairs),
                                "judge_delta": mean(judge(b) - judge(a) for a, b in pairs) if manifest["identity"]["run_judge"] else None}
                        for name, pairs in sorted(by_category.items())},
        "by_conversation_delta": {name: mean(values) for name, values in sorted(by_conversation.items())},
        "variants": stats,
        "limitations": [
            "Only ten conversation clusters in LoCoMo; bootstrap intervals do not measure between-run/model randomness.",
            "Reader replay uses A3-compatible historical navigation; it is not a fresh end-to-end A3 result.",
            "Tracked chat tokens exclude embeddings, failed requests without usage, and launcher probes. Automatic refusal checks can avoid Judge API calls.",
            "For gated policies, untargeted A3 outcomes are shared exactly. Candidate physical calls exclude this reuse; they are not a standalone deployment cost estimate.",
        ],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", default=BASELINE)
    args = parser.parse_args()
    report = analyze(args.directory, args.candidate, baseline=args.baseline)
    filename = "paired_audit.json" if args.baseline == BASELINE else f"paired_audit_vs_{args.baseline}.json"
    path = args.directory / filename
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("n_pairs", "matched_source_pairs", "conversation_macro_f1", "question_win_tie_loss", "by_category")}, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
