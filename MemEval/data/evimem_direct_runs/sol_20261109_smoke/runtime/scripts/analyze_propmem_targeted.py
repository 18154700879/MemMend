#!/usr/bin/env python3
"""Audit routed-domain gains, exact A3 reuse, protected domains and allocated cost."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean

import numpy as np

from analyze_propmem_paired import macro_delta_interval, score
from run_propmem_paired_benchmark import summarize

BASELINE = "a3_raw_sessions_adjacent"
ANSWER_FIELDS = ("predicted", "f1", "answer_status", "judge_status", "judge_relevant", "judge_complete", "judge_accurate")


def cluster_micro_interval(groups, seed=20260910, samples=50000):
    """Keep the question-micro estimand while resampling whole conversations."""
    groups = [groups[k] for k in sorted(groups)]
    sums = np.asarray([sum(g) for g in groups])
    counts = np.asarray([len(g) for g in groups])
    draws = np.random.default_rng(seed).integers(0, len(groups), size=(samples, len(groups)))
    denominators = counts[draws].sum(axis=1)
    valid = denominators > 0
    estimates = sums[draws].sum(axis=1)[valid] / denominators[valid]
    return {"delta": float(sums.sum() / counts.sum()),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "method": "conversation-cluster bootstrap of question-micro delta", "samples": samples}


def analyze(directory: Path, protocol_path: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Wait until the whole run is complete")
    module_path = directory / "runtime_code/src/agents_memory/propmem_targeted.py"
    if hashlib.sha256(module_path.read_bytes()).hexdigest() != manifest["identity"]["code_sha256"]["src/agents_memory/propmem_targeted.py"]:
        raise ValueError("Frozen routing source hash mismatch")
    spec = importlib.util.spec_from_file_location("frozen_targeted_policy", module_path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    indexed = {}
    for name in manifest["identity"]["variants"]:
        payload = json.loads((directory / f"{name}_results.json").read_text())
        if payload["gateway_configuration"] != manifest["identity"]:
            raise ValueError("Mixed run identities")
        indexed[name] = {row["question_id"]: row for row in payload["results"]}
        if len(indexed[name]) != len(payload["results"]) or len(indexed[name]) != payload["summary"]["n_questions"]:
            raise ValueError("Duplicate or missing questions")
    base = indexed[BASELINE]
    for rows in indexed.values():
        if rows.keys() != base.keys():
            raise ValueError("Question sets differ")
    expected = [{k: r[k] for k in ("question_id", "sample_id", "category")} for r in base.values()]
    derived = {}
    compositions = getattr(policy, "BRANCH_COMPOSITIONS", ((policy.A11_NAME, policy.A9_NAME, policy.A10_NAME),))
    for combined, inference, lists in compositions:
        if combined not in indexed and inference in indexed and lists in indexed:
            derived[combined] = "compose_disjoint_branches"
            indexed[combined] = {}
            for qid, baseline in base.items():
                route = policy.effective_route(baseline["question"], combined, baseline.get("predicted"))
                chosen = inference if route == "inference" else lists if route == "list" else BASELINE
                row = copy.deepcopy(indexed[chosen][qid])
                row["composed_from_variant"] = chosen
                row["shared_baseline_result"] = route is None
                row["answer_diagnostics"] = {**row.get("answer_diagnostics", {}), "targeted_route": route or "a3"}
                indexed[combined][qid] = row
        elif combined in indexed:
            for component in (inference, lists):
                if component in indexed:
                    continue
                derived[component] = "prespecified_branch_drop_ablation"
                indexed[component] = {}
                for qid, baseline in base.items():
                    route = policy.effective_route(baseline["question"], component, baseline.get("predicted"))
                    origin = combined if route is not None else BASELINE
                    row = copy.deepcopy(indexed[origin][qid])
                    row["composed_from_variant"] = origin
                    row["shared_baseline_result"] = route is None
                    row["answer_diagnostics"] = {**row.get("answer_diagnostics", {}), "targeted_route": route or "a3"}
                    indexed[component][qid] = row
    usages = defaultdict(lambda: defaultdict(Counter))
    for path in (directory / "reader_traces").glob("*.json.gz"):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        meta = trace["metadata"]
        key = meta.get("question_id") or (meta["sample_id"], meta["question_sha256"])
        usage = trace["response"].get("usage") or {}
        usages[meta["variant"]][key].update({"calls": 1, **{k: usage.get(k, 0) or 0 for k in ("prompt_tokens", "completion_tokens", "total_tokens")}})
    summaries = {name: summarize(list(rows.values()), expected) for name, rows in indexed.items()}
    def reader_usage(variant, row):
        # Older subset traces contain only text hashes; full runs use occurrence
        # IDs so repeated question text cannot be charged to each occurrence twice.
        key = row["question_id"]
        if key not in usages[variant]:
            key = (row["sample_id"], hashlib.sha256(row["question"].encode()).hexdigest())
        return usages[variant][key]
    protocol = json.loads(protocol_path.read_text())
    gate = protocol["development_gate"]
    reports = {}
    for name, rows in indexed.items():
        if name == BASELINE:
            continue
        deltas = defaultdict(list)
        category_pairs = defaultdict(lambda: defaultdict(list))
        route_counts, costs = Counter(), Counter()
        identical_sources, added_sessions = 0, []
        allocated_latencies = []
        for qid, row in rows.items():
            left = base[qid]
            for field in ("question", "sample_id", "category", "ground_truth"):
                if row[field] != left[field]:
                    raise ValueError(f"Question identity mismatch: {qid}")
            route = policy.effective_route(left["question"], name, left.get("predicted"))
            route_counts[route or "a3"] += 1
            if route is None:
                if any(row.get(k) != left.get(k) for k in ANSWER_FIELDS):
                    raise ValueError("An untargeted outcome changed")
            if row.get("answer_status") == left.get("answer_status") == "ok":
                rd, ld = row["answer_diagnostics"], left["answer_diagnostics"]
                for field in ("shared_memory_sha256", "full_a3_evidence_sha256"):
                    if rd[field] != ld[field]:
                        raise ValueError("Different A3 memory or starting evidence")
                if not set(ld["raw_session_ids"]) <= set(rd["raw_session_ids"]):
                    raise ValueError("An A3 source was removed")
                identical_sources += rd["reader_evidence_sha256"] == ld["reader_evidence_sha256"]
                added_sessions.append(len(rd.get("added_session_ids", [])))
            deltas[left["sample_id"]].append(score(row) - score(left))
            category_pairs[str(left["category"])][left["sample_id"]].append(score(row) - score(left))
            latency = 0.0
            # Anchored inference, unlike A9/A11, also consumes the A3 first pass.
            needs_baseline = getattr(policy, "requires_baseline_pass", lambda _name, r: r != "inference")
            if needs_baseline(name, route):
                costs.update(reader_usage(BASELINE, left))
                latency += left.get("answer_diagnostics", {}).get("answer_elapsed_seconds", 0.0)
            prerequisites = getattr(policy, "prerequisite_reader_variants", lambda _name, _route: ())
            for dependency in prerequisites(name, route):
                if dependency not in indexed:
                    raise ValueError(f"Missing required Reader stage: {dependency}")
                costs.update(reader_usage(dependency, left))
                latency += indexed[dependency][qid].get("answer_diagnostics", {}).get("answer_elapsed_seconds", 0.0)
            if route is not None:
                origin = row.get("composed_from_variant", name)
                costs.update(reader_usage(origin, left))
                latency += row.get("answer_diagnostics", {}).get("answer_elapsed_seconds", 0.0)
            allocated_latencies.append(latency)
        summary = summaries[name]
        category_deltas = {cat: summary["by_category"][cat]["f1"] - summaries[BASELINE]["by_category"][cat]["f1"] for cat in summary["by_category"]}
        weak = [category_deltas[c] for c in ("1", "3")]
        protected = [category_deltas[c] for c in ("2", "4", "5")]
        macro = macro_delta_interval(deltas)
        judge_delta = summary["failure_zero_judge_mean"] - summaries[BASELINE]["failure_zero_judge_mean"]
        failures = summary["n_questions"] - summary["n_answered"] + summary["n_questions"] - summary["n_judged"]
        internal_fallbacks = sum(
            int(r.get("answer_diagnostics", {}).get("anchored_status") == "reader_error_fallback")
            + r.get("answer_diagnostics", {}).get("upstream_reader_fallbacks", 0)
            for r in rows.values())
        failures += internal_fallbacks
        checks = {
            "weak_mean": mean(weak) + 1e-12 >= gate["minimum_weak_category_mean_f1_delta"],
            "one_weak_improves": max(weak) + 1e-12 >= gate["minimum_best_weak_category_f1_delta"],
            "neither_weak_regresses": min(weak) + 1e-12 >= gate["minimum_each_weak_category_f1_delta"],
            "protected_domains": min(protected) + 1e-12 >= gate["minimum_each_protected_category_f1_delta"],
            "overall": macro["delta"] + 1e-12 >= gate["minimum_overall_conversation_macro_f1_delta"],
            "judge": judge_delta + 1e-12 >= gate["minimum_judge_mean_delta"],
            "failures": failures <= gate["maximum_answer_or_judge_failures"],
        }
        reports[name] = {
            "summary": summary, "category_f1_deltas": category_deltas,
            "category_f1_uncertainty": {c: cluster_micro_interval(groups) for c, groups in category_pairs.items()},
            "weak_category_mean_delta": mean(weak), "judge_mean_delta": judge_delta,
            "conversation_macro_delta": macro, "route_counts": dict(route_counts),
            "identical_reader_evidence_pairs": identical_sources,
            "added_sessions_total": sum(added_sessions),
            "anchored_internal_reader_fallbacks": internal_fallbacks,
            "anchored_decisions": dict(Counter(r.get("answer_diagnostics", {}).get("anchored_decision") for r in rows.values() if r.get("answer_diagnostics", {}).get("anchored_decision") is not None)),
            "standalone_reader_usage_allocated": dict(costs),
            "standalone_answer_latency_allocated_seconds": {"mean": mean(allocated_latencies),
                "p50": float(np.median(allocated_latencies)), "p95": float(np.quantile(allocated_latencies, 0.95))},
            "derived_from_fixed_routes": derived.get(name),
            "development_gate_checks": checks, "passes_development_gate": all(checks.values()),
        }
    eligible = [name for name, report in reports.items() if report["passes_development_gate"]]
    eligible.sort(key=lambda name: (reports[name]["weak_category_mean_delta"], reports[name]["conversation_macro_delta"]["delta"]), reverse=True)
    score_first = None
    if protocol.get("selection_policy", {}).get("mode") == "score_first":
        reference = protocol["selection_policy"]["baseline"]
        if reference not in indexed:
            raise ValueError(f"Missing score-first baseline: {reference}")
        comparisons = {}
        for name in protocol["candidates"]:
            if name == reference or name not in indexed:
                raise ValueError(f"Invalid score-first candidate: {name}")
            groups = defaultdict(list)
            for qid, row in indexed[name].items():
                groups[row["sample_id"]].append(score(row) - score(indexed[reference][qid]))
            macro = macro_delta_interval(groups)
            comparisons[name] = {"conversation_macro_f1": macro,
                                 "higher_observed_f1": macro["delta"] > 0,
                                 "cost_used_for_selection": False}
        score_first = {"baseline": reference, "comparisons": comparisons,
                       "higher_f1_candidates": sorted(
                           [n for n, r in comparisons.items() if r["higher_observed_f1"]],
                           key=lambda n: comparisons[n]["conversation_macro_f1"]["delta"], reverse=True),
                       "note": "Rank complete runs by failure-zero total F1 against the named baseline. Report costs and uncertainty without using them as vetoes; a positive point estimate is not proof of stable improvement."}
    return {
        "status": "complete", "directory": str(directory), "n": len(base),
        "baseline_summary": summaries[BASELINE], "variants": reports,
        "gate_candidate_ranking": eligible,
        **({"score_first_selection": score_first} if score_first is not None else {}),
        "notes": ["Composition and branch-drop ablations use the fixed question route and A3 abstention guard, never correctness or domain labels.",
                  "Untouched predictions and Judge results are exactly shared; this isolates intervention effects but does not independently resample the A3 branch.",
                  "Allocated Reader usage uses actual per-question traces and the frozen policy's first-pass requirement. Anchored list and inference policies include A3 plus the review call. Judge and embeddings are excluded."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("data/a3_targeted_20260910/protocol.json"))
    args = parser.parse_args()
    report = analyze(args.directory, args.protocol)
    (args.directory / "targeted_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("A3 macro", report["baseline_summary"]["failure_zero_conversation_macro_f1"])
    for name, row in report["variants"].items():
        print(name, json.dumps({k: row[k] for k in ("category_f1_deltas", "weak_category_mean_delta", "judge_mean_delta", "conversation_macro_delta", "route_counts", "passes_development_gate")}, ensure_ascii=False))
    if "score_first_selection" in report:
        print("Score-first selection:", json.dumps(report["score_first_selection"]))
        print("Legacy gate diagnostics (not selection criteria):", report["gate_candidate_ranking"])
    else:
        print("Passing candidates:", report["gate_candidate_ranking"])


if __name__ == "__main__":
    main()
