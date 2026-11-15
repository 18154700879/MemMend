#!/usr/bin/env python3
"""Read saved external-baseline cases, scores and costs; never call model APIs.

Missing work is not assigned zero. Paired comparisons use the intersection of
completed score bindings and resample whole conversations. Historical EviMem
and frozen PropMem ingestion remain explicitly separate recorded protocols.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents_memory.checkpoint import atomic_write_json, content_hash  # noqa: E402

ARMS = ("native", "source_reader", "source_evimem", "source_ungated")
JUDGE = ("judge_accuracy", "judge_relevance", "judge_completeness")
METRICS = ("f1", *JUDGE, "judge_mean")
CONTRASTS = (
    ("source_reader", "source_evimem"),
    ("source_reader", "source_ungated"),
    ("source_ungated", "source_evimem"),
    ("native", "source_reader"),
    ("native", "source_evimem"),
)
DEFAULT_AUDIT = ROOT / "experiments/external_baselines_reuse_audit_20261114.json"
COUNT_KEYS = ("input_tokens", "output_tokens", "reasoning_tokens")


def read_json(path, *, sealed=False):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    digest = value.pop("record_sha256", None)
    if (sealed or digest is not None) and digest != content_hash(value):
        raise ValueError("Record integrity check failed")
    return value


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_metrics(score, protocol):
    values = score.get("metrics") if isinstance(score, dict) else None
    if not isinstance(values, dict):
        raise ValueError("Score must contain score_answer's metrics object")
    f1 = values.get("f1")
    if type(f1) not in (int, float) or not math.isfinite(f1) or not 0 <= f1 <= 1:
        raise ValueError("F1 must be a finite fraction in [0,1]")
    if any(type(values.get(key)) is not int or values[key] not in (0, 1) for key in JUDGE):
        raise ValueError("Three Judge dimensions must be binary integers")
    declared = score.get("protocol", {})
    if not isinstance(declared, dict):
        raise ValueError("Malformed scoring protocol")
    frozen = protocol.get("transport", protocol)
    required = {"judge_model": frozen.get("judge_model", "gpt-5.2"),
                "reasoning_effort": "none", "max_output_tokens": 512,
                "benchmark": "locomo"}
    if any(key in declared and declared[key] != expected for key, expected in required.items()):
        raise ValueError("Score protocol differs from the frozen LoCoMo Judge")
    return {"f1": float(f1), **{key: values[key] for key in JUDGE},
            "judge_mean": mean(values[key] for key in JUDGE)}


def summarize_metrics(rows):
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["conversation_id"]].append(row["metrics"])
    result = {}
    for key in METRICS:
        value = None
        if groups:
            value = (mean(mean(v[key] for v in group) for group in groups.values())
                     if key == "f1" else mean(row["metrics"][key] for row in rows.values()))
        result[key] = {
            "value_percent": None if value is None else 100 * value,
            "n_questions": len(rows), "n_conversations": len(groups),
            "estimand": "equal conversation means" if key == "f1" else "question mean",
        }
    return result


def paired_metrics(left, right, *, draws=50000, seed=20261114):
    """Candidate (right) minus baseline (left), using paired whole conversations."""
    if type(draws) is not int or not 1 <= draws <= 1_000_000:
        raise ValueError("Bootstrap draws must be between 1 and 1,000,000")
    ids = sorted(left.keys() & right.keys())
    groups = defaultdict(list)
    for case_id in ids:
        a, b = left[case_id], right[case_id]
        if a["conversation_id"] != b["conversation_id"]:
            raise ValueError("Paired conversation identity mismatch")
        groups[a["conversation_id"]].append(
            [b["metrics"][key] - a["metrics"][key] for key in METRICS])
    ordered = [groups[key] for key in sorted(groups)]
    sums = np.asarray([np.sum(values, axis=0) for values in ordered])
    counts = np.asarray([len(values) for values in ordered])
    samples = (np.random.default_rng(seed).integers(0, len(groups), (draws, len(groups)))
               if len(groups) >= 2 else None)
    metrics = {}
    for index, key in enumerate(METRICS):
        point, interval = None, None
        values = [row[index] for group in ordered for row in group]
        if ordered:
            means = sums[:, index] / counts
            point = float(means.mean() if key == "f1" else sums[:, index].sum() / counts.sum())
            if samples is not None:
                boot = (means[samples].mean(axis=1) if key == "f1"
                        else sums[:, index][samples].sum(axis=1) / counts[samples].sum(axis=1))
                interval = (100 * np.quantile(boot, [0.025, 0.975])).tolist()
        metrics[key] = {
            "delta_pp": None if point is None else 100 * point, "ci95_pp": interval,
            "wins": sum(v > 1e-12 for v in values),
            "ties": sum(abs(v) <= 1e-12 for v in values),
            "losses": sum(v < -1e-12 for v in values),
        }
    return {"n_pairs": len(ids), "n_conversations": len(groups), "metrics": metrics,
            "case_ids_sha256": content_hash(ids),
            "baseline_only": sorted(left.keys() - right.keys()),
            "candidate_only": sorted(right.keys() - left.keys()),
            "direction": "candidate minus baseline",
            "bootstrap": {"draws": draws, "seed": seed, "unit": "paired whole conversation",
                          "status": "available" if samples is not None
                          else "insufficient_conversations",
                          "scope": "sampling of these conversations; no model rerun variance"}}


def _load_cases(run, protocol):
    cases, identities = {}, {}
    declared = protocol.get("case_manifest")
    if declared is not None and not isinstance(declared, list):
        raise ValueError("case_manifest must be a list of case identities")
    for row in declared or []:
        case_id = row["case_id"]
        if case_id in identities:
            raise ValueError("Duplicate declared case ID")
        identities[case_id] = {key: row[key] for key in ("conversation_id", "question")
                               if key in row}
    for path in sorted((run / "cases").glob("*/*.json")):
        row = read_json(path)
        if row.get("system") != path.parent.name or row.get("case_id") != path.stem:
            raise ValueError("Case path/system/case_id identity mismatch")
        case_id = row["case_id"]
        if declared is not None and case_id not in identities:
            raise ValueError("Case is outside the declared cohort")
        identity = {key: row[key] for key in ("conversation_id", "question")}
        if any(identity[key] != value for key, value in identities.get(case_id, {}).items()):
            raise ValueError("Case conversation/question identity mismatch")
        identities[case_id] = identity
        if not isinstance(row.get("answers"), dict):
            raise ValueError("Case answers must be an arm mapping")
        cases[(row["system"], case_id)] = row
    systems = protocol.get("systems", sorted({key[0] for key in cases}))
    arms = protocol.get("arms", list(ARMS))
    if (not isinstance(systems, list) or not isinstance(arms, list)
            or any(not isinstance(v, str) for v in systems + arms)
            or len(set(systems)) != len(systems) or len(set(arms)) != len(arms)):
        raise ValueError("Systems and arms must be unique string lists")
    if any(system not in systems for system, _ in cases):
        raise ValueError("Case system is outside the declared protocol")
    if any(set(row["answers"]) - set(arms) for row in cases.values()):
        raise ValueError("Case arm is outside the declared protocol")
    return cases, identities, systems, arms, declared is not None


def _load_scores(run, protocol, cases, arms):
    bound, audit, provenance = {}, Counter(), Counter()
    path = run / "scores.jsonl"
    if path.exists():
        lines = path.read_text().splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"Malformed score JSONL row {index + 1}") from None
            audit["score_rows"] += 1
            if (not isinstance(row.get("answer"), str)
                    or row.get("answer_sha256") != content_hash(row["answer"])):
                raise ValueError("Score answer hash integrity mismatch")
            key = (row["system"], row["case_id"], row["arm"])
            case = cases.get(key[:2])
            if case is None or row["arm"] not in arms:
                audit["orphan_score_rows_excluded"] += 1
                continue
            if row.get("conversation_id", case["conversation_id"]) != case["conversation_id"]:
                raise ValueError("Score conversation identity mismatch")
            current = case["answers"].get(row["arm"], {})
            if current.get("answer") != row["answer"]:
                audit["stale_score_rows_excluded"] += 1
                continue
            value = {"conversation_id": case["conversation_id"],
                     "metrics": score_metrics(row.get("score"), protocol)}
            if key in bound:
                if bound[key] != value:
                    raise ValueError("Conflicting duplicate score bindings")
                audit["identical_duplicate_rows_deduplicated"] += 1
                continue
            bound[key] = value
            source = row.get("provenance", {})
            kind = source.get("kind", "unspecified") if isinstance(source, dict) else "unspecified"
            provenance[kind] += 1
            if not row["score"].get("protocol"):
                audit["scores_missing_protocol_metadata"] += 1
    # Inline scores are accepted only when explicitly attached to the current
    # answer. If both exports are present they must agree on every metric.
    for (system, case_id), case in cases.items():
        for arm, answer in case["answers"].items():
            inline = answer.get("scores")
            if inline is None:
                continue
            if not isinstance(answer.get("answer"), str):
                raise ValueError("Inline score has no completed answer")
            key = system, case_id, arm
            value = {"conversation_id": case["conversation_id"],
                     "metrics": score_metrics(inline, protocol)}
            if key in bound and value != bound[key]:
                raise ValueError("Inline score conflicts with authoritative score export")
            if key not in bound:
                bound[key] = value
                audit["inline_score_bindings"] += 1
    return bound, dict(audit), dict(provenance)


def _totals(rows):
    def tokens(row, key):
        value = (row.get("usage") or {}).get(key)
        return value if type(value) is int and value >= 0 else None

    return {"calls": len(rows),
            "complete": sum(row["status"] == "complete" for row in rows),
            "errors": sum(row["status"] == "error" for row in rows),
            "in_flight": sum(row["status"] == "in_flight" for row in rows),
            **{key: sum(tokens(row, key) or 0 for row in rows) for key in COUNT_KEYS},
            "usage_complete": all(all(tokens(row, key) is not None for key in COUNT_KEYS)
                                  for row in rows),
            "calls_with_unknown_usage": sum(any(tokens(row, key) is None for key in COUNT_KEYS)
                                            for row in rows),
            "elapsed_seconds": sum(row.get("elapsed_seconds", row.get(
                "source_elapsed_seconds", 0.0)) for row in rows),
            "global_pacing_seconds": sum(row.get("global_pacing_seconds", row.get(
                "source_global_pacing_seconds", 0.0)) for row in rows)}


def transport_costs(directory):
    """Read signed transport records once; creating an analysis never makes a client."""
    directory = Path(directory)
    manifest_path = directory / "transport_manifest.json"
    if not manifest_path.exists():
        return {"status": "unavailable", "directory": str(directory),
                "reason": "No transport manifest; absent costs are not zero"}
    manifest = read_json(manifest_path, sealed=True)
    records = {kind: [read_json(path, sealed=True) for path in sorted(
        (directory / f"{kind}_traces").glob("*.json"))] for kind in ("physical", "logical")}
    current = {}

    def invalidated(row):
        meta = row["metadata"]
        scope = {key: meta[key] for key in ("system", "conversation_id")}
        slot = directory / "requests" / content_hash(scope) / content_hash(meta["request_id"])
        if slot not in current:
            current[slot] = read_json(slot / "state.json", sealed=True)["generation"]
        return row["generation"] < current[slot]

    def summarize(physical, logical):
        unique = {row["logical_key"]: row for row in logical if row["status"] == "complete"}
        return {"physical": _totals(physical), "logical_invocations": _totals(logical),
                "logical_unique_successes": _totals([r for r in unique.values()
                                                      if not invalidated(r)]),
                "logical_invalidated_successes": _totals([r for r in unique.values()
                                                           if invalidated(r)]),
                "cache_hits": sum(row.get("cache_hit", False) for row in logical)}

    physical, logical = records["physical"], records["logical"]
    dimensions = {
        "by_system": lambda row: row["metadata"]["system"],
        "by_model": lambda row: row["model"],
        "by_phase": lambda row: (
            "judge" if row["model"] == "gpt-5.2" else
            "ingestion" if "ingest" in row["metadata"]["stage"].lower()
            or "/build" in row["metadata"]["stage"].lower() else "reader_and_retrieval"),
    }
    output = {"status": "available", "directory": str(directory),
              "manifest_sha256": file_sha(manifest_path), "protocol": manifest["protocol"],
              **summarize(physical, logical)}
    for name, extract in dimensions.items():
        grouped = defaultdict(lambda: {"physical": [], "logical": []})
        for kind, rows in records.items():
            for row in rows:
                grouped[extract(row)][kind].append(row)
        output[name] = {key: summarize(**value) for key, value in sorted(grouped.items())}
    output["scope"] = (
        "Physical costs include errors and invalidated generations. Unknown tokens are lower "
        "bounds. Logical invocations include cache replays; logical unique successes exclude "
        "quarantined generations. Shared Judge work is charged once, not once per score row. "
        "Per-arm usage objects are not summed as physical costs. Phase labels use stage names; "
        "transport traces retain exact attribution. Elapsed time is summed request time, "
        "not wall time.")
    return output


def recorded_reuse(path):
    path = Path(path)
    if not path.exists():
        return ({"status": "unavailable", "audit_path": str(path)},
                {"status": "unavailable", "audit_path": str(path)})
    audit = read_json(path)
    source = {"audit_path": str(path), "audit_sha256": file_sha(path),
              "audit_status": audit.get("status")}
    verification = audit.get("core_verification", {})
    old = verification.get("current_results", {}).get("summaries", {}).get("NO_VAR_DIRECT")
    historical = {**source, "status": "unavailable" if old is None else "recorded_reference",
                  "arm": "NO_VAR_DIRECT", "label": "Recorded original EviMem; distinct protocol",
                  "included_in_matched_contrasts": False,
                  "scope": "Original upstream retrieval/SC/PG and review-pool access. This is "
                           "an audited saved result, not a new external-system replication.",
                  "run_identity_sha256": verification.get("run_identity_sha256")}
    if old is not None:
        historical.update(n_questions=old["n"],
                          n_conversations=verification["raw_cohort"]["groups"],
                          metrics_percent={"f1": 100 * old["conversation_macro_f1"],
                                           "judge_mean": 100 * old["question_mean_judge"]},
                          revision_calls=old.get("revision_calls"))
    frozen = audit.get("propmem_frozen_memory", {})
    usage = frozen.get("extraction_usage", {})
    ingestion = {**source, "status": "recorded_cache_cost" if usage else "unavailable",
                 "protocol": "Frozen GPT-4.1-mini extraction; new Sol Reader evaluated separately",
                 "response_models": frozen.get("extraction_models", {}),
                 "extraction_cached_calls": frozen.get("extraction_cache_count"),
                 "input_tokens": usage.get("prompt_tokens"),
                 "output_tokens": usage.get("completion_tokens"),
                 "total_tokens": usage.get("total_tokens"),
                 "new_ingestion_calls_for_reuse": 0,
                 "historical_physical_attempts": None,
                 "extraction_cache_index_sha256": frozen.get("extraction_cache_index_sha256"),
                 "embedding_cache_inventory": [row for row in frozen.get("api_cache_samples", [])
                                               if row.get("kind") == "embeddings"],
                 "scope": "Whole frozen 10-conversation cohort. These are retained successful "
                          "cache costs, not a complete historical physical-attempt ledger. "
                          "Historical embedding token costs are not certified by this audit. "
                          "Do not add these costs to new transport calls or describe "
                          "ingestion as Sol."}
    return historical, ingestion


def analyze_run(run_dir, *, bootstrap_draws=50000, seed=20261114, transport_dir=None,
                reuse_audit_path=None):
    run = Path(run_dir).resolve()
    protocol = read_json(run / "protocol.json")
    cases, identities, systems, arms, declared = _load_cases(run, protocol)
    scores, audit, provenance = _load_scores(run, protocol, cases, arms)
    expected = set(identities)
    output = {}
    for system in systems:
        arm_rows, arm_output = {}, {}
        for arm in arms:
            generated = {case_id for (name, case_id), row in cases.items() if name == system
                         and isinstance(row["answers"].get(arm, {}).get("answer"), str)}
            values = {case_id: value for (name, case_id, label), value in scores.items()
                      if name == system and label == arm}
            arm_rows[arm] = values
            arm_output[arm] = {
                "expected_cases": len(expected), "generated_cases": len(generated),
                "scored_cases": len(values), "missing_generation": sorted(expected - generated),
                "missing_scores": sorted(expected - values.keys()),
                "generated_unscored": sorted(generated - values.keys()),
                "metrics": summarize_metrics(values),
                "available_cases_sha256": content_hash(sorted(values)),
            }
        common = (set.intersection(*(set(value) for value in arm_rows.values()))
                  if arm_rows else set())
        paired = {}
        for baseline, candidate in CONTRASTS:
            if baseline not in arms or candidate not in arms:
                continue
            name = candidate + "__minus__" + baseline
            sub_seed = int(content_hash([seed, system, name])[:16], 16)
            paired[name] = paired_metrics(arm_rows[baseline], arm_rows[candidate],
                                          draws=bootstrap_draws, seed=sub_seed)
            paired[name].update(expected_pairs=len(expected),
                                missing_pairs=sorted(expected - (
                                    arm_rows[baseline].keys() & arm_rows[candidate].keys())),
                                comparison_scope="identical expanded source evidence"
                                if baseline != "native" else
                                "native memory versus expanded original evidence and Reader; "
                                "includes a representation/Reader change")
        output[system] = {
            "arms": arm_output, "contrasts": paired, "common_scored_cases": len(common),
            "common_scored_case_ids_sha256": content_hash(sorted(common)),
            "common_cohort_metrics": {arm: summarize_metrics({cid: rows[cid] for cid in common})
                                      for arm, rows in arm_rows.items()},
        }
    historical, frozen_ingestion = recorded_reuse(reuse_audit_path or DEFAULT_AUDIT)
    complete = (declared and bool(expected) and bool(systems) and bool(arms)
                and all(row["scored_cases"] == len(expected)
                        for system in output.values() for row in system["arms"].values()))
    return {
        "schema_version": 1, "status": "complete" if complete else "incomplete",
        "run_dir": str(run), "protocol": protocol,
        "source_sha256": {"protocol.json": file_sha(run / "protocol.json"),
                          "scores.jsonl": file_sha(run / "scores.jsonl")
                          if (run / "scores.jsonl").exists() else None,
                          "analyzer": file_sha(Path(__file__))},
        "cohort": {"expected_cases_per_system": len(expected),
                   "expected_conversations": len({row["conversation_id"]
                                                  for row in identities.values()}),
                   "denominator_declared": declared,
                   "denominator_scope": "declared full cohort" if declared else
                   "observed case union only; unstarted cases cannot be counted"},
        "systems": output, "score_audit": audit, "score_provenance_counts": provenance,
        "costs": transport_costs(transport_dir or run / "transport"),
        "frozen_propmem_ingestion": frozen_ingestion, "historical_evimem_reference": historical,
        "definitions": {
            "f1": "evaluation.compute_f1 word-set F1; equal mean of conversation means",
            "judge_mean": "question mean of (accuracy + relevance + completeness) / 3",
            "scale": "metric values percent; deltas and intervals percentage points",
            "missing": "Missing generation or scoring remains missing, never zero",
            "available_cases": "Arm metrics use all its scored cases; paired contrasts use their "
                               "shared cases. Common-cohort metrics use all declared "
                               "arms' overlap.",
            "bootstrap": {"draws": bootstrap_draws, "seed": seed,
                          "method": "paired whole-conversation percentile; "
                                    "common draws for metrics",
                          "minimum_conversations": 2,
                          "caveat": "Exploratory with few conversation clusters; excludes "
                                    "between-run/model randomness and multiplicity adjustment"},
        },
    }


def _number(value, signed=False):
    return "—" if value is None else format(value, "+.2f" if signed else ".2f")


def markdown_report(report):
    lines = ["# External baselines: saved-run analysis", "",
             f"Status: **{report['status']}**. Declared cohort: "
             f"{report['cohort']['expected_cases_per_system']:,} questions per system, "
             f"{report['cohort']['expected_conversations']} conversations.", "",
             "F1 is conversation-macro. Judge averages three binary dimensions per question. "
             "Values are percentages; deltas and confidence limits are percentage points. "
             "Missing work is excluded and shown in the counts.", "",
             "| System | Arm | Generated / expected | Scored | F1 | Judge |",
             "|---|---|---:|---:|---:|---:|"]
    for system, data in report["systems"].items():
        for arm, row in data["arms"].items():
            metrics = row["metrics"]
            lines.append(f"| {system} | {arm} | {row['generated_cases']}/{row['expected_cases']} "
                         f"| {row['scored_cases']} | {_number(metrics['f1']['value_percent'])} "
                         f"| {_number(metrics['judge_mean']['value_percent'])} |")
    lines.extend(["", "Paired contrasts use only cases scored in both arms. With fewer than two "
                  "conversations, no bootstrap interval is estimated.", "",
                  "| System | Candidate minus baseline | Pairs / conversations | Δ F1 [95% CI] "
                  "| Δ Judge [95% CI] |", "|---|---|---:|---:|---:|"])
    for system, data in report["systems"].items():
        for contrast, row in data["contrasts"].items():
            cells = []
            for key in ("f1", "judge_mean"):
                value = row["metrics"][key]
                ci = value["ci95_pp"]
                cells.append(_number(value["delta_pp"], True) + (
                    f" [{_number(ci[0], True)}, {_number(ci[1], True)}]" if ci else " [—]"))
            lines.append(f"| {system} | {contrast.replace('__minus__', ' − ')} "
                         f"| {row['n_pairs']} / {row['n_conversations']} "
                         f"| {cells[0]} | {cells[1]} |")
    lines.extend(["", "Native-to-source comparisons also change the representation and Reader. "
                  "Source Reader versus source EviMem uses identical expanded evidence. "
                  "Bootstrap intervals describe conversation sampling, "
                  "not independent model reruns.", ""])
    costs = report["costs"]
    if costs["status"] == "available":
        physical = costs["physical"]
        lines.extend([
            f"New physical attempts: **{physical['calls']:,}**; completed "
            f"{physical['complete']:,}, errors {physical['errors']:,}, in flight "
            f"{physical['in_flight']:,}. Known input/output/reasoning tokens: "
            f"{physical['input_tokens']:,}/{physical['output_tokens']:,}/"
            f"{physical['reasoning_tokens']:,}. Unknown usage on "
            f"{physical['calls_with_unknown_usage']:,} attempts makes these lower bounds.", "",
            f"Logical invocations: {costs['logical_invocations']['calls']:,}; unique valid "
            f"successes: {costs['logical_unique_successes']['calls']:,}; invalidated successes: "
            f"{costs['logical_invalidated_successes']['calls']:,}; cache hits: "
            f"{costs['cache_hits']:,}. Shared Judge requests are counted once.", "",
        ])
    else:
        lines.extend(["New transport cost records are unavailable; "
                      "costs are not assumed zero.", ""])
    ingestion = report["frozen_propmem_ingestion"]
    if ingestion["status"] == "recorded_cache_cost":
        lines.extend([
            "Frozen PropMem ingestion, recorded separately: "
            f"{ingestion['extraction_cached_calls']} "
            f"successful GPT-4.1-mini extraction cache records; "
            f"{ingestion['input_tokens']:,} input and "
            f"{ingestion['output_tokens']:,} output tokens. "
            "This is the full frozen cohort's retained cache cost. Historical retries and "
            "embedding token costs are not certified; new reuse ingestion calls are zero.", "",
        ])
    historical = report["historical_evimem_reference"]
    if historical["status"] == "recorded_reference":
        values = historical["metrics_percent"]
        lines.extend([
            f"Recorded original EviMem reference: **{values['f1']:.2f} F1 / "
            f"{values['judge_mean']:.2f} Judge**, {historical['n_questions']:,} questions. "
            "Its original retrieval, upstream candidates, and review access differ from these "
            "external-source arms. It is excluded from the matched contrasts "
            "and is not a new run.", "",
        ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--transport-dir", type=Path)
    parser.add_argument("--reuse-audit", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args(argv)
    report = analyze_run(args.run_dir, bootstrap_draws=args.bootstrap_draws, seed=args.seed,
                         transport_dir=args.transport_dir, reuse_audit_path=args.reuse_audit)
    output = args.output_dir or args.run_dir / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "summary.json", report)
    (output / "SUMMARY.md").write_text(markdown_report(report))
    print(json.dumps({"status": report["status"], "output_dir": str(output.resolve()),
                      "cohort": report["cohort"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
