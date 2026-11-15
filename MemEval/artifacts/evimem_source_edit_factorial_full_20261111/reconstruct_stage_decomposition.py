#!/usr/bin/env python3
"""Post-hoc descriptive stage decomposition; reuse exact SC/PG scores only.

This artifact neither calls a model nor modifies the frozen campaign. It does
not add significance tests or change the preregistered six-arm factorial.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = ("SOURCE_PATCH", "NO_SOURCE_PATCH", "SOURCE_REWRITE", "NO_SOURCE_REWRITE")
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "judge_mean")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def point(rows, groups, ids, metric):
    values = {cid: (math.fsum(rows[cid][key] for key in METRICS[1:4]) / 3
                    if metric == "judge_mean" else rows[cid][metric]) for cid in ids}
    if metric != "f1":
        return math.fsum(values.values()) / len(ids) * 100
    by_group = defaultdict(list)
    for cid in ids:
        by_group[groups[cid]].append(values[cid])
    return math.fsum(math.fsum(v) / len(v) for v in by_group.values()) / len(by_group) * 100


def main():
    summary_path, audit_path = HERE / "summary.json", HERE / "audit.json"
    summary, audit = read(summary_path), read(audit_path)
    assert summary["status"] == audit["status"] == "complete"
    assert not audit["failures"] and not audit["pending"]
    campaign = Path(summary["campaign"])
    output = campaign / "evaluation"
    bound = {str(summary_path): sha(summary_path), str(audit_path): sha(audit_path)}
    for name, expected in summary["source_hashes"].items():
        path = output / name
        assert sha(path) == expected, str(path)
        bound[str(path)] = expected
    manifest = read(output / "manifest.json")
    run_sha = manifest["identity_sha256"]
    assert digest(manifest["identity"]) == run_sha
    result_rows, score_rows = lines(output / "results.jsonl"), lines(output / "scores.jsonl")
    results = {(row["case_id"], row["arm"]): row for row in result_rows}
    scores = {(row["case_id"], row["arm"]): row for row in score_rows}
    assert len(results) == len(result_rows) == len(scores) == len(score_rows) == 1986 * 6
    assert all(row["budget_calls"] == 3 for row in result_rows + score_rows)
    ids = sorted({cid for cid, _ in results})
    groups = {cid: results[(cid, "PG")]["group_id"] for cid in ids}
    ar = {}
    checkpoint_hashes = {}
    for path in sorted((output / "stages_budget_3").glob("*.json")):
        saved = read(path)
        if saved["identity"]["stage"] != "FACTORIAL/AR":
            continue
        cid = saved["identity"]["case_id"]
        assert cid not in ar and saved["identity"]["run_sha256"] == run_sha
        assert saved["identity_sha256"] == digest(saved["identity"])
        assert saved["value_sha256"] == digest(saved["value"])
        ar[cid] = saved
        checkpoint_hashes[str(path)] = sha(path)
    assert set(ar) == set(ids)
    metrics = {arm: {} for arm in ("SC", "PG", "AR", *CELLS)}
    bindings, match_counts, status_counts = [], Counter(), Counter()
    restored, ar_called, logical_ar_calls = 0, 0, 0
    for cid in ids:
        for arm in ("SC", "PG", *CELLS):
            r, s = results[(cid, arm)], scores[(cid, arm)]
            assert r["answer_sha256"] == s["answer_sha256"] == digest(r["answer"])
            assert r["group_id"] == groups[cid]
            metrics[arm][cid] = s["metrics"]
        saved = ar[cid]
        candidate = saved["value"]["answer"]
        matches = [arm for arm in ("SC", "PG") if results[(cid, arm)]["answer"] == candidate]
        assert matches, "AR output lacks an exact, already-scored source answer"
        assert saved["identity"]["input"]["candidate_sha256"] == digest(
            results[(cid, "PG")]["answer"]
        )
        assert saved["identity"]["input"]["SC_sha256"] == digest(results[(cid, "SC")]["answer"])
        if len(matches) == 2:
            assert metrics["SC"][cid] == metrics["PG"][cid]
        match_counts["both" if len(matches) == 2 else matches[0] + "_only"] += 1
        source = "PG" if "PG" in matches else "SC"
        metrics["AR"][cid] = dict(metrics[source][cid])
        diag = saved["value"]["diagnostics"]
        restored += candidate != results[(cid, "PG")]["answer"]
        ar_called += diag["logical_calls"] > 0
        logical_ar_calls += diag["logical_calls"]
        status_counts[diag["status"]] += 1
        bindings.append({
            "case_id": cid, "group_id": groups[cid], "exact_match_arms": matches,
            "copied_score_arm": source, "answer_sha256": digest(candidate),
            "ar_checkpoint_value_sha256": saved["value_sha256"],
            "ar_metrics": metrics["AR"][cid],
        })
    assert logical_ar_calls == summary["costs"]["shared_ar_once"]["calls"]
    empty = {cid: scores[(cid, "PG")]["reference_abstains"] for cid in ids}
    assert all(scores[(cid, arm)]["reference_abstains"] == empty[cid]
               for cid in ids for arm in ("SC", *CELLS))
    subsets = {"all": ids, "empty_reference": [cid for cid in ids if empty[cid]],
               "nonempty_reference": [cid for cid in ids if not empty[cid]]}
    analyses = {}
    for name, selected in subsets.items():
        points = {arm: {m: point(rows, groups, selected, m) for m in METRICS}
                  for arm, rows in metrics.items()}
        deltas = {"AR_minus_PG": {m: points["AR"][m] - points["PG"][m] for m in METRICS},
                  "AR_minus_SC": {m: points["AR"][m] - points["SC"][m] for m in METRICS}}
        for cell in CELLS:
            deltas[cell + "_minus_AR"] = {m: points[cell][m] - points["AR"][m] for m in METRICS}
            for m in METRICS:
                assert math.isclose(deltas["AR_minus_PG"][m] + deltas[cell + "_minus_AR"][m],
                                    points[cell][m] - points["PG"][m], abs_tol=1e-10)
        reference = summary if name == "all" else summary["splits"][name]
        for arm in ("SC", "PG", *CELLS):
            for m in METRICS:
                assert math.isclose(points[arm][m], reference["arm_scores_percent"][arm][m],
                                    abs_tol=1e-10)
        analyses[name] = {"n_cases": len(selected),
                          "n_groups": len({groups[cid] for cid in selected}),
                          "scores_percent": points, "deltas_pp": deltas}
    for path, expected in {**bound, **checkpoint_hashes}.items():
        assert sha(path) == expected, "Source changed during descriptive reconstruction"
    bindings_path = HERE / "posthoc_stage_score_bindings.jsonl"
    bindings_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in bindings))
    report = {
        "schema_version": 1, "study": "posthoc_descriptive_stage_decomposition",
        "status": "complete", "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Post-hoc descriptive stage decomposition. Existing generated outputs only; "
                 "AR metrics reuse the already-bound score of the exact SC or PG answer. "
                 "This is an arithmetic decomposition of this run, not a newly randomized "
                 "AR ablation, fresh evaluation, or separate significance test. The "
                 "preregistered six arms and seven factorial contrasts are unchanged.",
        "model_calls_added": 0, "exact_match_coverage": {"matched": len(bindings),
            "total": len(ids), "missing": 0, "matches": dict(match_counts)},
        "ar_mechanism": {"restored_from_pg_to_sc": restored, "cases_with_ar_call": ar_called,
                         "logical_ar_calls": logical_ar_calls,
                         "status_counts": dict(status_counts)},
        "source_file_sha256": bound, "ar_checkpoint_sha256": checkpoint_hashes,
        "binding_file": str(bindings_path), "binding_file_sha256": sha(bindings_path),
        "reconstruction_script_sha256": sha(__file__),
        "metric_scope": "F1 averages conversation means equally; Judge dimensions and mean "
                        "average questions. The frozen empty-reference refusal shortcut is "
                        "preserved. Reference subsets are distinct from benchmark categories.",
        "subsets": analyses,
    }
    (HERE / "posthoc_stage_decomposition.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "coverage": report["exact_match_coverage"],
                      "ar_mechanism": report["ar_mechanism"], "subsets": analyses}, indent=2))


if __name__ == "__main__":
    main()
