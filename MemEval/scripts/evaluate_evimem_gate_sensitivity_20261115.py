#!/usr/bin/env python3
"""Post-hoc gate sensitivity on sealed AR/EDIT trajectories; no model APIs.

``validate`` hashes sources and dependencies only, writes nothing and computes no
quality or masks. ``run`` is for the completion queue after the external campaign.
Results are written into unique sibling staging directories and published by
atomic rename only after complete verification. Failed staging is retained;
completed canonical output is verified and reused. No frozen source is imported
through Python's bytecode-writing loader.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN_SHA = "d934450b906d8ba2a0f4e0dee60dd35df76b62db1365dacce3cadba301a4b14f"
DEFAULT_DESIGN = ROOT / "experiments/evimem_gate_sensitivity_20261115.json"
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "judge_mean")
COSTS = (
    "calls",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "input_plus_output_tokens",
    "elapsed_seconds",
)
POLICY_IDS = (
    "G20",
    "NO_ABSTENTION",
    "NO_LIST",
    "NO_LENGTH",
    "G10",
    "G30",
    "G40",
    "AR_ONLY",
    "ALL_ROUTE",
)
BRANCHES = ("abstention", "list", "length")


def require(okay, message):
    if not okay:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_helpers(path, expected_sha):
    """Reuse the sealed evaluator without writing an old-directory __pycache__."""
    require(sha(path) == expected_sha, "Offline helper changed")
    namespace = {"__file__": str(path), "__name__": "_sealed_routing_pure_helpers"}
    exec(compile(Path(path).read_text(), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def load_router(runtime, expected_hashes):
    """Compile just the three hash-bound pure routing functions, with no imports."""
    namespace = {"re": re}
    selections = (
        ("src/agents_memory/propmem_premise.py", {"review_route"}),
        ("src/agents_memory/propmem_targeted.py", {"question_route"}),
        ("src/agents_memory/sol_improvement.py", {"route_vcr", "LONG_ANSWER_WORDS"}),
    )
    for name, wanted in selections:
        path = runtime / name
        require(sha(path) == expected_hashes[name], f"Frozen router differs: {name}")
        nodes, found = [], set()
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                require(not node.decorator_list, "Unexpected routing decorator")
                nodes.append(node)
                found.add(node.name)
            if isinstance(node, ast.Assign):
                names = {t.id for t in node.targets if isinstance(t, ast.Name)}
                if names & wanted:
                    ast.literal_eval(node.value)
                    nodes.append(node)
                    found.update(names & wanted)
        require(found == wanted, f"Frozen routing definitions missing: {name}")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    require(namespace["LONG_ANSWER_WORDS"] == 20, "Main threshold changed")
    return SimpleNamespace(**namespace)


def validate_design(design):
    require(design["design_status"] == "fixed_before_this_sensitivity_analysis", "Unfixed design")
    policies = design["policies"]
    require(tuple(p["policy_id"] for p in policies) == POLICY_IDS, "Policy inventory changed")
    expected = [
        (20, None),
        (20, "abstention"),
        (20, "list"),
        (20, "length"),
        (10, None),
        (30, None),
        (40, None),
        (None, None),
        (None, None),
    ]
    require([(p["threshold"], p["omit"]) for p in policies] == expected, "Gate definitions changed")
    require(design["analysis"]["bootstrap"]["draws"] == 50000, "Bootstrap count changed")
    require(design["analysis"]["bootstrap"]["seed"] == 20261115, "Bootstrap seed changed")


def validate_sources(design, root=ROOT):
    """No per-answer score/result parsing, masks, bootstrap, or writes in this phase."""
    validate_design(design)
    routing = (root / design["source_routing"]).resolve()
    for name, expected in design["source_pins"].items():
        require(sha(routing / name) == expected, f"Pinned routing artifact changed: {name}")
    prepared = read(routing / "preparation.json")
    require(
        prepared["status"] == "ready" and prepared["missing_unique_scores"] == 0,
        "Source scores are incomplete",
    )
    require(
        prepared["source_run_identity_sha256"] == design["source_run_identity_sha256"],
        "Source run differs",
    )
    checked = {}

    def check(path, expected):
        path = Path(path).resolve()
        if str(path) in checked:
            require(checked[str(path)] == expected, "Conflicting source fingerprints")
            return
        require(sha(path) == expected, f"Bound source changed: {path}")
        checked[str(path)] = expected

    for name, expected in prepared["artifact_sha256"].items():
        check(routing / name, expected)
    for bound in prepared["source_bindings"].values():
        check(bound["path"], bound["sha256"])
    for path, expected in read(routing / "stage_bindings.json").items():
        check(path, expected)
    for bound in read(routing / "score_bindings.json").values():
        check(bound["path"], bound["file_sha256"])
    bindings = prepared["source_bindings"]
    manifest = read(bindings["manifest"]["path"])
    identity = manifest["identity"]
    require(
        manifest["identity_sha256"] == digest(identity) == design["source_run_identity_sha256"],
        "Original run identity changed",
    )
    require(
        manifest["status"] == "judged" and not manifest["scoring_errors"],
        "Original run not completely judged",
    )
    require(
        len(identity["case_ids"])
        == len(set(identity["case_ids"]))
        == design["population"]["questions"],
        "Original case inventory differs",
    )
    runtime = Path(bindings["protocol"]["path"]).parent
    for name, expected in identity["code_sha256"].items():
        check(runtime / name, expected)
    for name, expected in design["router_code_sha256"].items():
        require(identity["code_sha256"][name] == expected, "Router/run identity differs")
    for name in ("inputs", "targets", "protocol"):
        require(bindings[name]["sha256"] == identity[name + "_sha256"], "Data/protocol differs")
    require(
        prepared["cases"] == design["population"]["questions"]
        and prepared["groups"] == design["population"]["conversation_groups"],
        "Source population differs",
    )
    receipt = {
        "status": "validated_no_analysis",
        "study": design["study"],
        "source_run_identity_sha256": manifest["identity_sha256"],
        "verified_files": len(checked),
        "verified_files_sha256": digest(checked),
        "case_order_sha256": digest(identity["case_ids"]),
        "source_pins": design["source_pins"],
        "router_code_sha256": design["router_code_sha256"],
        "source_bindings": bindings,
        "new_reader_calls": 0,
        "new_judge_calls": 0,
        "masks_created": False,
        "quality_computed": False,
        "dependency_versions": {"python": sys.version.split()[0], "numpy": np.__version__},
    }
    return receipt, prepared, manifest


def routing_features(question, answer, router):
    review = router.review_route(question, answer)
    return {
        "protected_no": review == "explicit_negative_answer",
        "abstention": review == "existing_abstention",
        "list": router.question_route(question) == "list",
        "length": len(answer.split()) > 20,
        "word_count": len(answer.split()),
    }


def gate_for(features, policy):
    name = policy["policy_id"]
    if name == "AR_ONLY":
        return False
    if name == "ALL_ROUTE":
        # Existing quality guards still apply to the saved all-route outcome.
        return True
    if features["protected_no"]:
        return False
    terms = {
        "abstention": features["abstention"],
        "list": features["list"],
        "length": features["word_count"] > policy["threshold"],
    }
    return any(value for branch, value in terms.items() if branch != policy["omit"])


def make_masks(cases, policies):
    rows = []
    for policy in policies:
        selected = [r["case_id"] for r in cases if gate_for(r["features"], policy)]
        rows.append({**policy, "selected_case_ids": selected, "mask_sha256": digest(selected)})
    main = set(rows[0]["selected_case_ids"])
    require(
        all((r["case_id"] in main) is r["main_selected"] for r in cases),
        "G20 does not reproduce the original gate",
    )
    return rows


def verify_context(question, sc_answer, pg_answer, ar_saved, edit_saved):
    """Check exact candidate, question, previous answer and shared context bindings."""
    ai, ei = ar_saved["identity"]["input"], edit_saved["identity"]["input"]
    ar, edit = ar_saved["value"], edit_saved["value"]
    require(
        all(
            ar_saved["identity"][key] == edit_saved["identity"][key]
            for key in ("case_id", "run_sha256")
        ),
        "AR/EDIT case or run differs",
    )
    require(
        ai["question_sha256"] == ei["question_sha256"] == digest(question),
        "Question context differs",
    )
    require(
        ai["candidate_sha256"] == digest(pg_answer)
        and ei["candidate_sha256"] == digest(ar["answer"]),
        "Candidate context differs",
    )
    require(ai["SC_sha256"] == ei["SC_sha256"] == digest(sc_answer), "Previous SC differs")
    for name in (
        "version",
        "evidence_sha256",
        "entity_names",
        "model",
        "behavior",
        "max_output_tokens",
    ):
        require(ai[name] == ei[name], f"AR/EDIT context differs: {name}")
    require(
        ai["component"] == "AR"
        and ai["stage_call_cap"] == 1
        and ei["component"] == "EDIT"
        and ei["stage_call_cap"] == 2
        and ei["execution"] == "review"
        and ei["enforce_edit_addition_limits"] is True,
        "Frozen editing guards or call limits differ",
    )
    for saved, value in ((ar_saved, ar), (edit_saved, edit)):
        require(
            saved["identity_sha256"] == digest(saved["identity"])
            and saved["value_sha256"] == digest(value)
            and value["diagnostics"]["input_identity_sha256"] == digest(saved["identity"]["input"]),
            "Checkpoint identity/value differs",
        )
    return {
        "question_sha256": digest(question),
        "previous_sc_sha256": digest(sc_answer),
        "evidence_sha256": ei["evidence_sha256"],
        "ar_identity_sha256": ar_saved["identity_sha256"],
        "ar_value_sha256": ar_saved["value_sha256"],
        "edit_identity_sha256": edit_saved["identity_sha256"],
        "edit_value_sha256": edit_saved["value_sha256"],
        "edit_input_sha256": digest(ei),
        "edit_rules_sha256": ei["rules_sha256"],
    }


def load_inference_cases(design, prepared, manifest, helper, router):
    bindings = prepared["source_bindings"]
    inputs = {r["case_id"]: r for r in lines(bindings["inputs"]["path"])}
    case_ids = manifest["identity"]["case_ids"]
    require(set(inputs) == set(case_ids), "Input case inventory differs")
    results = {}
    for row in lines(bindings["results"]["path"]):
        if row["arm"] not in {"SC", "PG", helper.MAIN, helper.ALL}:
            continue
        key = (row["case_id"], row["arm"])
        require(key not in results and row["status"] in helper.COMPLETE, "Duplicate/failed result")
        require(row["answer_sha256"] == digest(row["answer"]), "Result answer fingerprint differs")
        results[key] = row
    require(len(results) == 4 * len(case_ids), "Missing source result")
    output = Path(bindings["manifest"]["path"]).parent
    snapshot = manifest["identity"]["protocol"]["reader_response_model"]
    book = helper.StageBook(output, manifest["identity_sha256"], snapshot)
    cases = []
    for cid in case_ids:
        main, all_row = results[cid, helper.MAIN], results[cid, helper.ALL]
        md = main["diagnostics"]["stage_diagnostics"]
        ad = all_row["diagnostics"]["stage_diagnostics"]
        ar = book.get(cid, "DIRECT/AR", ad["DIRECT/AR"])
        require(ar == book.get(cid, "DIRECT/AR", md["DIRECT/AR"]), "AR not shared")
        edit_names = [name for name in ad if name.startswith("DIRECT/EDIT/")]
        require(len(edit_names) == 1 and len(ad) == 2, "Unexpected EDIT stages")
        edit_name = edit_names[0]
        edit = book.get(cid, edit_name, ad[edit_name])
        selected = main["diagnostics"]["original_edit_route"]
        require(
            type(selected) is bool and all_row["diagnostics"]["original_edit_route"] is selected,
            "Gate differs",
        )
        if selected:
            require(
                edit_name in md and edit == book.get(cid, edit_name, md[edit_name]),
                "Admitted EDIT not exactly shared",
            )
        require(
            main["answer"] == (edit["answer"] if selected else ar["answer"])
            and all_row["answer"] == edit["answer"],
            "Saved fixed outcome differs",
        )
        ar_path = output / "stages_budget_3" / (digest([cid, "DIRECT/AR"]) + ".json")
        edit_path = output / "stages_budget_3" / (digest([cid, edit_name]) + ".json")
        fingerprints = verify_context(
            inputs[cid]["question"],
            results[cid, "SC"]["answer"],
            results[cid, "PG"]["answer"],
            read(ar_path),
            read(edit_path),
        )
        ar_cost, edit_cost = book.cost(cid, ar), book.cost(cid, edit)
        require(
            main["upstream_usage"]
            == all_row["upstream_usage"]
            == results[cid, "PG"]["upstream_usage"],
            "Shared upstream differs",
        )
        for result, use_edit in ((main, selected), (all_row, True)):
            expected = helper.add_cost(ar_cost, edit_cost) if use_edit else ar_cost
            actual = helper.normalized_cost(result["reader_usage"])
            require(all(helper.close(actual[k], expected[k]) for k in COSTS), "Cost differs")
        features = routing_features(inputs[cid]["question"], ar["answer"], router)
        require(
            router.route_vcr(inputs[cid]["question"], ar["answer"]) is selected,
            "Frozen G20 gate does not reproduce the source",
        )
        if features["protected_no"]:
            require(
                edit["answer"] == ar["answer"] and edit_cost["calls"] == 0,
                "Explicit No protection changed",
            )
        require(main["group_id"] == inputs[cid]["group_id"], "Conversation group differs")
        cases.append(
            {
                "case_id": cid,
                "group_id": inputs[cid]["group_id"],
                "question": inputs[cid]["question"],
                "main_selected": selected,
                "features": features,
                "off_answer": ar["answer"],
                "on_answer": edit["answer"],
                "off_answer_sha256": digest(ar["answer"]),
                "on_answer_sha256": digest(edit["answer"]),
                "ar_stage": "DIRECT/AR",
                "edit_stage": edit_name,
                "edit_status": edit["diagnostics"]["status"],
                "ar_cost": ar_cost,
                "edit_cost": edit_cost,
                "upstream_cost": helper.normalized_cost(main["upstream_usage"]),
                "fingerprints": {**fingerprints, "inference_input_sha256": digest(inputs[cid])},
            }
        )
    require(
        len({r["group_id"] for r in cases}) == design["population"]["conversation_groups"],
        "Conversation count differs",
    )
    return cases


def attach_scores(cases, routing, helper):
    """Only called after the fixed masks have been saved; no scoring API exists."""
    prepared = list(lines(routing / "case_outcomes.jsonl"))
    require(
        [r["case_id"] for r in prepared] == [r["case_id"] for r in cases],
        "Prepared case order differs",
    )
    bindings = read(routing / "score_bindings.json")
    by_answer = {}
    for key, binding in bindings.items():
        saved = read(binding["path"])
        require(
            saved["key"] == key
            and saved["value_sha256"] == digest(saved["value"]) == binding["value_sha256"],
            "Score checkpoint fingerprint differs",
        )
        answer_key = (binding["case_id"], binding["answer_sha256"])
        value = helper.score_value(saved["value"])
        require(
            answer_key not in by_answer or by_answer[answer_key] == value,
            "Conflicting same-answer score",
        )
        by_answer[answer_key] = value
    result = []
    for current, old in zip(cases, prepared, strict=True):
        for field in old:
            if field not in {"off_metrics", "on_metrics"}:
                require(current[field] == old[field], f"Prepared case/context differs: {field}")
        for side in ("off", "on"):
            metrics = old[side + "_metrics"]
            require(isinstance(metrics, dict) and set(metrics) == set(METRICS), "Missing score")
            require(
                metrics == by_answer.get((current["case_id"], current[side + "_answer_sha256"])),
                "Exact answer/score binding differs",
            )
            require(
                all(
                    isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1
                    for v in metrics.values()
                ),
                "Invalid metric",
            )
        result.append(
            {**current, "off_metrics": old["off_metrics"], "on_metrics": old["on_metrics"]}
        )
    return result


def repair_harm(values, reference, answers, reference_answers):
    changed = np.array([a != b for a, b in zip(answers, reference_answers, strict=True)])
    delta = values - reference
    return {
        "denominator": len(answers),
        "changed_answers": int(changed.sum()),
        "unchanged_answers": int((~changed).sum()),
        "by_metric": {
            metric: {
                "increase": int((delta[:, j] > 1e-12).sum()),
                "tie": int((np.abs(delta[:, j]) <= 1e-12).sum()),
                "decrease": int((delta[:, j] < -1e-12).sum()),
                "changed_answer_score_ties": int((changed & (np.abs(delta[:, j]) <= 1e-12)).sum()),
            }
            for j, metric in enumerate(METRICS)
        },
        "judge_accuracy_repairs": int(((reference[:, 1] == 0) & (values[:, 1] == 1)).sum()),
        "judge_accuracy_harms": int(((reference[:, 1] == 1) & (values[:, 1] == 0)).sum()),
    }


def overlap_key(features):
    return "".join(str(int(features[key])) for key in ("protected_no", *BRANCHES))


def analyze_cases(cases, masks, bootstrap, helper):
    stat = helper.Statistics(cases, bootstrap)
    count, group_counts = len(cases), Counter(r["group_id"] for r in cases)
    gates = {}
    for row in masks:
        selected = set(row["selected_case_ids"])
        gates[row["policy_id"]] = np.array([r["case_id"] in selected for r in cases], dtype=float)
    require(tuple(gates) == POLICY_IDS, "Analysis policy inventory differs")
    values = {name: stat.off + gate[:, None] * stat.effect for name, gate in gates.items()}
    answers = {
        name: [
            r["on_answer_sha256"] if gate[i] else r["off_answer_sha256"]
            for i, r in enumerate(cases)
        ]
        for name, gate in gates.items()
    }
    policies, contributions = [], []
    overlap = {
        "".join(map(str, bits)): {
            "flags": dict(zip(("protected_no", *BRANCHES), map(bool, bits))),
            "cases": 0,
            "case_ids": [],
            "policies": {},
        }
        for bits in itertools.product((0, 1), repeat=4)
    }
    for case in cases:
        cell = overlap[overlap_key(case["features"])]
        cell["cases"] += 1
        cell["case_ids"].append(case["case_id"])
    for mask in masks:
        name, gate = mask["policy_id"], gates[mask["policy_id"]]
        policy = helper.Statistics.policy(stat, name, gate, {"family": mask["family"]})
        policy.pop("main_minus_policy")
        policy["selected_cases"] = int(gate.sum())
        policy["cases_with_edit_calls"] = int(((stat.edit[:, 0] > 0) & (gate > 0)).sum())
        policy["mask_sha256"] = mask["mask_sha256"]
        policy["absolute_ci95_pp"] = dict(zip(METRICS, stat.intervals(values[name]).tolist()))
        cost_parts = {
            "upstream": stat.upstream.sum(axis=0),
            "ar": stat.ar.sum(axis=0),
            "edit": (gate[:, None] * stat.edit).sum(axis=0),
        }
        policy["cost_breakdown"] = {
            key: dict(zip(COSTS, vector.tolist())) for key, vector in cost_parts.items()
        }
        policy["contrasts"] = {}
        policy["route_changes_vs_G20"] = {
            "added": [r["case_id"] for i, r in enumerate(cases) if gate[i] > gates["G20"][i]],
            "removed": [r["case_id"] for i, r in enumerate(cases) if gate[i] < gates["G20"][i]],
        }
        for ref in ("G20", "AR_ONLY"):
            delta = values[name] - values[ref]
            point, interval = stat.metric_point(delta), stat.intervals(delta)
            policy["contrasts"][ref] = {
                "direction": f"{name} minus {ref}",
                "metrics": {
                    m: {"delta_pp": float(point[j]), "ci95_pp": interval[j].tolist()}
                    for j, m in enumerate(METRICS)
                },
                "repair_harm": repair_harm(values[name], values[ref], answers[name], answers[ref]),
            }
        for cell in overlap.values():
            cell["policies"][name] = {
                "selected": 0,
                "changed_from_AR": 0,
                "changed_from_G20": 0,
                "edit_cost": dict.fromkeys(COSTS, 0.0),
                "contribution_pp": {ref: dict.fromkeys(METRICS, 0.0) for ref in ("G20", "AR_ONLY")},
            }
        for i, case in enumerate(cases):
            cell = overlap[overlap_key(case["features"])]["policies"][name]
            weights = np.array(
                [100 / (len(group_counts) * group_counts[case["group_id"]]), *([100 / count] * 4)]
            )
            row = {
                "policy_id": name,
                "case_id": case["case_id"],
                "group_id": case["group_id"],
                "selected": bool(gate[i]),
                "overlap_cell": overlap_key(case["features"]),
                "answer_sha256": answers[name][i],
                "comparisons": {},
                "edit_cost": dict(zip(COSTS, (gate[i] * stat.edit[i]).tolist())),
            }
            cell["selected"] += int(gate[i])
            for k in COSTS:
                cell["edit_cost"][k] += row["edit_cost"][k]
            for ref in ("G20", "AR_ONLY"):
                raw_delta = values[name][i] - values[ref][i]
                contrib = dict(zip(METRICS, (raw_delta * weights).tolist()))
                changed = answers[name][i] != answers[ref][i]
                row["comparisons"][ref] = {
                    "changed_answer": changed,
                    "reference_answer_sha256": answers[ref][i],
                    "metric_delta": dict(zip(METRICS, raw_delta.tolist())),
                    "contribution_pp": contrib,
                }
                cell["changed_from_AR" if ref == "AR_ONLY" else "changed_from_G20"] += int(changed)
                for metric in METRICS:
                    cell["contribution_pp"][ref][metric] += contrib[metric]
            contributions.append(row)
        for ref in ("G20", "AR_ONLY"):
            for metric in METRICS:
                total = sum(
                    c["policies"][name]["contribution_pp"][ref][metric] for c in overlap.values()
                )
                require(
                    helper.close(total, policy["contrasts"][ref]["metrics"][metric]["delta_pp"]),
                    "Contribution decomposition does not sum to contrast",
                )
        policies.append(policy)
    return policies, contributions, overlap


def reproduce_references(policies, source_summary, helper):
    by_name = {r["policy_id"]: r for r in policies}
    for name, old_name in (("G20", helper.MAIN), ("AR_ONLY", "AR_ONLY"), ("ALL_ROUTE", helper.ALL)):
        old = source_summary["reference_policies"][old_name]
        for field, names in (
            ("metrics_percent", METRICS),
            ("incremental_reader_usage", COSTS),
            ("whole_pipeline_reader_usage", COSTS),
        ):
            require(
                all(helper.close(by_name[name][field][k], old[field][k]) for k in names),
                f"Original reference not reproduced: {name}/{field}",
            )


def check_destination(destination, design, root=ROOT, *, allow_existing=False):
    destination = destination.resolve()
    forbidden = [
        root / "data",
        root / "scripts",
        root / "src",
        root / "tests",
        root / "experiments",
        root / design["source_routing"],
    ]
    require(
        not any(
            destination == p.resolve()
            or destination.is_relative_to(p.resolve())
            or p.resolve().is_relative_to(destination)
            for p in forbidden
        ),
        "Output overlaps frozen sources or source code",
    )
    require(
        allow_existing or not destination.exists(),
        "Output must be a fresh directory; never overwrite",
    )
    return destination


def write_summary(path, summary):
    out = [
        "# Fixed-output gate sensitivity (post-hoc)",
        "",
        "All 1,986 previously exposed LoCoMo questions and ten conversations are retained. "
        "G20 remains the main policy. This analysis reuses the exact shared AR candidate and "
        "bounded ungated EDIT outcome; it is not new generation or independent "
        "new-data validation.",
        "",
        "| Policy | Selected | EDIT-call cases | F1 | Judge | Extra calls | Full calls | "
        "Full input+output tokens | Accuracy repairs/harms vs AR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in summary["policies"]:
        metric, cost = p["metrics_percent"], p["whole_pipeline_reader_usage"]
        rh = p["contrasts"]["AR_ONLY"]["repair_harm"]
        out.append(
            f"| {p['policy_id']} | {p['selected_cases']} | {p['cases_with_edit_calls']} | "
            f"{metric['f1']:.4f} | {metric['judge_mean']:.4f} | "
            f"{p['incremental_reader_usage']['calls']:.0f} | {cost['calls']:.0f} | "
            f"{cost['input_plus_output_tokens']:.0f} | "
            f"{rh['judge_accuracy_repairs']}/{rh['judge_accuracy_harms']} |"
        )
    for ref in ("G20", "AR_ONLY"):
        out.extend(
            [
                "",
                f"## Every policy minus {ref}",
                "",
                "| Policy | F1 delta [95% CI] | Judge delta [95% CI] | Changed answers |",
                "|---|---:|---:|---:|",
            ]
        )
        for p in summary["policies"]:
            contrast = p["contrasts"][ref]
            cells = []
            for name in ("f1", "judge_mean"):
                m = contrast["metrics"][name]
                cells.append(
                    f"{m['delta_pp']:+.4f} [{m['ci95_pp'][0]:+.4f}, {m['ci95_pp'][1]:+.4f}]"
                )
            out.append(
                f"| {p['policy_id']} | {' | '.join(cells)} | "
                f"{contrast['repair_harm']['changed_answers']} |"
            )
    out.extend(
        [
            "",
            "All three Judge dimensions, all metric contrasts, input/output/reasoning costs, "
            "and increases/ties/decreases are retained in summary.json and policy_results.jsonl. "
            "policy_case_contributions.jsonl covers every case under every policy; weighted "
            "contributions sum to each reported contrast. branch_overlap.json retains all sixteen "
            "protected-No x three-branch membership cells, including empty cells.",
            "",
            "F1 is conversation-macro; Judge is question-mean. The 50,000 paired "
            "whole-conversation bootstrap draws use seed 20261115, keep masks and model "
            "outputs fixed, and are exploratory without multiplicity adjustment. "
            "They do not include generation or new-source variation. "
            "Branch deletion removes one OR term; overlapping terms may still select the case. "
            "Length means len(answer.split()) strictly greater than the specified threshold.",
            "",
            "Every skipped case keeps AR, including cases where AR differs from PG. Explicit No "
            "and all original EDIT guards remain intact. ALL_ROUTE retains the original all-case "
            "mask but protected No cases still consume zero EDIT calls. Repairs/harms refer to "
            "reference-based Judge accuracy, not an independent factual-support audit.",
            "",
            "Costs are successful logical standalone-policy work: upstream once, AR once, and EDIT "
            "only when selected. Do not sum mutually exclusive policies as physical requests. "
            "Reasoning is included in output tokens; token sums are not prices and durations are "
            "not wall-clock latency. Historical failed-attempt usage remains outside these logical "
            "costs. This analysis makes zero Reader and zero Judge calls.",
            "",
            "The G20, AR_ONLY and ALL_ROUTE metric/cost reconstructions match the original sealed "
            "routing references. Source, candidate, question, evidence, stage-context, score and "
            "dependency hashes are retained in validation.json, inference_cases.jsonl "
            "and the manifest.",
        ]
    )
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def run(design, design_path, destination, root=ROOT):
    destination = check_destination(destination, design, root, allow_existing=True)
    if destination.exists():
        completed = verify_status(design, design_path, destination, root)
        require(completed["analysis_complete"], "Canonical output exists but is not complete")
        return {**completed, "reused_existing": True}
    receipt, prepared, manifest = validate_sources(design, root)
    routing = root / design["source_routing"]
    helper = load_helpers(
        routing / "prepare_evaluator_snapshot.py",
        design["source_pins"]["prepare_evaluator_snapshot.py"],
    )
    runtime = Path(prepared["source_bindings"]["protocol"]["path"]).parent
    router = load_router(runtime, design["router_code_sha256"])
    cases = load_inference_cases(design, prepared, manifest, helper, router)
    masks = make_masks(cases, design["policies"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    # Never remove staging on an exception or interruption. A retry creates a new
    # sibling, while the canonical directory remains absent until publication.
    helper.write(staging / "design.json", design)
    helper.write(staging / "inference_cases.jsonl", cases, jsonl=True)
    helper.write(staging / "masks.jsonl", masks, jsonl=True)
    # Only now parse per-answer metric records. Invalid/missing scores stop the run.
    scored = attach_scores(cases, routing, helper)
    helper.write(
        staging / "case_scores.jsonl",
        [
            {
                k: row[k]
                for k in (
                    "case_id",
                    "off_answer_sha256",
                    "on_answer_sha256",
                    "off_metrics",
                    "on_metrics",
                )
            }
            for row in scored
        ],
        jsonl=True,
    )
    policies, contributions, overlap = analyze_cases(
        scored, masks, design["analysis"]["bootstrap"], helper
    )
    reproduce_references(policies, read(routing / "summary.json"), helper)
    helper.write(staging / "policy_results.jsonl", policies, jsonl=True)
    helper.write(staging / "policy_case_contributions.jsonl", contributions, jsonl=True)
    helper.write(staging / "branch_overlap.json", overlap)
    receipt.update(
        design_sha256=sha(design_path),
        script_sha256=sha(__file__),
        original_references_reproduced=True,
    )
    helper.write(staging / "validation.json", receipt)
    summary = {
        "status": "complete",
        "study": design["study"],
        "main_policy": "G20",
        "questions": len(cases),
        "conversation_groups": len({r["group_id"] for r in cases}),
        "policies": policies,
        "analysis": design["analysis"],
        "cost": design["cost"],
        "routing": design["routing"],
        "scope": design["population"]["exposure"],
        "new_reader_calls": 0,
        "new_judge_calls": 0,
        "provenance": {
            "design_sha256": sha(design_path),
            "script_sha256": sha(__file__),
            "source_run_identity_sha256": manifest["identity_sha256"],
            "source_pins": design["source_pins"],
        },
    }
    helper.write(staging / "summary.json", summary)
    write_summary(staging / "SUMMARY.md", summary)
    files = {p.name: sha(p) for p in sorted(staging.iterdir()) if p.is_file()}
    helper.write(
        staging / "artifact_manifest.json",
        {
            "status": "complete",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": files,
            "script_sha256": sha(__file__),
            "design_sha256": sha(design_path),
        },
    )
    return publish_staging(design, design_path, staging, destination, root)


def publish_staging(design, design_path, staging, destination, root=ROOT):
    """Publish only a verified complete sibling; retain every unpublished staging."""
    require(staging.parent == destination.parent, "Staging must share the destination parent")
    complete = verify_status(design, design_path, staging, root)
    require(complete["analysis_complete"], "Staging is not complete; publication refused")
    if destination.exists():
        existing = verify_status(design, design_path, destination, root)
        require(existing["analysis_complete"], "Canonical output exists but is not complete")
        return {**existing, "reused_existing": True, "retained_staging": str(staging)}
    try:
        # Both directories have the same parent/filesystem. A concurrently
        # published complete directory is nonempty, so rename cannot replace it.
        staging.rename(destination)
    except OSError:
        if not destination.exists():
            raise
        existing = verify_status(design, design_path, destination, root)
        require(existing["analysis_complete"], "Concurrent canonical output is not complete")
        return {**existing, "reused_existing": True, "retained_staging": str(staging)}
    return {
        **complete,
        "directory": str(destination),
        "reused_existing": False,
        "published_by_atomic_rename": True,
    }


def verify_status(design, design_path, destination, root=ROOT):
    """Read-only completion proof; no bootstrap, score calculation or file writes."""
    destination = destination.resolve()
    manifest_path = destination / "artifact_manifest.json"
    if not manifest_path.exists():
        return {
            "status": "incomplete" if destination.exists() else "not_started",
            "analysis_complete": False,
            "directory": str(destination),
        }
    artifact = read(manifest_path)
    require(artifact["status"] == "complete", "Output manifest is incomplete")
    expected_files = set(design["outputs"]["files"]) - {"artifact_manifest.json"}
    require(set(artifact["files"]) == expected_files, "Output inventory differs")
    for name, expected in artifact["files"].items():
        require(sha(destination / name) == expected, f"Output fingerprint differs: {name}")
    require(
        artifact["script_sha256"] == sha(__file__)
        and artifact["design_sha256"] == sha(design_path),
        "Analysis code/design differs",
    )
    require(read(destination / "design.json") == design, "Saved design differs")
    summary = read(destination / "summary.json")
    require(
        summary["status"] == "complete"
        and summary["main_policy"] == "G20"
        and summary["questions"] == design["population"]["questions"]
        and summary["conversation_groups"] == design["population"]["conversation_groups"]
        and tuple(p["policy_id"] for p in summary["policies"]) == POLICY_IDS,
        "Completed summary scope differs",
    )
    require(
        summary["new_reader_calls"] == summary["new_judge_calls"] == 0, "Unexpected model calls"
    )
    current, _, _ = validate_sources(design, root)
    saved = read(destination / "validation.json")
    require(
        saved["original_references_reproduced"] is True
        and saved["verified_files_sha256"] == current["verified_files_sha256"]
        and saved["case_order_sha256"] == current["case_order_sha256"]
        and saved["source_run_identity_sha256"] == current["source_run_identity_sha256"]
        and saved["script_sha256"] == artifact["script_sha256"]
        and saved["design_sha256"] == artifact["design_sha256"],
        "Completion/source binding differs",
    )
    return {
        "status": "complete",
        "analysis_complete": True,
        "directory": str(destination),
        "questions": summary["questions"],
        "policies": len(summary["policies"]),
        "summary_sha256": sha(destination / "summary.json"),
        "artifact_manifest_sha256": sha(manifest_path),
        "source_run_identity_sha256": current["source_run_identity_sha256"],
        "verified_files": current["verified_files"],
        "bootstrap_rerun": False,
        "new_reader_calls": 0,
        "new_judge_calls": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validate", "run", "status"))
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    require(sha(args.design) == DESIGN_SHA, "Design differs from fixed SHA256")
    design = read(args.design)
    if args.phase == "validate":
        receipt, _, _ = validate_sources(design)
        receipt.update(design_sha256=sha(args.design), script_sha256=sha(__file__))
        print(json.dumps(receipt, ensure_ascii=False))
    elif args.phase == "run":
        destination = args.output or ROOT / design["outputs"]["directory"]
        print(json.dumps(run(design, args.design, destination), ensure_ascii=False))
    else:
        destination = args.output or ROOT / design["outputs"]["directory"]
        print(json.dumps(verify_status(design, args.design, destination), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, AssertionError, TypeError) as exc:
        print(f"Offline gate sensitivity stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
