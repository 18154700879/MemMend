#!/usr/bin/env python3
"""Evaluate score-blind routing masks over immutable AR/EDIT outcomes, offline."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN_SHA = "b3552c54a58a920a1da1be009988bba30270d833e6ebc739aeb09c83466f1a50"
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "judge_mean")
COSTS = (
    "calls",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "input_plus_output_tokens",
    "elapsed_seconds",
)
MAIN, ALL = "NO_VAR_DIRECT", "DIRECT_NO_ROUTE"
COMPLETE = {"ok", "complete", "budget_exhausted"}


def require(okay, message):
    if not okay:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write(path, value, *, immutable=False, jsonl=False):
    path = Path(path)
    text = (
        "".join(canonical(row) + "\n" for row in value)
        if jsonl
        else json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    )
    if immutable and path.exists():
        require(path.read_text() == text, f"Previously fixed artifact differs: {path.name}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def literal(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Frozen literal missing: {name}")


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-8)


def add_cost(left, right):
    return {key: left[key] + right[key] for key in COSTS}


def normalized_cost(value):
    require(value.get("usage_complete") is True, "Unknown logical usage")
    result = {key: value[key] for key in COSTS if key != "input_plus_output_tokens"}
    result["input_plus_output_tokens"] = result["input_tokens"] + result["output_tokens"]
    require(all(isinstance(v, (int, float)) and v >= 0 for v in result.values()), "Bad cost")
    return result


def masks_for(design, case_ids, main_mask):
    rows = [
        {"policy_id": "AR_ONLY", "family": "reference", "selected_case_ids": []},
        {"policy_id": MAIN, "family": "reference", "selected_case_ids": main_mask},
        {"policy_id": ALL, "family": "reference", "selected_case_ids": list(case_ids)},
    ]
    for seed in design["policies"]["random_seeds"]:
        order = sorted(case_ids, key=lambda cid: (digest([design["study"], seed, cid]), cid))
        for count in design["policies"]["selected_case_counts"]:
            rows.append(
                {
                    "policy_id": f"RANDOM_{seed}_K{count}",
                    "family": "random",
                    "seed": seed,
                    "selected_count": count,
                    "order_sha256": digest(order),
                    "selected_case_ids": order[:count],
                }
            )
    for row in rows:
        row["mask_sha256"] = digest(row["selected_case_ids"])
    return rows


class StageBook:
    def __init__(self, output, run_sha, expected_snapshot):
        self.output, self.run_sha, self.snapshot = output, run_sha, expected_snapshot
        self.bindings = {}
        self.cache = {}

    def bound_read(self, path):
        self.bindings[str(path)] = sha(path)
        return read(path)

    def get(self, cid, name, diagnostic):
        key = (cid, name)
        if key not in self.cache:
            path = self.output / "stages_budget_3" / (digest([cid, name]) + ".json")
            saved = self.bound_read(path)
            identity, value = saved["identity"], saved["value"]
            require(
                saved["identity_sha256"] == digest(identity)
                and saved["value_sha256"] == digest(value)
                and identity["run_sha256"] == self.run_sha
                and identity["case_id"] == cid
                and identity["stage"] == name
                and value["stages"] == [name]
                and value["diagnostics"]["input_identity_sha256"] == digest(identity["input"]),
                "Direct stage identity/value mismatch",
            )
            self.cache[key] = value
        value = self.cache[key]
        require(value["diagnostics"] == diagnostic, "Result/stage diagnostics mismatch")
        require(diagnostic["status"] not in {"request_error", "error"}, "Unfinished stage")
        return value

    def cost(self, cid, stage):
        diagnostic = stage["diagnostics"]
        records = diagnostic["request_records"]
        require(len(records) == diagnostic["logical_calls"], "Stage call count mismatch")
        usage = diagnostic["usage"]
        require(usage["calls_without_usage"] == 0, "Stage usage missing")
        totals = dict.fromkeys(COSTS, 0)
        for request in records:
            require(request["status"] == "complete", "Incomplete retained request")
            full_stage = "budget_3/" + request["stage"]
            folder = self.output / "logical_traces" / digest(cid) / digest(full_stage)
            paths = sorted(folder.glob("*.json"))
            require(len(paths) == 1, "Expected exactly one final logical request")
            row = self.bound_read(paths[0])
            body = {k: v for k, v in row.items() if k != "record_sha256"}
            require(
                row["record_sha256"] == digest(body)
                and row["identity_sha256"] == self.run_sha
                and row["status"] == "complete"
                and row["usage"]["usage_complete"]
                and row["metadata"]["case_id"] == cid
                and row["metadata"]["stage"] == full_stage,
                "Logical request identity/hash mismatch",
            )
            physical_path = (
                self.output
                / "physical_traces"
                / digest(cid)
                / digest(full_stage)
                / (row["source_physical_attempt_id"] + ".json")
            )
            physical = self.bound_read(physical_path)
            body = {k: v for k, v in physical.items() if k != "record_sha256"}
            require(
                physical["record_sha256"] == digest(body)
                and physical["status"] == "complete"
                and physical["response_model"] == self.snapshot
                and all(
                    row[k] == physical[k]
                    for k in (
                        "cache_key_sha256",
                        "request_sha256",
                        "response_sha256",
                        "usage",
                        "elapsed_seconds",
                        "metadata",
                        "identity_sha256",
                    )
                ),
                "Logical/physical origin mismatch",
            )
            require(request["model"] == self.snapshot, "Stage response snapshot differs")
            totals["calls"] += 1
            for key in ("input_tokens", "output_tokens", "reasoning_tokens"):
                totals[key] += row["usage"][key]
            totals["elapsed_seconds"] += row["elapsed_seconds"]
        totals["input_plus_output_tokens"] = totals["input_tokens"] + totals["output_tokens"]
        require(
            totals["input_tokens"] == usage["prompt_tokens"]
            and totals["output_tokens"] == usage["completion_tokens"]
            and totals["reasoning_tokens"] == usage["reasoning_tokens"],
            "Stage/logical token usage mismatch",
        )
        return totals


def score_value(score):
    metrics = score["metrics"]
    require(set(metrics) == set(METRICS[:-1]), "Unexpected score metric schema")
    require(
        all(type(metrics[k]) is int and metrics[k] in (0, 1) for k in METRICS[1:4]),
        "Judge dimension is not binary",
    )
    return {**metrics, "judge_mean": sum(metrics[k] for k in METRICS[1:4]) / 3}


def prepare(design, design_path, destination, supplemental):
    campaign = (ROOT / design["source_campaign"]).resolve()
    config = read(campaign / "campaign.json")
    output = Path(config["jobs"][0]["output"])
    data, runtime = Path(config["jobs"][0]["data"]), Path(config["runtime"])
    require(
        not destination.is_relative_to(campaign) and not destination.is_relative_to(data),
        "Output must be outside frozen campaign and data",
    )
    manifest = read(output / "manifest.json")
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    require(run_sha == digest(identity) == design["source_run_identity_sha256"], "Run mismatch")
    require(
        manifest["status"] == "judged" and manifest["scoring_errors"] == [],
        "Source run is not fully scored",
    )
    require(sha(output / "report.json") == design["source_report_sha256"], "Report hash differs")
    require(sha(output / "results.jsonl") == manifest["results_sha256"], "Results hash differs")
    require(sha(output / "scores.jsonl") == manifest["scores_sha256"], "Scores hash differs")
    require(identity["protocol"]["study"] == "direct_revision_ablation_v1", "Wrong study")
    case_ids = identity["case_ids"]
    require(
        len(case_ids) == len(set(case_ids)) == design["population"]["questions"],
        "Case count differs",
    )
    results, answer_hashes = {}, {}
    for row in lines(output / "results.jsonl"):
        key = (row["case_id"], row["arm"])
        require(key not in answer_hashes and row["status"] in COMPLETE, "Duplicate/bad result")
        require(row["answer_sha256"] == digest(row["answer"]), "Answer hash differs")
        answer_hashes[key] = row["answer_sha256"]
        if row["arm"] in {"SC", "PG", MAIN, ALL}:
            results[key] = row
    require(len(answer_hashes) == 17874 and len(results) == 4 * len(case_ids), "Incomplete run")
    main_mask = [
        cid for cid in case_ids if results[cid, MAIN]["diagnostics"]["original_edit_route"]
    ]
    require(len(main_mask) == design["policies"]["main_gate_selected_count"], "Gate count differs")
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "design.json", design, immutable=True)
    masks = masks_for(design, case_ids, main_mask)
    write(destination / "masks.jsonl", masks, immutable=True, jsonl=True)
    # Gold and quality records are first parsed only after the immutable masks exist.
    audit = read(ROOT / design["source_audit"])
    require(
        audit["status"] == "complete" and not audit["failures"] and not audit["pending"],
        "Source independent audit is not complete",
    )
    report = read(output / "report.json")
    require(report["status"] == "complete", "Source report incomplete")
    bindings = {}
    for label, path in {
        "design": design_path,
        "manifest": output / "manifest.json",
        "results": output / "results.jsonl",
        "scores": output / "scores.jsonl",
        "report": output / "report.json",
        "formal_audit": ROOT / design["source_audit"],
        "data_manifest": data / "manifest.json",
        "inputs": data / "inputs.jsonl",
        "targets": data / "targets.jsonl",
        "protocol": runtime / "protocol.json",
    }.items():
        bindings[label] = {"path": str(path.resolve()), "sha256": sha(path)}
    for label in ("manifest", "results", "scores"):
        require(
            bindings[label]["sha256"] == report["source"][label + "_sha256"],
            "Report source binding differs",
        )
    for label in ("inputs", "targets", "protocol"):
        require(bindings[label]["sha256"] == identity[label + "_sha256"], "Input binding differs")
    inputs = {}
    for row in lines(data / "inputs.jsonl"):
        inputs[row["case_id"]] = {"question": row["question"], "group_id": row["group_id"]}
    targets = {row["case_id"]: row for row in lines(data / "targets.jsonl")}
    require(set(inputs) == set(targets) == set(case_ids), "Input/target population differs")
    require(len({v["group_id"] for v in inputs.values()}) == 10, "Group count differs")
    frozen_evaluation = runtime / "src/agents_memory/evaluation.py"
    require(
        sha(frozen_evaluation) == identity["code_sha256"]["src/agents_memory/evaluation.py"],
        "Frozen scoring literals differ",
    )
    prompt_template = literal(frozen_evaluation, "JUDGE_PROMPT")
    refusal_markers = literal(frozen_evaluation, "REFUSAL_MARKERS")
    final_scores = {}
    for row in lines(output / "scores.jsonl"):
        cid, answer_sha = row["case_id"], row["answer_sha256"]
        require(
            answer_hashes[cid, row["arm"]] == answer_sha and row["status"] == "ok",
            "Final score/answer mismatch",
        )
        value = {k: row[k] for k in ("metrics", "reference_abstains", "explanation", "protocol")}
        key = (cid, answer_sha)
        require(key not in final_scores or final_scores[key] == value, "Conflicting cached scores")
        final_scores[key] = value
    extra = {}
    if supplemental:
        bindings["supplemental_scores"] = {"path": str(supplemental), "sha256": sha(supplemental)}
        for row in lines(supplemental):
            require(
                row["run_sha256"] == run_sha and row["value_sha256"] == digest(row["value"]),
                "Supplemental score identity/value mismatch",
            )
            require(row["key"] not in extra, "Duplicate supplemental score")
            extra[row["key"]] = row
    score_bindings, pending, resolved = {}, [], {}

    def resolve_score(cid, answer):
        answer_sha = digest(answer)
        if (cid, answer_sha) in resolved:
            return resolved[cid, answer_sha]
        target, question = targets[cid], inputs[cid]["question"]
        key = digest(
            [cid, question, target, answer, identity["judge_model"], identity["benchmark"]]
        )
        path = output / "score_checkpoints" / (key + ".json")
        saved = read(path) if path.exists() else extra.get(key)
        if saved is None:
            pending.append(
                {
                    "case_id": cid,
                    "answer": answer,
                    "answer_sha256": answer_sha,
                    "key": key,
                    "run_sha256": run_sha,
                    "question": question,
                    "target": target,
                    "judge_model": identity["judge_model"],
                    "judge_response_model": identity["judge_response_model"],
                }
            )
            resolved[cid, answer_sha] = None
            return None
        require(
            saved["key"] == key
            and saved["run_sha256"] == run_sha
            and saved["value_sha256"] == digest(saved["value"]),
            "Score checkpoint mismatch",
        )
        score = saved["value"]
        require(
            (cid, answer_sha) not in final_scores or score == final_scores[cid, answer_sha],
            "Final score/checkpoint mismatch",
        )
        values = score_value(score)
        truth = target["reference"]
        pred_tokens = set(re.findall(r"\w+", answer.lower()))
        true_tokens = set(re.findall(r"\w+", truth.lower()))
        refuses = any(marker in answer.lower() for marker in refusal_markers)
        f1 = (
            2 * len(pred_tokens & true_tokens) / (len(pred_tokens) + len(true_tokens))
            if true_tokens
            else float(not pred_tokens or refuses)
        )
        require(close(values["f1"], f1), "Cached F1 differs from independent word-set score")
        protocol = score["protocol"]
        automatic = not truth.strip() and refuses
        expected_prompt = (
            None
            if automatic
            else prompt_template.format(query=question, expected=truth, retrieved=answer)
        )
        require(
            score["reference_abstains"] is (not truth.strip())
            and protocol["benchmark"] == "locomo"
            and protocol["judge_model"] == identity["judge_model"]
            and protocol["reasoning_effort"] == "none"
            and protocol["max_output_tokens"] == 512
            and protocol["prompt_template_sha256"]
            == hashlib.sha256(prompt_template.encode()).hexdigest()
            and protocol["prompt_sha256"]
            == (hashlib.sha256(expected_prompt.encode()).hexdigest() if expected_prompt else None)
            and protocol["judge_called"] is (not automatic),
            "Score rubric/question/reference/answer identity differs",
        )
        if automatic:
            require(all(values[k] == 1 for k in METRICS[1:]), "Automatic refusal score differs")
        score_bindings[key] = {
            "case_id": cid,
            "answer_sha256": answer_sha,
            "value_sha256": saved["value_sha256"],
            "path": str(path) if path.exists() else str(supplemental),
            "file_sha256": sha(path) if path.exists() else sha(supplemental),
            "in_source_final_scores": (cid, answer_sha) in final_scores,
        }
        resolved[cid, answer_sha] = values
        return values

    stages = StageBook(output, run_sha, identity["protocol"]["reader_response_model"])
    cases = []
    for cid in case_ids:
        main, all_route = results[cid, MAIN], results[cid, ALL]
        md, ad = (
            main["diagnostics"]["stage_diagnostics"],
            all_route["diagnostics"]["stage_diagnostics"],
        )
        require(
            main["diagnostics"]["original_edit_route"]
            is all_route["diagnostics"]["original_edit_route"],
            "Main/all gate differs",
        )
        ar = stages.get(cid, "DIRECT/AR", ad["DIRECT/AR"])
        require(ar == stages.get(cid, "DIRECT/AR", md["DIRECT/AR"]), "AR sharing differs")
        edit_names = [s for s in ad if s.startswith("DIRECT/EDIT/")]
        require(len(edit_names) == 1 and len(ad) == 2, "Unexpected all-route stage inventory")
        edit = stages.get(cid, edit_names[0], ad[edit_names[0]])
        ed = edit["diagnostics"]
        require(
            ed["execution"] == "review"
            and ed["enforce_edit_addition_limits"] is True
            and ed["stage_call_cap"] == 2
            and ed["candidate_sha256"] == digest(ar["answer"]),
            "All-route EDIT policy/input differs",
        )
        require(
            ar["diagnostics"]["stage_call_cap"] == 1
            and ar["diagnostics"]["candidate_sha256"] == digest(results[cid, "PG"]["answer"]),
            "AR source candidate differs",
        )
        require(edit["answer"] == all_route["answer"], "All-route answer differs from EDIT")
        selected = main["diagnostics"]["original_edit_route"]
        require(type(selected) is bool, "Main route is not binary")
        if selected:
            require(
                edit_names[0] in md and stages.get(cid, edit_names[0], md[edit_names[0]]) == edit,
                "Admitted main/all EDIT not exactly shared",
            )
        else:
            require(main["answer"] == ar["answer"], "Unrouted main does not keep AR candidate")
        require(
            main["answer"] == (edit["answer"] if selected else ar["answer"]),
            "Fixed-outcome reconstruction does not reproduce main",
        )
        ar_cost, edit_cost = stages.cost(cid, ar), stages.cost(cid, edit)
        require(
            all(
                close(
                    add_cost(ar_cost, edit_cost)[k], normalized_cost(all_route["reader_usage"])[k]
                )
                for k in COSTS
            ),
            "All-route cost reconstruction differs",
        )
        predicted_cost = add_cost(ar_cost, edit_cost) if selected else ar_cost
        require(
            all(close(predicted_cost[k], normalized_cost(main["reader_usage"])[k]) for k in COSTS),
            "Main cost reconstruction differs",
        )
        require(
            main["upstream_usage"]
            == all_route["upstream_usage"]
            == results[cid, "PG"]["upstream_usage"],
            "Shared upstream cost differs",
        )
        require(main["group_id"] == inputs[cid]["group_id"], "Conversation group differs")
        cases.append(
            {
                "case_id": cid,
                "group_id": main["group_id"],
                "main_selected": selected,
                "off_answer": ar["answer"],
                "on_answer": edit["answer"],
                "off_answer_sha256": digest(ar["answer"]),
                "on_answer_sha256": digest(edit["answer"]),
                "off_metrics": resolve_score(cid, ar["answer"]),
                "on_metrics": resolve_score(cid, edit["answer"]),
                "ar_cost": ar_cost,
                "edit_cost": edit_cost,
                "upstream_cost": normalized_cost(main["upstream_usage"]),
                "ar_stage": "DIRECT/AR",
                "edit_stage": edit_names[0],
                "edit_status": ed["status"],
            }
        )
    write(destination / "pending_judge.jsonl", pending, jsonl=True)
    write(destination / "case_outcomes.jsonl", cases, jsonl=True)
    write(destination / "stage_bindings.json", stages.bindings, immutable=True)
    write(destination / "score_bindings.json", score_bindings)
    (destination / "prepare_evaluator_snapshot.py").write_text(Path(__file__).read_text())
    preparation = {
        "status": "pending_scores" if pending else "ready",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "design_sha256": sha(design_path),
        "evaluator_sha256": sha(__file__),
        "source_bindings": bindings,
        "source_run_identity_sha256": run_sha,
        "cases": len(cases),
        "groups": 10,
        "random_masks": len(masks) - 3,
        "missing_unique_scores": len(pending),
        "new_reader_calls": 0,
        "new_judge_calls_by_this_script": 0,
        "resolved_unique_scores": len(score_bindings),
        "bound_stage_artifacts": len(stages.bindings),
        "artifact_sha256": {
            name: sha(destination / name)
            for name in (
                "design.json",
                "masks.jsonl",
                "case_outcomes.jsonl",
                "stage_bindings.json",
                "score_bindings.json",
                "pending_judge.jsonl",
                "prepare_evaluator_snapshot.py",
            )
        },
    }
    write(destination / "preparation.json", preparation)
    print(
        json.dumps(
            {
                k: preparation[k]
                for k in (
                    "status",
                    "cases",
                    "random_masks",
                    "missing_unique_scores",
                    "resolved_unique_scores",
                )
            }
        ),
        flush=True,
    )
    return preparation


class Statistics:
    def __init__(self, cases, bootstrap):
        self.cases = cases
        self.off = np.array([[r["off_metrics"][m] for m in METRICS] for r in cases])
        self.on = np.array([[r["on_metrics"][m] for m in METRICS] for r in cases])
        self.effect = self.on - self.off
        self.ar = np.array([[r["ar_cost"][k] for k in COSTS] for r in cases])
        self.edit = np.array([[r["edit_cost"][k] for k in COSTS] for r in cases])
        self.upstream = np.array([[r["upstream_cost"][k] for k in COSTS] for r in cases])
        self.groups = sorted({r["group_id"] for r in cases})
        self.group_indices = [
            np.array([i for i, r in enumerate(cases) if r["group_id"] == g]) for g in self.groups
        ]
        self.group_sizes = np.array([len(v) for v in self.group_indices])
        self.main = np.array([r["main_selected"] for r in cases], dtype=float)
        draws, seed, n = bootstrap["draws"], bootstrap["seed"], len(self.groups)
        sampled = np.random.default_rng(seed).integers(0, n, size=(draws, n))
        self.weights = np.zeros((draws, n))
        for column in range(n):
            np.add.at(self.weights, (np.arange(draws), sampled[:, column]), 1)
        self.denominator = self.weights @ self.group_sizes

    def metric_point(self, values):
        result = np.mean(values, axis=0) * 100
        result[0] = np.mean([values[index, 0].mean() for index in self.group_indices]) * 100
        return result

    def intervals(self, values):
        sums = np.array([values[index].sum(axis=0) for index in self.group_indices])
        estimates = (self.weights @ sums) / self.denominator[:, None]
        estimates[:, 0] = (self.weights @ (sums[:, 0] / self.group_sizes)) / len(self.groups)
        return np.percentile(estimates * 100, [2.5, 97.5], axis=0).T

    def cost(self, gate):
        return np.sum(self.ar + gate[:, None] * self.edit, axis=0)

    def policy(self, policy_id, gate, metadata):
        values = self.off + gate[:, None] * self.effect
        deltas = (self.main - gate)[:, None] * self.effect
        point, delta, ci = (
            self.metric_point(values),
            self.metric_point(deltas),
            self.intervals(deltas),
        )
        incremental = self.cost(gate)
        total = incremental + self.upstream.sum(axis=0)
        return {
            "policy_id": policy_id,
            **metadata,
            "selected_cases": float(gate.sum()),
            "coverage": float(gate.mean()),
            "metrics_percent": dict(zip(METRICS, point.tolist())),
            "incremental_reader_usage": dict(zip(COSTS, incremental.tolist())),
            "whole_pipeline_reader_usage": dict(zip(COSTS, total.tolist())),
            "usage_complete": True,
            "main_minus_policy": {
                name: {"delta_pp": float(delta[i]), "ci95_pp": ci[i].tolist()}
                for i, name in enumerate(METRICS)
            },
        }


def bracket_mixture(costs, target):
    values = np.asarray(costs, dtype=float)
    require(np.all(np.diff(values) >= -1e-8), "Nested masks have decreasing cost")
    require(values[0] <= target <= values[-1], "Main cost outside random coverage range")
    exact = np.flatnonzero(np.isclose(values, target, rtol=1e-12, atol=1e-8))
    if len(exact):
        return int(exact[0]), int(exact[0]), 0.0
    hi = int(np.searchsorted(values, target))
    lo = hi - 1
    return lo, hi, float((target - values[lo]) / (values[hi] - values[lo]))


def analyze(design, destination):
    prepared = read(destination / "preparation.json")
    require(prepared["status"] == "ready", "Missing Judge scores; preparation remains pending")
    require(prepared["design_sha256"] == DESIGN_SHA, "Preparation design differs")
    for name, expected in prepared["artifact_sha256"].items():
        require(sha(destination / name) == expected, f"Prepared artifact differs: {name}")
    for item in prepared["source_bindings"].values():
        require(sha(item["path"]) == item["sha256"], "Bound source artifact changed")
    cases, masks = (
        list(lines(destination / "case_outcomes.jsonl")),
        list(lines(destination / "masks.jsonl")),
    )
    case_ids = [r["case_id"] for r in cases]
    require(
        masks == masks_for(design, case_ids, [r["case_id"] for r in cases if r["main_selected"]]),
        "Saved masks do not match predetermined hashes",
    )
    stat = Statistics(cases, design["analysis"]["bootstrap"])
    gates, policies = {}, {}
    for i, mask in enumerate(masks):
        selected = set(mask["selected_case_ids"])
        gate = np.array([cid in selected for cid in case_ids], dtype=float)
        metadata = {k: v for k, v in mask.items() if k not in {"policy_id", "selected_case_ids"}}
        policy_id = mask["policy_id"]
        gates[policy_id] = gate
        policies[policy_id] = stat.policy(policy_id, gate, metadata)
        if (i + 1) % 25 == 0:
            print(
                json.dumps({"completed_policy_statistics": i + 1, "fixed_masks": len(masks)}),
                flush=True,
            )
    report = read(prepared["source_bindings"]["report"]["path"])
    for arm in (MAIN, ALL):
        original = report["by_budget"]["3"]["arms"][arm]
        for metric in METRICS:
            require(
                close(
                    policies[arm]["metrics_percent"][metric],
                    original["metrics"][metric]["value_percent"],
                ),
                "Published metric mismatch",
            )
        for key in COSTS:
            if key != "input_plus_output_tokens":
                require(
                    close(
                        policies[arm]["incremental_reader_usage"][key],
                        original["incremental_reader_usage"]["totals"][key],
                    ),
                    "Published cost mismatch",
                )
    seeds, counts = design["policies"]["random_seeds"], design["policies"]["selected_case_counts"]
    averages, seed_spread, mixtures = [], {}, []
    for count in counts:
        ids = [f"RANDOM_{seed}_K{count}" for seed in seeds]
        gate = np.mean([gates[k] for k in ids], axis=0)
        policy_id = f"RANDOM_MEAN_K{count}"
        row = stat.policy(policy_id, gate, {"family": "equal_seed_mean", "seeds": seeds})
        policies[policy_id] = row
        averages.append(policy_id)
        seed_spread[str(count)] = {}
        for metric in METRICS:
            values = np.array([policies[k]["metrics_percent"][metric] for k in ids])
            seed_spread[str(count)][metric] = {
                "sd": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
    for budget_key in ("calls", "input_plus_output_tokens"):
        main_cost = policies[MAIN]["incremental_reader_usage"][budget_key]
        mixture_gates = []
        for seed in seeds:
            ids = [f"RANDOM_{seed}_K{count}" for count in counts]
            recorded_costs = [policies[k]["incremental_reader_usage"][budget_key] for k in ids]
            lo, hi, weight = bracket_mixture(recorded_costs, main_cost)
            gate = (1 - weight) * gates[ids[lo]] + weight * gates[ids[hi]]
            policy_id = f"MATCHED_EXPECTED_{budget_key.upper()}_{seed}"
            row = stat.policy(
                policy_id,
                gate,
                {
                    "family": "matched_expected_cost_mixture",
                    "seed": seed,
                    "matched_cost_field": budget_key,
                    "target_main_cost": main_cost,
                    "lower_policy": ids[lo],
                    "upper_policy": ids[hi],
                    "upper_weight": weight,
                    "interpretation": (
                        "Expected mixture outcome and cost; not a realized exact-budget run."
                    ),
                },
            )
            require(
                close(row["incremental_reader_usage"][budget_key], main_cost),
                "Mixture cost mismatch",
            )
            policies[policy_id] = row
            mixture_gates.append(gate)
        policy_id = f"MATCHED_EXPECTED_{budget_key.upper()}_MEAN"
        row = stat.policy(
            policy_id,
            np.mean(mixture_gates, axis=0),
            {
                "family": "matched_expected_cost_equal_seed_mean",
                "seeds": seeds,
                "matched_cost_field": budget_key,
                "target_main_cost": main_cost,
                "interpretation": (
                    "Expected mixture outcome and cost; not a realized exact-budget run."
                ),
            },
        )
        require(
            close(row["incremental_reader_usage"][budget_key], main_cost),
            "Mean mixture cost mismatch",
        )
        policies[policy_id] = row
        mixtures.append(policy_id)
    write(destination / "policy_results.jsonl", list(policies.values()), jsonl=True)
    summary = {
        "schema_version": 1,
        "status": "complete",
        "study": design["study"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design_sha256": DESIGN_SHA,
        "evaluator_sha256": sha(__file__),
        "source_run_identity_sha256": prepared["source_run_identity_sha256"],
        "source_bindings": prepared["source_bindings"],
        "questions": len(cases),
        "conversation_groups": len(stat.groups),
        "fixed_masks": len(masks),
        "random_seeds": seeds,
        "coverage_counts": counts,
        "policy_statistics": len(policies),
        "reference_policies": {k: policies[k] for k in ("AR_ONLY", MAIN, ALL)},
        "random_seed_means": [policies[k] for k in averages],
        "descriptive_seed_spread": seed_spread,
        "matched_expected_cost_means": [policies[k] for k in mixtures],
        "primary_comparisons": {k: policies[k] for k in ("RANDOM_MEAN_K877", *mixtures)},
        "shared_upstream_usage": dict(zip(COSTS, stat.upstream.sum(axis=0).tolist())),
        "fixed_ar_usage": dict(zip(COSTS, stat.ar.sum(axis=0).tolist())),
        "bootstrap": design["analysis"]["bootstrap"],
        "inference_scope": design["analysis"]["seed_variation"],
        "new_reader_calls": 0,
        "new_judge_calls_by_this_script": 0,
        "missing_unique_scores": prepared["missing_unique_scores"],
        "artifact_sha256": {
            **prepared["artifact_sha256"],
            "policy_results.jsonl": sha(destination / "policy_results.jsonl"),
            "preparation.json": sha(destination / "preparation.json"),
        },
        "scope": design["population"]["exposure"],
    }
    write(destination / "summary.json", summary)
    write_summary(destination, summary)
    (destination / "evaluator_snapshot.py").write_text(Path(__file__).read_text())
    artifact_manifest(destination)
    print(
        json.dumps(
            {
                "status": "complete",
                "policies": len(policies),
                "summary": str(destination / "summary.json"),
                "figure_phase": "Run plot using an environment with matplotlib",
            }
        ),
        flush=True,
    )
    return summary


def artifact_manifest(destination):
    write(
        destination / "artifact_manifest.json",
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": {
                p.name: sha(p)
                for p in sorted(destination.iterdir())
                if p.is_file() and p.name != "artifact_manifest.json"
            },
        },
    )


def interval_text(row, metric):
    v = row["main_minus_policy"][metric]
    return f"{v['delta_pp']:+.2f} [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]"


def write_summary(destination, summary):
    rows = [summary["reference_policies"][k] for k in ("AR_ONLY", MAIN, ALL)]
    rows += summary["random_seed_means"] + summary["matched_expected_cost_means"]
    text = [
        "# Routing policies on fixed AR/EDIT outputs",
        "",
        "**COMPLETE.** 1,986 questions, 10 previously exposed LoCoMo conversations. "
        "No new Reader calls; every required answer uses an identity-checked existing score.",
        "",
        "This is a retrospective routing-policy evaluation conditional on fixed model outputs. "
        "Selected questions use the exact DIRECT_NO_ROUTE EDIT outcome, "
        "retaining all quality guards; "
        "unselected questions keep the AR-stage candidate. "
        "Every policy pays the same AR and SC/PG costs.",
        "",
        "Twenty predeclared hash seeds and seven nested coverage counts were retained. "
        "Masks depend only on case IDs, fixed seeds and K, and were saved before parsing "
        "score records or reference targets. Earlier file-byte reads computed source-binding "
        "hashes without parsing score or target values. "
        "No seed, coverage, case or outcome was selected for favorable quality.",
        "",
        "F1 is conversation-macro; Judge mean is the question-average of three binary dimensions. "
        "All percentages and paired whole-conversation 95% intervals use the frozen rubric. "
        "The 50,000 bootstrap draws use seed 20261111; intervals are exploratory and unadjusted, "
        "conditional on the fixed outputs, masks and full-population cost-mixing weights. "
        "They do not measure model regeneration or re-estimate mixing weights per bootstrap draw.",
        "",
        "| Policy | Selected cases | F1 | Judge mean | Additional calls | Whole-pipeline calls | "
        "Additional input + output tokens | Main - policy F1 [95% CI] | "
        "Main - policy Judge [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        m, c, full = (
            row["metrics_percent"],
            row["incremental_reader_usage"],
            row["whole_pipeline_reader_usage"],
        )
        text.append(
            f"| {row['policy_id']} | {row['selected_cases']:.2f} | {m['f1']:.2f} | "
            f"{m['judge_mean']:.2f} | {c['calls']:.2f} | {full['calls']:.2f} | "
            f"{c['input_plus_output_tokens']:,.2f} | {interval_text(row, 'f1')} | "
            f"{interval_text(row, 'judge_mean')} |"
        )
    main = summary["reference_policies"][MAIN]
    matched = summary["primary_comparisons"]["MATCHED_EXPECTED_CALLS_MEAN"]
    matched_tokens = summary["primary_comparisons"][
        "MATCHED_EXPECTED_INPUT_PLUS_OUTPUT_TOKENS_MEAN"
    ]
    text += [
        "",
        "## Recorded findings",
        "",
        "At matched expected additional call cost "
        f"({main['incremental_reader_usage']['calls']:.0f} "
        f"calls), the existing selective gate scores {main['metrics_percent']['f1']:.2f} F1 / "
        f"{main['metrics_percent']['judge_mean']:.2f} Judge versus "
        f"{matched['metrics_percent']['f1']:.2f} / {matched['metrics_percent']['judge_mean']:.2f} "
        f"for the random mixture. Main-minus-random differences are "
        f"{interval_text(matched, 'f1')} F1 and "
        f"{interval_text(matched, 'judge_mean')} Judge percentage points.",
        "",
        "At matched expected input-plus-output token cost, the corresponding differences are "
        f"{interval_text(matched_tokens, 'f1')} F1 and "
        f"{interval_text(matched_tokens, 'judge_mean')} Judge percentage points. "
        "These comparisons isolate gate selection conditional on unchanged "
        "per-case editing outcomes. "
        "They do not test source constraints or minimal editing as separate causal factors.",
        "",
        "The all-routed policy still has a higher overall Judge point estimate than the existing "
        "gate and uses more calls. This study therefore compares the gate against random selection "
        "at a given expected budget; it does not establish uniformly higher quality than editing "
        "every eligible question.",
    ]
    text += [
        "",
        "Equal coverage does not imply equal consumed calls or tokens. Matched-cost rows "
        "mix the adjacent predeclared coverage masks at weights derived exclusively from their "
        "recorded costs. They match **expected** cost, not each realized run's exact expenditure. "
        "Input-plus-output tokens are unweighted measurements, not currency prices; reasoning "
        "tokens are already included within output tokens.",
        "",
        "All 20 seed-specific results, every mask and both cost-mixing endpoint/weight records are "
        "in `policy_results.jsonl` and `masks.jsonl`; seed SD/min/max are reported separately in "
        "`summary.json`. The figures show every seed rather than a selected best seed.",
        "",
        "Costs are reconstructed successful logical work, not the historical experiment's "
        "physical bill or new wall-clock speedups. Historical failed requests are not charged "
        "again. This study retains AR and cannot be relabeled as an evaluation of rerouting "
        "the proposed no-AR variant.",
        "",
        "Source bindings, exact stage and scoring-checkpoint hashes, design and evaluator snapshot "
        "are retained locally. The frozen source campaign was not modified.",
        "",
    ]
    (destination / "SUMMARY.md").write_text("\n".join(text), encoding="utf-8")


def render_plot(destination, summary, policies):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), constrained_layout=True)
    for column, (cost_key, label, scale) in enumerate(
        (
            ("calls", "Additional Reader calls", 1),
            ("input_plus_output_tokens", "Additional Reader input + output tokens (millions)", 1e6),
        )
    ):
        for row_index, metric in enumerate(("f1", "judge_mean")):
            ax = axes[row_index, column]
            for seed in summary["random_seeds"]:
                points = [policies[f"RANDOM_{seed}_K{k}"] for k in summary["coverage_counts"]]
                ax.plot(
                    [r["incremental_reader_usage"][cost_key] / scale for r in points],
                    [r["metrics_percent"][metric] for r in points],
                    color="#9badc3",
                    alpha=0.30,
                    lw=0.7,
                )
            means = summary["random_seed_means"]
            ax.plot(
                [r["incremental_reader_usage"][cost_key] / scale for r in means],
                [r["metrics_percent"][metric] for r in means],
                color="#376697",
                lw=1.8,
                marker="o",
                markersize=3,
                label="Random routing: mean of 20 seeds",
            )
            for name, marker, color, title in (
                (MAIN, "*", "#ad392a", "Existing selective gate"),
                (ALL, "s", "#273444", "All routed (quality guards retained)"),
            ):
                point = policies[name]
                ax.scatter(
                    point["incremental_reader_usage"][cost_key] / scale,
                    point["metrics_percent"][metric],
                    marker=marker,
                    s=100 if name == MAIN else 28,
                    color=color,
                    zorder=5,
                    label=title,
                )
            ax.set_xlabel(label)
            ax.set_ylabel("Conversation-macro F1 (%)" if metric == "f1" else "Judge mean (%)")
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Routing on fixed LoCoMo AR/EDIT outcomes", fontsize=12)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(destination / ("quality_cost." + suffix), dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "analyze", "plot", "all"))
    parser.add_argument(
        "--design",
        type=Path,
        default=ROOT / "experiments/evimem_routing_fixed_outputs_20261111.json",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--supplemental-scores", type=Path)
    args = parser.parse_args()
    require(sha(args.design) == DESIGN_SHA, "Design differs from reviewed frozen SHA256")
    design = read(args.design)
    require(design["design_status"] == "frozen_before_execution", "Design is not frozen")
    destination = (args.output or ROOT / design["outputs"]["directory"]).resolve()
    if args.phase in {"prepare", "all"}:
        prepared = prepare(design, args.design.resolve(), destination, args.supplemental_scores)
        if prepared["status"] != "ready":
            return 2
    if args.phase in {"analyze", "all"}:
        analyze(design, destination)
    if args.phase in {"plot", "all"}:
        summary = read(destination / "summary.json")
        require(summary["status"] == "complete", "Analysis is not complete")
        require(
            sha(destination / "policy_results.jsonl")
            == summary["artifact_sha256"]["policy_results.jsonl"],
            "Policy results differ",
        )
        policies = {row["policy_id"]: row for row in lines(destination / "policy_results.jsonl")}
        render_plot(destination, summary, policies)
        artifact_manifest(destination)
        print(json.dumps({"figures": "complete", "directory": str(destination)}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, AssertionError) as exc:
        print(f"Offline routing evaluation stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
