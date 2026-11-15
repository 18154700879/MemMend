#!/usr/bin/env python3
"""Correct the final-answer scoring interface without changing generated outputs."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_evimem_trajectory_transfer as analysis  # noqa: E402
import score_evimem_trajectory_transfer as original  # noqa: E402

from agents_memory import evimem_trajectory_scoring as native_scoring  # noqa: E402
from agents_memory.checkpoint import atomic_write_json, content_hash  # noqa: E402
from agents_memory.evimem_validation_transport import (  # noqa: E402
    make_client,
    write_physical_usage,
)

generation = original.generation
CODE_FILES = (
    *original.CODE_FILES,
    "scripts/canonicalize_evimem_trajectory_scores.py",
    "scripts/analyze_evimem_trajectory_transfer.py",
)
CORRECTION = {
    "name": "trajectory_native_final_extraction_v1",
    "normalization": (
        "Apply original native extract_boxed_answer exactly once to every frozen generated answer. "
        "Do not strip other LaTeX, rewrite text, or regenerate answers."
    ),
    "reason": (
        "Patch/rewrite answers retained boxed wrappers while other arms had extracted answers; "
        "the old scorer wrapped them again. Correct the registered uniform final-answer interface."
    ),
    "old_analysis_status": (
        "superseded_by_canonical_scoring; retain every original artifact unchanged"
    ),
    "reuse": (
        "Only a same-case, same-target, exact graded-answer old checkpoint whose native result, "
        "exact request/settings, response, logical trace and physical origin are verified "
        "may be reused."
    ),
    "cost": (
        "All original generation fields and costs remain unchanged. New Judge requests are "
        "accounted separately; reused judgments retain their original physical provenance "
        "and incur no new calls."
    ),
    "judgment": (
        "Use the unchanged native grader and original frozen scoring adapter, model, settings "
        "and bounded response retry policy."
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def output_dir(run):
    return Path(run).resolve() / "evaluation_canonical"


def source_context(run):
    """Read original artifacts without calling any original export/replay writer."""
    run = Path(run).resolve()
    gm, gp = read(run / "manifest.json"), read(run / "progress.json")
    sm, sp = read(run / "evaluation/manifest.json"), read(run / "evaluation/progress.json")
    require(gm["identity_sha256"] == content_hash(gm["identity"]), "generation_identity_changed")
    require(
        sm["identity_sha256"] == content_hash(sm["identity"]), "original_scoring_identity_changed"
    )
    require(
        gp["status"] == "complete" and gp["identity_sha256"] == gm["identity_sha256"],
        "generation_incomplete",
    )
    require(
        sp["status"] == "complete"
        and sp["complete"] is True
        and sp["identity_sha256"] == sm["identity_sha256"],
        "original_scoring_incomplete",
    )
    require(
        sm["generation_identity_sha256"]
        == sm["identity"]["generation_identity_sha256"]
        == gm["identity_sha256"],
        "original_generation_binding_changed",
    )
    require(
        generation.file_sha(run / "results.jsonl")
        == gp["results_sha256"]
        == sm["identity"]["generation_results_sha256"],
        "generation_results_changed",
    )
    require(
        generation.file_sha(run / "evaluation/results_scored.jsonl") == sp["results_scored_sha256"],
        "original_scored_results_changed",
    )
    for path, expected in sm["identity"]["source_sha256"].items():
        require(generation.file_sha(ROOT / path) == expected, "original_frozen_source_changed")
    native = native_scoring.native_module()
    require(
        sm["identity"]["native_grader_sha256"] == native_scoring.NATIVE_SHA256,
        "native_grader_changed",
    )
    data = Path(gm["data"])
    dm = read(data / "manifest.json")
    require(
        generation.file_sha(data / "manifest.json") == gm["identity"]["data_manifest_sha256"],
        "data_manifest_changed",
    )
    require(
        generation.file_sha(data / "inputs.jsonl")
        == gm["identity"]["inputs_sha256"]
        == dm["inputs_sha256"],
        "inference_inputs_changed",
    )
    require(
        generation.file_sha(data / "targets.jsonl")
        == dm["targets_sha256"]
        == sm["identity"]["targets_sha256"],
        "targets_changed",
    )
    target_rows = generation.read_jsonl(data / "targets.jsonl")
    targets = {r["case_id"]: r for r in target_rows}
    cases = gm["identity"]["case_ids"]
    require(
        len(cases) == len(set(cases)) == len(target_rows) == len(targets) == 451
        and set(cases) == set(targets),
        "canonical_requires_all451",
    )
    rows = generation.read_jsonl(run / "evaluation/results_scored.jsonl")
    raw_rows = generation.read_jsonl(run / "results.jsonl")
    expected = {(c, a) for c in cases for a in generation.method.ARMS}
    raw = {(r["case_id"], r["arm"]): r for r in raw_rows}
    scored = {(r["case_id"], r["arm"]): r for r in rows}
    require(
        len(rows) == len(raw_rows) == len(raw) == len(scored) == len(expected)
        and set(raw) == set(scored) == expected,
        "original_cell_coverage_changed",
    )
    previous = {}
    for pair, row in scored.items():
        require(
            row["status"] == "complete" and type(row["correct"]) is bool, "original_incomplete_cell"
        )
        require(
            all(row.get(k) == v for k, v in raw[pair].items()),
            "original_scoring_changed_generation",
        )
        require(
            row["scoring_identity_sha256"] == sm["identity_sha256"], "original_row_identity_changed"
        )
        target = targets[row["case_id"]]
        require(
            row["score_key"] == original.score_key(row, target, sm), "original_score_key_changed"
        )
        key = row["case_id"], row["answer"]
        require(
            key not in previous or previous[key]["score_key"] == row["score_key"],
            "ambiguous_original_answer",
        )
        previous[key] = row
    normalized = {pair: native.extract_boxed_answer(row["answer"]) for pair, row in raw.items()}
    require(
        all(isinstance(a, str) and a.strip() for a in normalized.values()),
        "empty_native_final_answer",
    )
    return {
        "run": run,
        "gm": gm,
        "gp": gp,
        "sm": sm,
        "sp": sp,
        "data": data,
        "targets": targets,
        "cases": cases,
        "raw": raw,
        "old_rows": scored,
        "previous": previous,
        "normalized": normalized,
    }


def plans(context):
    out = {}
    for pair, answer in context["normalized"].items():
        cid = pair[0]
        target = context["targets"][cid]
        key = content_hash([cid, answer, target])
        if key in out:
            continue
        name = target["eval_name"]
        require(
            name == native_scoring.native_module().eval_name(target["eval_function"]),
            "target_eval_name_changed",
        )
        old = context["previous"].get((cid, answer))
        kind = (
            "native_rules_recomputed"
            if name in native_scoring.RULE_NAMES
            else "equivalent_prior_judgment"
            if old is not None
            else "new_judgment"
        )
        require(
            name in native_scoring.RULE_NAMES | native_scoring.LLM_NAMES, "unknown_native_metric"
        )
        plan = {
            "case_id": cid,
            "graded_answer": answer,
            "graded_answer_sha256": content_hash(answer),
            "target_sha256": content_hash(target),
            "kind": kind,
        }
        if kind == "equivalent_prior_judgment":
            plan["prior_score_key"] = old["score_key"]
            plan["prior_checkpoint_sha256"] = generation.file_sha(
                original.checkpoint_path(context["run"] / "evaluation", old["score_key"])
            )
        out[key] = plan
    return out


def make_identity(context, plan):
    normalized = [
        {
            "case_id": c,
            "arm": a,
            "generated_answer_sha256": context["raw"][c, a]["answer_sha256"],
            "graded_answer_sha256": content_hash(context["normalized"][c, a]),
        }
        for c, a in sorted(context["raw"])
    ]
    return {
        "study": "canonical_native_lmev2_trajectory_scoring_v1",
        "generation_identity_sha256": context["gm"]["identity_sha256"],
        "generation_results_sha256": context["gp"]["results_sha256"],
        "original_scoring_identity_sha256": context["sm"]["identity_sha256"],
        "original_scored_results_sha256": context["sp"]["results_scored_sha256"],
        "inputs_sha256": context["gm"]["identity"]["inputs_sha256"],
        "targets_sha256": context["sm"]["identity"]["targets_sha256"],
        "protocol": context["sm"]["identity"]["protocol"],
        "correction_protocol": CORRECTION,
        "normalization_map_sha256": content_hash(normalized),
        "score_plan_sha256": content_hash(plan),
        "source_sha256": {p: generation.file_sha(ROOT / p) for p in CODE_FILES},
        "native_grader_sha256": native_scoring.NATIVE_SHA256,
    }


def manifest_for(context, plan):
    identity = make_identity(context, plan)
    return {
        "schema_version": 1,
        "identity": identity,
        "identity_sha256": content_hash(identity),
        "generation_identity_sha256": context["gm"]["identity_sha256"],
        "run": str(context["run"]),
    }


def job_key(manifest, plan, target):
    return content_hash(
        [manifest["identity_sha256"], plan["case_id"], plan["graded_answer"], target]
    )


def jobs(context, manifest, plan):
    return {job_key(manifest, p, context["targets"][p["case_id"]]): p for p in plan.values()}


def recorded_score(directory, manifest, key, cid, answer, target):
    """Pure read-only replay: never reconstruct a missing logical trace."""
    protocol = original.judge_protocol(manifest)
    requests = []

    def factory(attempt):
        def create(**request):
            request.pop("timeout", None)
            stage = f"NATIVE_SCORE/{key}/attempt_{attempt}"
            completion = generation.checked_completion(
                directory, manifest["identity_sha256"], cid, stage, request, protocol
            )
            requests.append(
                {
                    "stage": stage,
                    **{
                        k: completion[k]
                        for k in (
                            "request_sha256",
                            "cache_key_sha256",
                            "response_sha256",
                            "physical_attempt_id",
                        )
                    },
                }
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=completion["finish_reason"],
                        message=SimpleNamespace(
                            content=completion["text"], refusal=completion["refusal"]
                        ),
                    )
                ]
            )

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    result = native_scoring.score_answer(
        target["question"],
        answer,
        target["answer_gold"],
        target["eval_function"],
        factory,
        model=protocol["reader_model"],
        reasoning_effort=protocol["reasoning_effort"],
        max_output_tokens=protocol["max_output_tokens"],
    )
    return result, requests


def verified_prior(context, plan):
    key, cid = plan["prior_score_key"], plan["case_id"]
    directory = context["run"] / "evaluation"
    path = original.checkpoint_path(directory, key)
    require(
        generation.file_sha(path) == plan["prior_checkpoint_sha256"], "prior_checkpoint_changed"
    )
    saved = read(path)
    target = context["targets"][cid]
    require(
        saved["status"] == "complete"
        and saved["score_key"] == key
        and saved["identity_sha256"] == context["sm"]["identity_sha256"]
        and saved["case_id"] == cid,
        "prior_checkpoint_identity_changed",
    )
    require(
        saved["answer_sha256"] == plan["graded_answer_sha256"]
        and saved["target_sha256"] == content_hash(target),
        "prior_checkpoint_input_changed",
    )
    require(
        saved["result_sha256"] == content_hash(saved["result"]), "prior_checkpoint_result_changed"
    )
    result, requests = recorded_score(
        directory, context["sm"], key, cid, plan["graded_answer"], target
    )
    require(result == saved["result"], "prior_result_differs_from_exact_recorded_request")
    old = context["previous"][cid, plan["graded_answer"]]
    require(old["correct"] == result["correct"], "prior_export_label_changed")
    return result, {
        "kind": "equivalent_prior_judgment",
        "original_scoring_identity_sha256": context["sm"]["identity_sha256"],
        "prior_score_key": key,
        "prior_checkpoint_sha256": plan["prior_checkpoint_sha256"],
        "requests": requests,
    }


def compute(context, manifest, key, plan, base=None):
    target = context["targets"][plan["case_id"]]
    if plan["kind"] == "equivalent_prior_judgment":
        return verified_prior(context, plan)
    if plan["kind"] == "native_rules_recomputed":
        result = native_scoring.score_answer(
            target["question"],
            plan["graded_answer"],
            target["answer_gold"],
            target["eval_function"],
        )
        return result, {"kind": "native_rules_recomputed", "requests": []}
    output = output_dir(context["run"])
    if base is not None:
        original.compute(
            output,
            manifest,
            key,
            {"case_id": plan["case_id"], "answer": plan["graded_answer"]},
            target,
            base,
        )
    result, requests = recorded_score(
        output, manifest, key, plan["case_id"], plan["graded_answer"], target
    )
    return result, {
        "kind": "new_judgment",
        "scoring_identity_sha256": manifest["identity_sha256"],
        "requests": requests,
    }


def checkpoint_record(manifest, key, plan, result, origin):
    return {
        "schema_version": 1,
        "status": "complete",
        "identity_sha256": manifest["identity_sha256"],
        "score_key": key,
        "case_id": plan["case_id"],
        "graded_answer_sha256": plan["graded_answer_sha256"],
        "target_sha256": plan["target_sha256"],
        "result": result,
        "result_sha256": content_hash(result),
        "origin": origin,
    }


def checked_score(context, manifest, key, plan):
    path = original.checkpoint_path(output_dir(context["run"]), key)
    saved = read(path)
    result, origin = compute(context, manifest, key, plan)
    require(
        saved == checkpoint_record(manifest, key, plan, result, origin),
        "canonical_checkpoint_changed",
    )
    return saved


def run_job(context, manifest, key, plan, base=None):
    path = original.checkpoint_path(output_dir(context["run"]), key)
    if path.exists():
        return checked_score(context, manifest, key, plan)
    result, origin = compute(context, manifest, key, plan, base)
    saved = checkpoint_record(manifest, key, plan, result, origin)
    atomic_write_json(path, saved)
    return saved


def load(run):
    context = source_context(run)
    plan = plans(context)
    manifest = read(output_dir(run) / "manifest.json")
    require(manifest == manifest_for(context, plan), "canonical_identity_changed")
    return context, manifest, plan


def prepare(run):
    output = output_dir(run)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".canonical.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        context = source_context(run)
        plan = plans(context)
        manifest = manifest_for(context, plan)
        path = output / "manifest.json"
        if path.exists():
            require(read(path) == manifest, "different_existing_canonical_identity")
        else:
            require(
                not any(p.name != ".canonical.lock" for p in output.iterdir()),
                "canonical_output_must_start_empty",
            )
        # Verify every proposed reuse before freezing the correction identity.
        for p in plan.values():
            if p["kind"] == "equivalent_prior_judgment":
                verified_prior(context, p)
        atomic_write_json(path, manifest)
        changed = Counter(
            a
            for (c, a), answer in context["normalized"].items()
            if answer != context["raw"][c, a]["answer"]
        )
        record = {
            "status": "prepared",
            "identity_sha256": manifest["identity_sha256"],
            "expected_rows": len(context["raw"]),
            "unique_scores": len(plan),
            "score_sources": dict(Counter(p["kind"] for p in plan.values())),
            "normalization_changed_rows": sum(changed.values()),
            "changed_rows_by_arm": dict(changed),
            "supersedes": {
                "original_scoring_identity_sha256": context["sm"]["identity_sha256"],
                "original_analysis_status": "superseded_by_canonical_scoring",
                "old_files_retained": True,
            },
            "new_judge_cases": sorted(
                p["case_id"] for p in plan.values() if p["kind"] == "new_judgment"
            ),
        }
        atomic_write_json(output / "correction_record.json", record)
        return record


def export(context, manifest, plan):
    output = output_dir(context["run"])
    all_jobs = jobs(context, manifest, plan)
    scores = {
        k: checked_score(context, manifest, k, p)
        for k, p in all_jobs.items()
        if original.checkpoint_path(output, k).exists()
    }
    rows = []
    for pair, raw in context["raw"].items():
        cid, arm = pair
        answer = context["normalized"][pair]
        target = context["targets"][cid]
        key = content_hash([manifest["identity_sha256"], cid, answer, target])
        if key not in scores:
            continue
        score, old = scores[key], context["old_rows"][pair]
        rows.append(
            {
                **raw,
                "graded_answer": answer,
                "graded_answer_sha256": content_hash(answer),
                "graded_canonical_response": score["result"]["canonical_response"],
                "normalization_changed": answer != raw["answer"],
                "correct": score["result"]["correct"],
                "score_key": key,
                "is_unknown": score["result"]["is_unknown"],
                "category": target["category"],
                "question_type": target["question_type"],
                "eval_name": target["eval_name"],
                "is_abstention_problem": target["is_abstention_problem"],
                "scoring_identity_sha256": manifest["identity_sha256"],
                "original_scoring": {
                    "identity_sha256": context["sm"]["identity_sha256"],
                    "score_key": old["score_key"],
                    "correct": old["correct"],
                },
                "score_origin": score["origin"],
            }
        )
    path = output / "results_scored.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)
    deltas = correction_deltas(rows)
    atomic_write_json(
        output / "correction_deltas.json",
        {
            "status": "complete" if len(rows) == len(context["raw"]) else "pending",
            "expected_rows": len(context["raw"]),
            "compared_rows": len(rows),
            "original_scoring_identity_sha256": context["sm"]["identity_sha256"],
            "canonical_scoring_identity_sha256": manifest["identity_sha256"],
            "original_analysis_status": "superseded_by_canonical_scoring",
            "per_arm": deltas,
        },
    )
    result = {
        "status": "complete" if len(rows) == len(context["raw"]) else "pending",
        "complete": len(rows) == len(context["raw"]),
        "identity_sha256": manifest["identity_sha256"],
        "generation_identity_sha256": context["gm"]["identity_sha256"],
        "expected_rows": len(context["raw"]),
        "scored_rows": len(rows),
        "unique_scores": len(scores),
        "expected_unique_scores": len(all_jobs),
        "results_scored_sha256": generation.file_sha(path),
        "score_sources": dict(Counter(s["origin"]["kind"] for s in scores.values())),
        "new_judge_physical_usage": generation._nullable_usage(write_physical_usage(output)),
        "original_judge_physical_usage": context["sp"]["physical_usage"],
        "original_analysis_status": "superseded_by_canonical_scoring",
        "correction_deltas_sha256": generation.file_sha(output / "correction_deltas.json"),
    }
    atomic_write_json(output / "progress.json", result)
    return result


def correction_deltas(rows):
    result = {}
    for arm in generation.method.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        wins = [
            r["case_id"] for r in group if not r["original_scoring"]["correct"] and r["correct"]
        ]
        losses = [
            r["case_id"] for r in group if r["original_scoring"]["correct"] and not r["correct"]
        ]
        result[arm] = {
            "compared_rows": len(group),
            "old_correct": sum(r["original_scoring"]["correct"] for r in group),
            "canonical_correct": sum(r["correct"] for r in group),
            "normalization_changed_rows": sum(r["normalization_changed"] for r in group),
            "wrong_to_correct": len(wins),
            "correct_to_wrong": len(losses),
            "net_correct_change": len(wins) - len(losses),
            "wrong_to_correct_case_ids": sorted(wins),
            "correct_to_wrong_case_ids": sorted(losses),
        }
    return result


def run_scores(run, workers=4, rpm=30, bootstrap_gateway=False):
    require(
        type(workers) is int and 1 <= workers <= 16 and math.isfinite(rpm) and 0 < rpm <= 100,
        "invalid_worker_or_rpm_settings",
    )
    output = output_dir(run)
    with (output / ".canonical.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        context, manifest, plan = load(run)
        pending = []
        for key, p in jobs(context, manifest, plan).items():
            if original.checkpoint_path(output, key).exists():
                checked_score(context, manifest, key, p)
            else:
                pending.append((key, p))
        needs_api = any(p["kind"] == "new_judgment" for _, p in pending)
        if needs_api and bootstrap_gateway:
            from evimem_gateway_runtime import bootstrap

            bootstrap()
        base = (
            make_client("evaluator", manifest["identity"]["protocol"]["model"], rpm)
            if needs_api
            else None
        )
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_job, context, manifest, k, p, base): k for k, p in pending}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    failures.append(
                        {"score_key": futures[future], "error_type": type(exc).__name__}
                    )
        result = export(context, manifest, plan)
        result["failures"] = failures
        atomic_write_json(output / "progress.json", result)
        return result


def analysis_projection(rows):
    bases = {r["case_id"]: r["graded_answer_sha256"] for r in rows if r["arm"] == "BASE"}
    return [
        {
            **r,
            "generated_answer": r["answer"],
            "generated_answer_sha256": r["answer_sha256"],
            "generated_canonical_response": r["canonical_response"],
            "generated_baseline_answer_sha256": r["baseline_answer_sha256"],
            "answer": r["graded_answer"],
            "answer_sha256": r["graded_answer_sha256"],
            "canonical_response": r["graded_canonical_response"],
            "baseline_answer_sha256": bases[r["case_id"]],
        }
        for r in rows
    ]


def analyze(run, output):
    output = Path(output).resolve()
    require(not output.exists(), "analysis_output_must_be_new")
    with (output_dir(run) / ".canonical.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        context, manifest, plan = load(run)
        progress = export(context, manifest, plan)
        require(progress["complete"], "canonical_scoring_incomplete")
        stored = generation.read_jsonl(output_dir(run) / "results_scored.jsonl")
        rows = analysis_projection(stored)
        empty = {}
        with (context["data"] / "inputs.jsonl").open() as stream:
            for line in stream:
                packet = json.loads(line)
                empty[packet["case_id"]] = not packet["memory_context"]
        summary = analysis.summarize(rows, context["cases"], context["targets"], empty)
        summary["provenance"] = {
            "run": str(context["run"]),
            "canonical_scoring_identity_sha256": manifest["identity_sha256"],
            "canonical_results_scored_sha256": progress["results_scored_sha256"],
            "generation_identity_sha256": context["gm"]["identity_sha256"],
            "correction_protocol": CORRECTION,
            "original_analysis_status": "superseded_by_canonical_scoring",
            "correction_script_sha256": generation.file_sha(__file__),
        }
        summary["physical_usage"] = {
            "reader": context["gp"]["physical_usage"],
            "original_judge": context["sp"]["physical_usage"],
            "additional_canonical_judge": progress["new_judge_physical_usage"],
        }
        summary["canonical_correction"] = read(output_dir(run) / "correction_record.json")
        summary["correction_deltas"] = read(output_dir(run) / "correction_deltas.json")
        output.mkdir(parents=True)
        atomic_write_json(output / "summary.json", summary)
        with (output / "analysis_projection.jsonl").open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        explanation = (
            "Scoring correction: apply the unchanged native boxed-answer extractor exactly once "
            "to every frozen arm answer. Generated answers and costs are retained; the original "
            "unnormalized analysis is superseded. This report uses the corrected final-answer "
            "interface.\n\n"
        )
        (output / "SUMMARY.md").write_text(explanation + analysis.render_markdown(summary))
        analysis.plot_quality_cost(summary, output / "quality_cost.svg")
        return {
            "status": "complete",
            "output": str(output),
            "cases": len(context["cases"]),
            "main_correct": summary["operating_points"]["SELECTIVE_PATCH"]["correct"],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "export", "status", "analyze"):
        command = sub.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        if name == "run":
            command.add_argument("--workers", type=int, default=4)
            command.add_argument("--rpm", type=float, default=30)
            command.add_argument("--bootstrap-gateway", action="store_true")
        if name == "analyze":
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.run)
    elif args.command == "run":
        result = run_scores(args.run, args.workers, args.rpm, args.bootstrap_gateway)
    elif args.command == "analyze":
        result = analyze(args.run, args.output)
    elif args.command == "export":
        with (output_dir(args.run) / ".canonical.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = export(*load(args.run))
    else:
        path = output_dir(args.run) / "progress.json"
        result = (
            read(path) if path.exists() else read(output_dir(args.run) / "correction_record.json")
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 2 if result["status"] == "pending" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            json.dumps({"status": "error", "error_type": type(exc).__name__, "reason": str(exc)}),
            flush=True,
        )
        raise SystemExit(1) from None
