#!/usr/bin/env python3
"""Frozen-answer Sol development pilot: SC / Full VAR / AR / shared AR+VCR.

No upstream Reader regeneration. The original completed Sol run stays immutable.
Use --pilot-only, inspect its report, then explicitly --resume for the remainder.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import run_propmem_cross_model as base

from agents_memory import evaluation
from agents_memory import sol_improvement as repair
from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import RoleConfig, create_openai_client, redact_credentials

ROOT = base.ROOT
ARMS = ("SC", "Full_VAR", "AR", "AR_VCR")
SOURCE_ARMS = ("Full_VAR", "PG", "VAR_NoVerifier")
SOURCE_HASHES = {
    "manifest.json": "aeb2fc544907ba3be064d3f281a49bfbf4325748aed94dc172b1ffb09c1940df",
    "PG/PG_results.json": "ee958a3119c19e9211a0d7920c6392da2780ffeec917d87626980522a6d0cff1",
    "Full_VAR/Full_VAR_results.json": (
        "913f1bde1d5c5341afc209b15f789e8461a5798fcbc1b2b4bc1d560ce3241bfd"
    ),
    "VAR_NoVerifier/VAR_NoVerifier_results.json": (
        "d938575419f3b551ae3af29441b19ba520516fae2c13f0d10f84f40e1a6fe254"
    ),
}
SOURCE_IDENTITY = "399c2de0c7ed884b5df6a9bab902f583b7bb8354f9732ed17af23140e9ef975e"
DEPENDENCIES = (
    *base.DEPENDENCIES,
    "scripts/run_sol_improvement.py",
    "src/agents_memory/sol_improvement.py",
    "scripts/analyze_propmem_mechanism_ablation.py",
    "scripts/score_locomo_frozen_answers.py",
)
GRADE_FIELDS = (*base.paired.JUDGE_KEYS, "judge_explanation", "judge_status")


def frozen_sources(source_dir, dataset, navigation, expected, systems):
    """Audit exact old artifacts before exposing their answers to the campaign."""
    for relative, expected_sha in SOURCE_HASHES.items():
        if base.sha(source_dir / relative) != expected_sha:
            raise ValueError(f"Frozen source content changed: {relative}")
    manifest = json.loads((source_dir / "manifest.json").read_text())
    identity = manifest["identity"]
    if (
        manifest.get("status") != "complete"
        or manifest.get("identity_sha256") != content_hash(identity)
        or content_hash(identity) != SOURCE_IDENTITY
        or identity.get("dataset_sha256") != content_hash(dataset)
        or identity.get("model") != "gpt-5.6-sol"
        or identity.get("judge_model") != "gpt-5.2"
        or identity.get("reasoning_effort") != "low"
        or identity.get("max_completion_tokens") != 16384
        or identity.get("judge_max_completion_tokens") != 512
    ):
        raise ValueError("Source run identity/model/protocol mismatch")
    for relative, digest in identity["code_sha256"].items():
        if base.sha(ROOT / relative) != digest:
            raise ValueError(f"Frozen dependency changed: {relative}")
    sources = {}
    for arm in SOURCE_ARMS:
        payload = json.loads((source_dir / arm / f"{arm}_results.json").read_text())
        if payload.get("gateway_configuration") != identity:
            raise ValueError("Source artifact and manifest identities differ")
        rows = payload["results"]
        mapping = {r["question_id"]: r for r in rows}
        if len(mapping) != len(rows) or set(mapping) != set(expected):
            raise ValueError("Source question inventory mismatch")
        for qid, row in mapping.items():
            q = expected[qid]
            if (
                any(row[k] != q[k] for k in ("sample_id", "question", "category"))
                or row["ground_truth"] != q.get("answer", "")
                or row.get("answer_status") != "ok"
                or row.get("judge_status") != "ok"
                or row.get("reader_model") != "gpt-5.6-sol"
                or any(
                    type(row.get(k)) is not int or row[k] not in (0, 1)
                    for k in base.paired.JUDGE_KEYS
                )
                or not math.isclose(
                    row["f1"],
                    evaluation.compute_f1(row["predicted"], row["ground_truth"]),
                    abs_tol=1e-12,
                )
            ):
                raise ValueError("Source row identity/status/score mismatch")
            diag = row["answer_diagnostics"]
            upstream = diag.get("fresh_upstream_answers", {})
            if set(upstream) != {"RSR", "LR", "SC", "PG"} or any(
                not isinstance(v, str) or not v.strip() for v in upstream.values()
            ):
                raise ValueError("Source does not contain all fresh Sol upstream answers")
            if arm == "Full_VAR":
                system = systems[q["sample_id"]]
                ids = diag["raw_session_ids"]
                base_ids = navigation["questions"][qid]["selected_session_ids"]
                if len(ids) != len(set(ids)) or diag["base_a3_session_ids"] != base_ids:
                    raise ValueError("Frozen Reader session identity changed")
                evidence = system._serialize_raw_sessions([system.raw_sessions[i] for i in ids])
                initial = system._serialize_raw_sessions([system.raw_sessions[i] for i in base_ids])
                if (
                    base.sha_bytes(evidence) != diag["reader_evidence_sha256"]
                    or base.sha_bytes(initial) != diag["full_a3_evidence_sha256"]
                ):
                    raise ValueError("Frozen Reader evidence changed")
        sources[arm] = mapping
    for qid in expected:
        upstream = sources["Full_VAR"][qid]["answer_diagnostics"]["fresh_upstream_answers"]
        for arm in SOURCE_ARMS:
            if sources[arm][qid]["answer_diagnostics"]["fresh_upstream_answers"] != upstream:
                raise ValueError("Source arms have different upstream Sol answers")
    return sources, {
        "directory": str(source_dir),
        "identity_sha256": SOURCE_IDENTITY,
        "file_sha256": SOURCE_HASHES,
        "questions_audited": len(expected),
        "frozen_reader_evidence_audited": len(expected),
    }


def question_order(expected, selection_file):
    """Recompute a selection from IDs; outcomes and categories are never inspected."""

    def rank(qid):
        return content_hash([20260917, "sol_improvement_pilot_v1", qid])

    groups = defaultdict(list)
    for qid, q in expected.items():
        groups[q["sample_id"]].append(qid)
    selected = {qid for group in groups.values() for qid in sorted(group, key=rank)[:20]}
    pilot = sorted(selected, key=rank)
    remainder = sorted(set(expected) - selected, key=rank)
    saved = json.loads(selection_file.read_text())
    if (
        saved.get("pilot_question_ids") != pilot
        or saved.get("remaining_question_ids") != remainder
        or saved.get("full_order_sha256") != content_hash(pilot + remainder)
        or saved.get("source_results_sha256") != SOURCE_HASHES["Full_VAR/Full_VAR_results.json"]
        or saved.get("source_identity_sha256") != SOURCE_IDENTITY
        or saved.get("pilot_size") != len(pilot)
        or len(pilot) != 200
        or len(groups) != 10
    ):
        raise ValueError("Frozen pilot selection differs from the ID-only rule")
    return pilot, pilot + remainder


class Campaign(base.Campaign):
    def __init__(self, args, identity, expected, systems, navigation, behavior, client, sources):
        super().__init__(args, identity, expected, systems, navigation, behavior, client)
        self.sources = sources
        self.old_grades = {}
        for arm in SOURCE_ARMS:
            for qid, row in sources[arm].items():
                key = content_hash([qid, row["question"], row["ground_truth"], row["predicted"]])
                grade = {k: row[k] for k in GRADE_FIELDS}
                if key in self.old_grades and self.old_grades[key][0] != grade:
                    raise ValueError("Inconsistent source grades for an identical answer")
                self.old_grades.setdefault(key, (grade, f"frozen_sol_{arm}"))

    def get_grade(self, qid, question, reference, answer):
        key = content_hash([qid, question, reference, answer])
        if key in self.old_grades:
            return self.old_grades[key]
        return self.grades.get(qid, question, reference, answer)

    def review_stage(self, qid, stage, work):
        stem = base.sha_bytes(qid)
        calls_path = self.output / "call_checkpoints" / stage / f"{stem}.json"
        saved = base.checkpoints.checked_checkpoint(calls_path, self.identity_sha, qid)
        prior = saved["calls"] if saved is not None else []
        calls = list(prior)

        def on_call(record):
            calls.append(record)
            base.checkpoints.checkpoint(calls_path, self.identity_sha, qid, {"calls": calls})

        def execute():
            answer, diagnostics = work(prior, on_call)
            return {"answer": answer, "diagnostics": diagnostics}

        return base.checked_stage(
            self.output / "stage_checkpoints" / stage / f"{stem}.json",
            self.identity_sha,
            qid,
            execute,
        )

    def run_question(self, qid):
        q = self.expected[qid]
        question, sid = q["question"], q["sample_id"]
        anchor = self.sources["Full_VAR"][qid]
        sc = anchor["answer_diagnostics"]["fresh_upstream_answers"]["SC"]
        full = anchor["predicted"]
        system = self.systems[sid]
        # Only inference-time inputs cross into either repair function.
        ar = self.review_stage(
            qid,
            "AR",
            lambda prior, on_call: repair.run_ar(
                system,
                question,
                full,
                sc,
                self.bound(qid, "AR"),
                self.args.model,
                self.behavior,
                prior_calls=prior,
                on_call=on_call,
            ),
        )
        vcr = self.review_stage(
            qid,
            "AR_VCR",
            lambda prior, on_call: repair.run_vcr(
                system,
                question,
                ar["answer"],
                sc,
                self.bound(qid, "AR_VCR"),
                self.args.model,
                self.behavior,
                prior_calls=prior,
                on_call=on_call,
            ),
        )
        generated = {
            "SC": {"answer": sc, "diagnostics": {"status": "frozen_source_SC"}},
            "Full_VAR": {"answer": full, "diagnostics": {"status": "frozen_source_Full_VAR"}},
            "AR": ar,
            "AR_VCR": vcr,
        }
        rows = {}
        for arm, value in generated.items():
            path = self.output / arm / "result_checkpoints" / f"{base.sha_bytes(qid)}.json"
            saved = base.checkpoints.checked_checkpoint(path, self.identity_sha, qid)
            if saved is not None:
                if saved["predicted"] != value["answer"]:
                    raise ValueError("Row answer differs from its completed stage")
                if saved.get("answer_status") == saved.get("judge_status") == "ok":
                    rows[arm] = saved
                    continue
            answer = value["answer"]
            grade, origin = self.get_grade(qid, question, q.get("answer", ""), answer)
            if grade.get("judge_status") != "ok":
                raise RuntimeError("Judge request failed; review stages are checkpointed")
            row = {
                "question_id": qid,
                "sample_id": sid,
                "question": question,
                "category": q["category"],
                "ground_truth": q.get("answer", ""),
                "predicted": answer,
                "answer_status": "ok",
                "f1": evaluation.compute_f1(answer, q.get("answer", "")),
                **grade,
                "judge_reuse_source": origin,
                "reader_model": self.args.model,
                "experiment_origin": (
                    "exact_frozen_sol_answer"
                    if arm in ("SC", "Full_VAR")
                    else "new_verified_review_of_frozen_sol_answers"
                ),
                "answer_diagnostics": {
                    "source_run_identity_sha256": SOURCE_IDENTITY,
                    "source_SC_answer_sha256": content_hash(sc),
                    "source_Full_VAR_answer_sha256": content_hash(full),
                    "raw_session_ids": anchor["answer_diagnostics"]["raw_session_ids"],
                    "reader_evidence_sha256": anchor["answer_diagnostics"][
                        "reader_evidence_sha256"
                    ],
                    "quality_review": value["diagnostics"],
                    "shared_AR_answer_sha256": content_hash(ar["answer"])
                    if arm == "AR_VCR"
                    else None,
                    "fresh_upstream_reader_generated": False,
                },
            }
            base.checkpoints.checkpoint(path, self.identity_sha, qid, row)
            rows[arm] = row
        return rows


def load_records(output, identity_sha, expected):
    records = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for path in (output / arm / "result_checkpoints").glob("*.json"):
            qid = json.loads(path.read_text())["question_id"]
            if qid not in expected:
                raise ValueError("Unexpected result checkpoint question")
            row = base.checkpoints.checked_checkpoint(path, identity_sha, qid)
            if row.get("answer_status") == row.get("judge_status") == "ok":
                records[arm][qid] = row
    return records


def paired_report(records, selected_ids, *, samples=10000, seed=20260917):
    """Scores matched completed IDs, never failure-zero full-run denominators."""
    ids = sorted(set(selected_ids).intersection(*(set(records[a]) for a in ARMS)))
    report = {
        "n_expected": len(selected_ids),
        "n_complete_all_arms": len(ids),
        "question_ids": ids,
        "arms": {},
        "comparisons": {},
        "independent_test_set": False,
        "denominator": "same completed selected questions in every arm",
        "bootstrap": {
            "samples": samples,
            "seed": seed,
            "unit": "whole_conversation",
            "scope": "fixed answers; not generation or repeated-Judge variance",
        },
    }
    if not ids:
        return report
    groups = sorted({records["Full_VAR"][qid]["sample_id"] for qid in ids})
    arrays = {}
    for arm in ARMS:
        rows = [records[arm][qid] for qid in ids]
        by_conv = [[r for r in rows if r["sample_id"] == sid] for sid in groups]
        f1 = np.array([statistics.mean(r["f1"] for r in rs) for rs in by_conv])
        judge_sums = np.array(
            [sum(sum(r[k] for k in base.paired.JUDGE_KEYS) for r in rs) for rs in by_conv],
            dtype=np.int64,
        )
        counts = np.array([len(rs) for rs in by_conv])
        arrays[arm] = (f1, judge_sums, counts)
        report["arms"][arm] = {
            "n": len(rows),
            "macro_f1": float(f1.mean()),
            "judge_mean": float(judge_sums.sum() / (3 * counts.sum())),
            "judge_dimensions_passed": int(judge_sums.sum()),
            "false_refusals": sum(
                bool(str(r["ground_truth"]).strip()) and evaluation._is_refusal(r["predicted"])
                for r in rows
            ),
            "correct_refusals": sum(
                not str(r["ground_truth"]).strip() and evaluation._is_refusal(r["predicted"])
                for r in rows
            ),
            "nonempty_references": sum(bool(str(r["ground_truth"]).strip()) for r in rows),
            "empty_references": sum(not str(r["ground_truth"]).strip() for r in rows),
            "changed_answers_vs_Full_VAR": sum(
                r["predicted"] != records["Full_VAR"][r["question_id"]]["predicted"] for r in rows
            ),
            "review_status_counts": dict(
                Counter(r["answer_diagnostics"]["quality_review"].get("status") for r in rows)
            ),
        }
    draws = np.random.default_rng(seed).integers(0, len(groups), size=(samples, len(groups)))
    for arm in ("SC", "AR", "AR_VCR"):
        before, after = arrays["Full_VAR"], arrays[arm]
        fd = after[0] - before[0]
        jd = after[1] - before[1]
        report["comparisons"][f"{arm}_vs_Full_VAR"] = {
            "n_pairs": len(ids),
            "delta_macro_f1": float(fd.mean()),
            "delta_macro_f1_ci95": np.quantile(fd[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            "delta_judge": float(jd.sum() / (3 * before[2].sum())),
            "delta_judge_dimensions_passed": int(jd.sum()),
            "delta_judge_ci95": np.quantile(
                jd[draws].sum(axis=1) / (3 * before[2][draws].sum(axis=1)), [0.025, 0.975]
            ).tolist(),
        }
    report["pilot_gate"] = {
        "rule": (
            "complete fixed pilot; at least one candidate has "
            "delta macro F1 > 0 and delta Judge >= 0"
        ),
        "met": len(ids) == len(selected_ids)
        and any(
            report["comparisons"][f"{a}_vs_Full_VAR"]["delta_macro_f1"] > 0
            and report["comparisons"][f"{a}_vs_Full_VAR"]["delta_judge_dimensions_passed"] >= 0
            for a in ("AR", "AR_VCR")
        ),
        "automatic_full_run": False,
    }
    return report


def require_pilot_gate(records, pilot_ids, *, pilot_only):
    """A full continuation needs the completed pilot and its prespecified gate."""
    if pilot_only:
        return
    report = paired_report(records, pilot_ids)
    if not report.get("pilot_gate", {}).get("met"):
        raise ValueError(
            "Full evaluation requires the complete fixed pilot and a passing pilot gate; "
            "start or resume the pilot with --pilot-only"
        )


def write_pilot_report(output, records, pilot_ids):
    report = paired_report(records, pilot_ids)
    atomic_write_json(output / "pilot_analysis/metrics.json", report)
    lines = [
        "# Sol fixed development pilot",
        "",
        f"Matched completed questions: {report['n_complete_all_arms']}/{len(pilot_ids)}.",
        "These scores use completed pilot questions only. This is not held-out evidence.",
        "",
        "| Method | Macro F1 (%) | Judge (%) | False refusals | Correct refusals |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, m in report["arms"].items():
        lines.append(
            f"| {arm} | {100 * m['macro_f1']:.4f} | {100 * m['judge_mean']:.4f} "
            f"| {m['false_refusals']} | {m['correct_refusals']} |"
        )
    lines += [
        "",
        "Paired changes below are percentage points; 95% intervals resample whole conversations.",
        "",
        "| Candidate − Full VAR | ΔF1 [95% CI] | ΔJudge [95% CI] |",
        "|---|---:|---:|",
    ]
    for name, m in report["comparisons"].items():
        fc, jc = m["delta_macro_f1_ci95"], m["delta_judge_ci95"]
        lines.append(
            f"| {name} | {100 * m['delta_macro_f1']:+.4f} "
            f"[{100 * fc[0]:+.4f}, {100 * fc[1]:+.4f}] "
            f"| {100 * m['delta_judge']:+.4f} [{100 * jc[0]:+.4f}, {100 * jc[1]:+.4f}] |"
        )
    lines += [
        "",
        "Both candidates use the same saved AR answer. The original Sol source run is unchanged.",
        "All candidates and failed attempts are retained. "
        "Full evaluation requires an explicit resume.",
        "",
    ]
    (output / "pilot_analysis/RESULTS.md").write_text("\n".join(lines))
    return report


def persist_results(output, identity, records, expected, pilot_ids, status, errors, started):
    finished = set.intersection(*(set(records[a]) for a in ARMS))
    for arm in ARMS:
        rows = sorted(records[arm].values(), key=lambda row: row["question_id"])
        atomic_write_json(
            output / arm / f"{arm}_results.json",
            {
                "variant": arm,
                "gateway_configuration": identity,
                "experiment_metadata": {
                    "experiment_type": "exact_frozen_sol_answer"
                    if arm in ("SC", "Full_VAR")
                    else "new_verified_review_of_frozen_sol_answers",
                    "source": identity["source"],
                    "fresh_upstream_reader_generated": False,
                },
                "results": rows,
                "summary": base.paired.summarize(rows, list(expected.values())),
            },
        )
    progress = {
        "status": status,
        "updated_at": base.utc_now(),
        "n_expected": len(expected),
        "n_complete_all_arms": len(finished),
        "n_pilot_expected": len(pilot_ids),
        "n_pilot_complete": len(set(pilot_ids) & finished),
        "n_by_arm": {a: len(records[a]) for a in ARMS},
        "n_failed_this_execution": len(errors),
        "errors": errors,
        "seconds_this_execution": round(time.monotonic() - started, 1),
        "pid": os.getpid(),
        "run_id": identity["run_id"],
    }
    atomic_write_json(output / "progress.json", progress)
    atomic_write_json(
        output / "manifest.json",
        {
            "status": "complete" if status == "answers_complete" else status,
            "identity": identity,
            "identity_sha256": content_hash(identity),
            "run_judge": True,
            "progress": progress,
        },
    )
    return progress


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/sol_improvement_20260917/ar_vcr_low_r1"
    )
    parser.add_argument(
        "--source-dir", type=Path, default=ROOT / "data/cross_model_sol_20260917/sol_low_r1"
    )
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument(
        "--navigation",
        type=Path,
        default=ROOT / "data/a3_improvement_20260910/verified_navigation_replay.json",
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=ROOT / "data/sol_improvement_20260917/pilot_selection.json",
    )
    parser.add_argument(
        "--keys-file",
        type=Path,
        default=Path("/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh"),
    )
    parser.add_argument("--appid", default=base.EXPECTED_APPID)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--judge-model", default="gpt-5.2")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-output-tokens", type=int, default=16384)
    parser.add_argument("--request-rpm", type=float, default=28)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-new-questions", type=int)
    parser.add_argument("--run-id", default="sol_ar_vcr_low_r1_20260917")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if (
        args.appid,
        args.model,
        args.judge_model,
        args.reasoning_effort,
        args.max_output_tokens,
    ) != (base.EXPECTED_APPID, "gpt-5.6-sol", "gpt-5.2", "low", 16384):
        raise ValueError("Campaign model/credential/reasoning/token protocol is frozen")
    if args.request_rpm != 28 or args.workers != 6:
        raise ValueError("Campaign freezes 28 shared RPM and six question workers")
    if args.max_new_questions is not None and args.max_new_questions < 1:
        raise ValueError("Question limit must be positive")
    for attr in ("output_dir", "source_dir", "data_file", "navigation", "selection_file"):
        setattr(args, attr, getattr(args, attr).resolve())
    if args.output_dir == args.source_dir or args.source_dir in args.output_dir.parents:
        raise ValueError("Improvement outputs must be outside the frozen source run")
    dataset, navigation, expected, systems, behavior = base.prepare_sources(
        args.data_file, args.navigation
    )
    sources, provenance = frozen_sources(args.source_dir, dataset, navigation, expected, systems)
    if (
        base.sha(args.navigation)
        != json.loads((args.source_dir / "manifest.json").read_text())["identity"][
            "navigation_file_sha256"
        ]
    ):
        raise ValueError("Frozen navigation file changed")
    pilot_ids, order = question_order(expected, args.selection_file)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "questions": len(expected),
                    "pilot_questions": len(pilot_ids),
                    "first_question_ids": order[:3],
                    "full_order_sha256": content_hash(order),
                    "arms": ARMS,
                    "source": provenance,
                    "new_upstream_reader_calls": 0,
                    "request_rpm": args.request_rpm,
                },
                indent=2,
            )
        )
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base_url, credential = base.load_authorized_key(args.keys_file, args.appid)
        config = RoleConfig(
            "reader",
            args.model,
            base_url,
            "SOL_RUN_API_KEYS",
            "SOL_RUN_API_KEY",
            240,
            2,
            1,
            args.request_rpm,
        )
        dependencies = sorted(set(DEPENDENCIES))
        identity = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_id": args.run_id,
                    "dataset_sha256": content_hash(dataset),
                    "dataset_file_sha256": base.sha(args.data_file),
                    "navigation_file_sha256": base.sha(args.navigation),
                    "source": provenance,
                    "selection_file_sha256": base.sha(args.selection_file),
                    "pilot_question_ids": pilot_ids,
                    "execution_order_sha256": content_hash(order),
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "max_completion_tokens": args.max_output_tokens,
                    "judge_model": args.judge_model,
                    "judge_max_completion_tokens": base.scoring.JUDGE_TOKENS,
                    "appid": args.appid,
                    "credential_pool_size": 1,
                    "credential_sha256": credential,
                    "gateway": config.public_dict(),
                    "workers": args.workers,
                    "question_max_attempts": 3,
                    "stop_scheduling_after_unresolved_failures": 5,
                    "arms": ARMS,
                    "policy": repair.policy_manifest(),
                    "scope": (
                        "new verified reviews of frozen Sol SC/Full_VAR answers; "
                        "no fresh upstream Reader"
                    ),
                    "independent_test_set": False,
                    "run_judge": True,
                    "request_pacing": "single shared Reader/Judge HTTP pacer including SDK retries",
                    "sampling": "provider default temperature, low reasoning",
                    "code_sha256": {p: base.sha(ROOT / p) for p in dependencies},
                }
            )
        )
        manifest_path = args.output_dir / "manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            if not args.resume or old["identity"] != identity:
                raise ValueError("Resume requires identical frozen code/config/source identity")
        elif any(args.output_dir.glob("*/result_checkpoints/*.json")):
            raise ValueError("Result checkpoints exist without a manifest")
        for relative in dependencies:
            target = args.output_dir / "runtime_code" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative).read_bytes())
        identity_sha = content_hash(identity)
        records = load_records(args.output_dir, identity_sha, expected)
        require_pilot_gate(records, pilot_ids, pilot_only=args.pilot_only)
        finished = set.intersection(*(set(records[a]) for a in ARMS))
        eligible = pilot_ids if args.pilot_only else order
        pending = [qid for qid in eligible if qid not in finished]
        if args.max_new_questions is not None:
            pending = pending[: args.max_new_questions]
        started, errors = time.monotonic(), {}
        persist_results(
            args.output_dir, identity, records, expected, pilot_ids, "running", errors, started
        )
        client = create_openai_client(config)
        campaign = Campaign(
            args, identity, expected, systems, navigation, behavior, client, sources
        )

        def work(qid):
            for attempt in range(3):
                try:
                    return campaign.run_question(qid)
                except Exception as exc:
                    if attempt == 2:
                        raise
                    print(f"Retrying {qid.split(':')[:2]} after {type(exc).__name__}", flush=True)
                    time.sleep(10 * (attempt + 1))
            raise AssertionError("Unreachable retry state")

        try:
            print(
                f"Starting {args.run_id}: {len(pending)} pending; {args.request_rpm} RPM total",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                active, iterator = {}, iter(pending)
                for _ in range(args.workers):
                    qid = next(iterator, None)
                    if qid is not None:
                        active[pool.submit(work, qid)] = qid
                while active:
                    future = next(as_completed(active))
                    qid = active.pop(future)
                    try:
                        for arm, row in future.result().items():
                            records[arm][qid] = row
                    except Exception as exc:
                        errors[qid] = {
                            "type": type(exc).__name__,
                            "message": redact_credentials(str(exc)),
                        }
                    progress = persist_results(
                        args.output_dir,
                        identity,
                        records,
                        expected,
                        pilot_ids,
                        "running",
                        errors,
                        started,
                    )
                    print(
                        f"Progress {progress['n_complete_all_arms']}/{len(expected)}; "
                        f"pilot={progress['n_pilot_complete']}/{len(pilot_ids)}; "
                        f"errors={len(errors)}",
                        flush=True,
                    )
                    if len(errors) < 5:
                        qid = next(iterator, None)
                        if qid is not None:
                            active[pool.submit(work, qid)] = qid
            records = load_records(args.output_dir, identity_sha, expected)
            finished = set.intersection(*(set(records[a]) for a in ARMS))
            if len(finished) == len(expected):
                status = "answers_complete"
            elif errors:
                status = "interrupted"
            elif set(pilot_ids) <= finished:
                status = "pilot_complete"
            else:
                status = "canary_complete"
            persist_results(
                args.output_dir, identity, records, expected, pilot_ids, status, errors, started
            )
            write_pilot_report(args.output_dir, records, pilot_ids)
            if status == "answers_complete" and args.analyze:
                command = [
                    sys.executable,
                    str(ROOT / "scripts/analyze_propmem_mechanism_ablation.py"),
                    "--baseline",
                    f"Full_VAR={args.output_dir / 'Full_VAR/Full_VAR_results.json'}",
                ]
                for arm in ("SC", "AR", "AR_VCR"):
                    command += ["--run", f"{arm}={args.output_dir / arm / f'{arm}_results.json'}"]
                command += [
                    "--output-dir",
                    str(args.output_dir / "analysis"),
                    "--data-file",
                    str(args.data_file),
                    "--bootstrap-samples",
                    "50000",
                    "--seed",
                    "20260917",
                ]
                if subprocess.run(command, cwd=ROOT).returncode:
                    raise RuntimeError("All answers saved; final analysis failed")
                progress = json.loads((args.output_dir / "progress.json").read_text())
                status = "complete"
                progress.update(status=status, analysis_completed_at=base.utc_now())
                atomic_write_json(args.output_dir / "progress.json", progress)
            print(
                json.dumps(
                    {
                        "status": status,
                        "n_complete": len(finished),
                        "output_dir": str(args.output_dir),
                    },
                    indent=2,
                ),
                flush=True,
            )
            if errors:
                raise SystemExit(1)
        except BaseException as exc:
            if not isinstance(exc, SystemExit):
                records = load_records(args.output_dir, identity_sha, expected)
                persist_results(
                    args.output_dir,
                    identity,
                    records,
                    expected,
                    pilot_ids,
                    "interrupted",
                    errors,
                    started,
                )
            raise
        finally:
            client.close()


if __name__ == "__main__":
    main()
