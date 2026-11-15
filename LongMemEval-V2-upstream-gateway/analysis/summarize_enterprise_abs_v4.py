#!/usr/bin/env python3
"""Read a completed v4 run, verify its ledger, and print a compact summary.

No model calls or experiment writes. Default output is JSON on stdout; use
--markdown for a table, or import build_summary/render_markdown. --self-test
uses synthetic metadata and temporary files, never the running experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import enterprise_abs_selection as selection

METHOD = "enterprise_evidence_review_v4"
SOURCE_NAME = "upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050"
DEFAULT_RUN = ROOT / "runs" / (SOURCE_NAME + "_evidence_review_v4_abs56_control24_20260918")
SOURCE_FIELDS = ("question_id", "category", "is_abstention_problem", "eval_function",
                 "eval_name", "score_bool", "is_unknown")
PROCESSED_STATUSES = {"kept", "correction_proposed", "unchanged_proposal", "needs_evidence",
                      "invalid_review", "review_failed"}


class SummaryError(ValueError):
    """The files are incomplete, changing, or do not describe one experiment."""


def require(condition, message):
    if not condition:
        raise SummaryError(message)


def payload_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open() as stream:
        value = json.load(stream)
    require(isinstance(value, dict), f"Expected an object: {Path(path).name}")
    return value


def read_rows(path, *, fields=None):
    rows = []
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            require(isinstance(row, dict), f"Invalid row {number}: {Path(path).name}")
            rows.append({key: row[key] for key in fields if key in row} if fields else row)
    return rows


def index_rows(rows, label):
    by_id = {}
    for row in rows:
        qid = row.get("question_id")
        require(isinstance(qid, str) and qid and qid not in by_id, f"Invalid/duplicate qid in {label}")
        by_id[qid] = row
    return by_id


def source_counts(records):
    def count(rows):
        return {"questions": len(rows), "correct": sum(r["score_bool"] and not r["is_unknown"] for r in rows),
                "unknown_answers": sum(r["is_unknown"] for r in rows)}
    require(all(type(row.get(key)) is bool for row in records for key in ("score_bool", "is_unknown")),
            "Source grades/UNKNOWN flags must be complete Booleans")
    return {"all": count(records),
            "abs": count([r for r in records if r["is_abstention_problem"]]),
            "normal": count([r for r in records if not r["is_abstention_problem"]])}


def summarize_cohort(qids, candidates, reviews):
    rows = [candidates[qid] for qid in qids]
    values = [reviews[qid]["review"] for qid in qids]
    scored = [r for r in rows if r["candidate_score"] is not None]
    improved = [r["question_id"] for r in scored if not r["baseline_score"] and r["candidate_score"]]
    regressed = [r["question_id"] for r in scored if r["baseline_score"] and not r["candidate_score"]]
    before = sum(r["baseline_score"] for r in rows)
    overrides = [r for r in values if "scope_overrode_verdict" in
                 r.get("validation", {}).get("normalizations", [])]
    return {
        "questions": len(rows), "baseline_correct": before,
        "if_proposals_applied_correct": before + len(improved) - len(regressed),
        "net_correct_change": len(improved) - len(regressed),
        "improved_ids": improved, "regressed_ids": regressed,
        "scored_corrections": len(scored),
        "valid_assessments": sum(r.get("validation", {}).get("valid") is True for r in values),
        "transport_completed_questions": sum(bool(reviews[qid]["attempts"]) and
            reviews[qid]["attempts"][-1]["status"] == "ok" for qid in qids),
        "kept_questions": sum(r["status"] in {"kept", "unchanged_proposal"} for r in values),
        "model_evidence_gaps": sum(r["status"] == "needs_evidence" for r in values),
        "preflight_skips": sum(r["status"] not in PROCESSED_STATUSES for r in values),
        "transport_failed_questions": sum(r["status"] == "review_failed" for r in values),
        "invalid_assessments": sum(r["status"] == "invalid_review" for r in values),
        "counterfactual_baseline_fallback_questions": len(rows) - len(scored),
        "scope_overridden_verdicts": len(overrides),
        "scope_suppressed_corrections": sum(r.get("proposal", {}).get("verdict") in
            {"ANSWER_ERROR", "PREMISE_ERROR"} for r in overrides),
        "statuses": dict(sorted(Counter(r["status"] for r in values).items())),
    }


def build_summary(run_dir=None, source_run_dir=None) -> dict[str, Any]:
    """Fail closed on partial/mixed files; return metadata and counts only."""
    destination = Path(run_dir or DEFAULT_RUN).expanduser().resolve()
    manifest_path = destination / "pilot_manifest.json"
    protected_paths = [manifest_path, destination / "candidate_results.jsonl",
                       destination / "review_outputs.jsonl"]
    manifest_hash = file_hash(manifest_path)
    manifest = read_json(manifest_path)
    invocations = manifest.get("invocations")
    require(isinstance(invocations, list) and invocations and invocations[-1].get("outcome") == "complete"
            and invocations[-1].get("completed_at_utc"), "Latest invocation has not completed; summary withheld")
    identity, fingerprint = manifest.get("identity"), manifest.get("fingerprint")
    require(isinstance(identity, dict) and payload_hash(identity) == fingerprint, "Manifest fingerprint mismatch")
    require(identity.get("method") == METHOD, "Not an Enterprise v4 run")
    require(identity.get("candidate_application") == "disabled", "Expected diagnostic-only candidates")
    expected_groups = {name: list(qids) for name, qids in selection.GROUP_QUESTION_IDS.items()}
    require(identity.get("groups") == expected_groups, "Frozen cohort IDs/groups differ from this summary")
    expected_ids = set(selection.PILOT_QUESTION_IDS)
    require(set(identity.get("selected_inputs", {})) == expected_ids, "Selected input roster mismatch")
    source = Path(source_run_dir or manifest["source_run_dir"]).expanduser().resolve()
    source_files = identity.get("source_files", {})
    require(set(source_files) == {"per_question.jsonl", "prompt_rows.jsonl", "run_args.json"},
            "Incomplete source file identity")
    for name, expected_hash in source_files.items():
        require(file_hash(source / name) == expected_hash, f"Source hash mismatch: {name}")
    originals = read_rows(source / "per_question.jsonl", fields=SOURCE_FIELDS)
    prompts = read_rows(source / "prompt_rows.jsonl", fields=SOURCE_FIELDS)
    metadata = selection.validate_source_metadata(originals, prompts)
    baseline = source_counts(originals)
    original_by_id = index_rows(originals, "source")
    snapshots = {path: file_hash(path) for path in protected_paths}
    require(snapshots[manifest_path] == manifest_hash, "Manifest changed while preparing summary")
    candidates = index_rows(read_rows(protected_paths[1]), "candidates")
    reviews = index_rows(read_rows(protected_paths[2]), "reviews")
    require(set(candidates) == expected_ids and set(reviews) == expected_ids,
            "Missing or unexpected candidate/review qids")
    group_by_id = {qid: group for group, qids in expected_groups.items() for qid in qids}
    scored_ids, all_attempts, latest_attempts = set(), [], []

    def check_binding(value, qid, label):
        require(value.get("question_id") == qid and value.get("run_fingerprint") == fingerprint
                and value.get("input_sha256") == identity["selected_inputs"][qid],
                f"{label} qid/fingerprint/input mismatch: {qid}")

    for qid in selection.PILOT_QUESTION_IDS:
        row, container, old = candidates[qid], reviews[qid], original_by_id[qid]
        result, attempts = container.get("review"), container.get("attempts")
        require(isinstance(result, dict) and isinstance(attempts, list), f"Malformed review ledger: {qid}")
        # ReviewStore.finish saves a bound checkpoint but returns the original
        # value. Fresh embedded reviews therefore lack identity fields; reused
        # reviews include them. Bind both forms to the persisted checkpoint.
        result_path = destination / "review_checkpoints" / qid / "result.json"
        snapshots[result_path] = file_hash(result_path)
        checkpoint = read_json(result_path)
        check_binding(checkpoint, qid, "Review checkpoint")
        identity_keys = {"question_id", "run_fingerprint", "input_sha256"}
        require(all(result[key] == checkpoint[key] for key in identity_keys if key in result),
                f"Embedded review identity mismatch: {qid}")
        require({key: value for key, value in result.items() if key not in identity_keys} ==
                {key: value for key, value in checkpoint.items() if key not in identity_keys},
                f"Review output/checkpoint mismatch: {qid}")
        for number, attempt in enumerate(attempts, 1):
            require(isinstance(attempt, dict), f"Malformed attempt: {qid}")
            check_binding(attempt, qid, "Attempt")
            require(attempt.get("round") == 1 and attempt.get("attempt") == number,
                    f"Attempt order/round mismatch: {qid}")
        all_attempts.extend(attempts)
        if attempts:
            latest_attempts.append(attempts[-1])
        require(row.get("group") == group_by_id[qid] and row.get("status") == result.get("status"),
                f"Candidate group/status mismatch: {qid}")
        require(type(row.get("baseline_score")) is bool and
                row["baseline_score"] == bool(old["score_bool"] and not old["is_unknown"]),
                f"Candidate baseline differs from source grade: {qid}")
        require(row.get("candidate_applied") is False and result.get("candidate_applied") is False,
                f"Candidate application flag is not false: {qid}")
        require(row.get("candidate_answer") == result.get("candidate_answer"), f"Candidate/review answer mismatch: {qid}")
        validation = result.get("validation", {})
        if isinstance(validation.get("input_binding"), dict):
            binding = validation["input_binding"]
            require(binding.get("question_id") == qid and binding.get("input_sha256") == identity["selected_inputs"][qid],
                    f"Validation input binding mismatch: {qid}")
            require(isinstance(row.get("baseline_answer"), str) and
                    text_hash(row["baseline_answer"]) == binding.get("old_answer_sha256"),
                    f"Candidate baseline answer binding mismatch: {qid}")
        status = row["status"]
        if status == "correction_proposed":
            answer = row.get("candidate_answer")
            require(isinstance(answer, str) and answer.strip() and type(row.get("candidate_score")) is bool
                    and validation.get("valid") is True and validation.get("decision") == "CORRECT"
                    and validation.get("candidate_answer") == answer,
                    f"Invalid/unscored correction: {qid}")
            score_path = destination / "score_checkpoints" / f"{qid}.json"
            snapshots[score_path] = file_hash(score_path)
            score = read_json(score_path)
            require(score.get("run_fingerprint") == fingerprint and score.get("question_id") == qid
                    and score.get("output_sha256") == payload_hash("\\boxed{" + answer + "}")
                    and type(score.get("score_bool")) is bool and score["score_bool"] == row["candidate_score"],
                    f"Candidate score checkpoint mismatch: {qid}")
            expected_outcome = (("both_correct" if row["candidate_score"] else "regressed") if row["baseline_score"]
                                else ("improved" if row["candidate_score"] else "both_wrong"))
            scored_ids.add(qid)
        else:
            require(row.get("candidate_score") is None, f"Non-correction has a candidate score: {qid}")
            expected_outcome = "unchanged_proposal" if status == "unchanged_proposal" else "not_proposed"
        require(row.get("outcome") == expected_outcome, f"Candidate outcome disagrees with grades: {qid}")
        if status in {"kept", "correction_proposed", "unchanged_proposal", "needs_evidence", "invalid_review"}:
            require(attempts and attempts[-1].get("status") == "ok", f"Completed review lacks complete transport: {qid}")
            require(validation.get("valid") is (status != "invalid_review"), f"Validation/status mismatch: {qid}")
        elif status == "review_failed":
            require(attempts and attempts[-1].get("status") != "ok", f"Failed review has inconsistent transport: {qid}")
        else:
            require(not attempts and "validation" not in result, f"Unexpected preflight state: {qid}")
    require({path.stem for path in (destination / "score_checkpoints").glob("*.json")} == scored_ids,
            "Missing or orphaned score checkpoints")
    aggregate_path = destination / "aggregated_metrics.json"
    if aggregate_path.is_file():
        snapshots[aggregate_path] = file_hash(aggregate_path)
        aggregate = read_json(aggregate_path)
        require(aggregate.get("run_fingerprint") == fingerprint, "Aggregate fingerprint mismatch")
        saved = aggregate.get("source_baseline", {})
        require(saved.get("count") == baseline["all"]["questions"] and
                saved.get("correct") == baseline["all"]["correct"], "Aggregate source grade counts mismatch")
    groups = dict(selection.GROUP_QUESTION_IDS)
    groups.update(abs56=groups["abs_dev24"] + groups["abs_non_dev24"],
                  normal24=groups["normal_dev24"] + groups["normal_hash_control"],
                  original_dev24=groups["abs_dev24"] + groups["normal_dev24"],
                  all80=selection.PILOT_QUESTION_IDS)
    summary = {
        "method": METHOD, "run_dir": str(destination), "run_fingerprint": fingerprint,
        "completed_at_utc": invocations[-1]["completed_at_utc"], "invocations": len(invocations),
        "verified": {"manifest_identity": True, "frozen_cohort": True, "review_and_attempt_bindings": True,
                     "review_checkpoints": True,
                     "source_files_and_metadata": True, "source_grades": True, "candidate_score_checkpoints": True},
        "source_metadata_sha256": metadata["source_metadata_sha256"], "source_baseline": baseline,
        "cohorts": {name: summarize_cohort(qids, candidates, reviews) for name, qids in groups.items()},
        "transport": {"saved_attempts_all_invocations": len(all_attempts),
            "attempt_statuses_all_invocations": dict(sorted(Counter(a["status"] for a in all_attempts).items())),
            "latest_attempt_statuses": dict(sorted(Counter(a["status"] for a in latest_attempts).items()))},
        "applied_revisions": 0, "counterfactual_only": True,
        "notes": ["Before/after is paired counterfactual scoring with original-answer fallback, not independent answering accuracy.",
                  "abs_non_dev24 means outside the original dev24; other historical exposure is not ruled out.",
                  "scope_overridden_verdicts counts all verdict overrides; scope_suppressed_corrections counts only original ANSWER_ERROR/PREMISE_ERROR overrides."]}
    require(all(file_hash(path) == digest for path, digest in snapshots.items()), "Result files changed during summary")
    require(all(file_hash(source / name) == digest for name, digest in source_files.items()),
            "Source files changed during summary")
    return summary


def render_markdown(summary):
    lines = [f"Enterprise v4：{summary['completed_at_utc']} 完成快照。原答案未修改，以下为反事实评分。", "",
             "| 分组 | 原正确 | 若应用候选 | 净变化 | 有效审查 | 缺证据 | 传输失败 | 协议无效 | 预检跳过 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("abs56", "abs_non_dev24", "normal24", "all80"):
        row = summary["cohorts"][name]
        lines.append(f"| {name} | {row['baseline_correct']}/{row['questions']} | "
            f"{row['if_proposals_applied_correct']}/{row['questions']} | {row['net_correct_change']:+d} | "
            f"{row['valid_assessments']} | {row['model_evidence_gaps']} | {row['transport_failed_questions']} | "
            f"{row['invalid_assessments']} | {row['preflight_skips']} |")
    row = summary["cohorts"]["all80"]
    lines.extend(["", "改善 IDs：" + (", ".join(row["improved_ids"]) or "无"),
                  "退步 IDs：" + (", ".join(row["regressed_ids"]) or "无"), "",
                  f"scope 覆写 {row['scope_overridden_verdicts']} 次，其中真正压制纠错 {row['scope_suppressed_corrections']} 次。",
                  "abs_non_dev24 仅指不在旧 24 题中，不代表从未有历史开发暴露。"])
    return "\n".join(lines) + "\n"


def self_test():
    """Small synthetic ledger tests; no actual run data or API clients."""
    import copy
    import tempfile
    import unittest

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False))

    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

    class SummaryTests(unittest.TestCase):
        def setUp(self):
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            self.root = Path(temporary.name)
            self.source, self.output = self.root / "source", self.root / "output"
            self.source.mkdir()
            self.output.mkdir()
            groups = selection.GROUP_QUESTION_IDS
            self.improved, self.gap_error, self.gap_keep, self.invalid = groups["abs_dev24"][:4]
            self.regressed = groups["normal_dev24"][0]
            self.failed, self.skipped, normal_unknown = groups["normal_hash_control"][:3]
            records, prompts = [], []
            for qid, category, flag, evaluator in selection.SOURCE_ROSTER_METADATA:
                metadata = {"question_id": qid, "category": category, "is_abstention_problem": flag,
                            "eval_function": evaluator + "|require_non_empty=true"}
                records.append({**metadata, "score_bool": not flag,
                                "is_unknown": qid in {self.gap_error, normal_unknown}})
                prompts.append({**metadata, "eval_name": evaluator})
            self.originals = records
            write_rows(self.source / "per_question.jsonl", records)
            write_rows(self.source / "prompt_rows.jsonl", prompts)
            write(self.source / "run_args.json", {"domain": "enterprise"})
            identity = {"method": METHOD, "candidate_application": "disabled",
                "groups": {name: list(ids) for name, ids in groups.items()},
                "selected_inputs": {qid: payload_hash("input:" + qid) for qid in selection.PILOT_QUESTION_IDS},
                "source_files": {name: file_hash(self.source / name)
                    for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}}
            fingerprint = payload_hash(identity)
            self.manifest = {"identity": identity, "fingerprint": fingerprint,
                "source_run_dir": str(self.source), "invocations": [{"outcome": "complete",
                    "completed_at_utc": "2026-09-18T00:00:00+00:00"}]}
            original_by_id = index_rows(records, "fixture source")
            self.candidates, self.reviews = [], []
            for group, qids in groups.items():
                for qid in qids:
                    status, verdict, scope, normalizations = "kept", "SUPPORTED", "matched", []
                    if qid in {self.improved, self.regressed}:
                        status, verdict = "correction_proposed", "ANSWER_ERROR"
                    elif qid in {self.gap_error, self.gap_keep}:
                        status, scope = "needs_evidence", "missing"
                        verdict = "PREMISE_ERROR" if qid == self.gap_error else "SUPPORTED"
                        normalizations = ["scope_overrode_verdict"]
                    elif qid == self.invalid:
                        status = "invalid_review"
                    elif qid == self.failed:
                        status = "review_failed"
                    elif qid == self.skipped:
                        status = "no_saved_sources"
                    decision = {"kept": "KEEP", "correction_proposed": "CORRECT",
                                "needs_evidence": "NEED_EVIDENCE"}.get(status)
                    answer = "synthetic candidate" if status == "correction_proposed" else None
                    score = qid == self.improved if status == "correction_proposed" else None
                    before = bool(original_by_id[qid]["score_bool"] and not original_by_id[qid]["is_unknown"])
                    outcome = "improved" if qid == self.improved else "regressed" if qid == self.regressed else "not_proposed"
                    row = {"question_id": qid, "group": group, "status": status,
                           "baseline_answer": "synthetic baseline", "baseline_score": before,
                           "candidate_answer": answer, "candidate_score": score,
                           "candidate_applied": False, "outcome": outcome}
                    binding = {"question_id": qid, "run_fingerprint": fingerprint,
                               "input_sha256": identity["selected_inputs"][qid]}
                    result = {"status": status, "candidate_answer": answer,
                              "candidate_applied": False, "terminal": status != "review_failed"}
                    if status not in {"review_failed", "no_saved_sources"}:
                        result["proposal"] = {"scope": scope, "verdict": verdict}
                        result["validation"] = {"valid": status != "invalid_review", "decision": decision,
                            "candidate_answer": answer, "normalizations": normalizations,
                            "input_binding": {"question_id": qid, "input_sha256": identity["selected_inputs"][qid],
                                "old_answer_sha256": text_hash(row["baseline_answer"])}}
                    attempts = [] if status == "no_saved_sources" else [{**binding, "round": 1, "attempt": 1,
                        "status": "client_timeout" if status == "review_failed" else "ok"}]
                    self.candidates.append(row)
                    self.reviews.append({"question_id": qid, "review": result, "attempts": attempts})
                    if score is not None:
                        write(self.output / "score_checkpoints" / f"{qid}.json",
                            {"question_id": qid, "run_fingerprint": fingerprint, "score_bool": score,
                             "output_sha256": payload_hash("\\boxed{" + answer + "}")})
            self.save()
            counts = source_counts(records)["all"]
            write(self.output / "aggregated_metrics.json", {"run_fingerprint": fingerprint,
                "source_baseline": {"count": counts["questions"], "correct": counts["correct"]}})

        def save(self):
            write(self.output / "pilot_manifest.json", self.manifest)
            write_rows(self.output / "candidate_results.jsonl", self.candidates)
            write_rows(self.output / "review_outputs.jsonl", self.reviews)
            for container in self.reviews:
                qid = container["question_id"]
                write(self.output / "review_checkpoints" / qid / "result.json",
                      {"question_id": qid, "run_fingerprint": self.manifest["fingerprint"],
                       "input_sha256": self.manifest["identity"]["selected_inputs"][qid],
                       **container["review"]})

        def test_summary_grades_coverage_scope_counts_and_read_only_behavior(self):
            before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
            result = build_summary(self.output)
            cohort = result["cohorts"]["all80"]
            self.assertEqual(cohort["questions"], 80)
            self.assertEqual(result["source_baseline"], source_counts(self.originals))
            self.assertEqual(cohort["improved_ids"], [self.improved])
            self.assertEqual(cohort["regressed_ids"], [self.regressed])
            self.assertEqual(cohort["net_correct_change"], 0)
            self.assertEqual(cohort["valid_assessments"], 77)
            self.assertEqual(cohort["transport_completed_questions"], 78)
            self.assertEqual(cohort["scope_overridden_verdicts"], 2)
            self.assertEqual(cohort["scope_suppressed_corrections"], 1)
            self.assertEqual(cohort["model_evidence_gaps"], 2)
            self.assertEqual((cohort["preflight_skips"], cohort["transport_failed_questions"], cohort["invalid_assessments"]), (1, 1, 1))
            self.assertEqual(result["cohorts"]["abs56"]["net_correct_change"], 1)
            self.assertEqual(result["cohorts"]["normal24"]["net_correct_change"], -1)
            self.assertEqual(result["cohorts"]["abs_non_dev24"]["questions"], 44)
            self.assertEqual(result["applied_revisions"], 0)
            self.assertNotIn("synthetic candidate", json.dumps(result))
            self.assertNotIn("synthetic baseline", render_markdown(result))
            self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

        def test_running_or_bad_manifest_is_rejected(self):
            original = copy.deepcopy(self.manifest)
            for bad in ("running", "fingerprint", "roster"):
                self.manifest = copy.deepcopy(original)
                if bad == "running":
                    self.manifest["invocations"][-1] = {"outcome": "interrupted"}
                elif bad == "fingerprint":
                    self.manifest["fingerprint"] = "0" * 64
                else:
                    self.manifest["identity"]["groups"]["abs_dev24"][0] = "wrong-id"
                    self.manifest["fingerprint"] = payload_hash(self.manifest["identity"])
                self.save()
                with self.subTest(bad=bad), self.assertRaises(SummaryError):
                    build_summary(self.output)

        def test_wrong_candidate_grade_group_outcome_and_missing_qid_are_rejected(self):
            original = copy.deepcopy(self.candidates)
            for bad in ("grade", "group", "outcome", "duplicate", "missing"):
                self.candidates = copy.deepcopy(original)
                if bad == "grade":
                    self.candidates[0]["baseline_score"] = not self.candidates[0]["baseline_score"]
                elif bad == "group":
                    self.candidates[0]["group"] = "normal_dev24"
                elif bad == "outcome":
                    self.candidates[0]["outcome"] = "regressed"
                elif bad == "duplicate":
                    self.candidates.append(copy.deepcopy(self.candidates[0]))
                else:
                    self.candidates.pop()
                self.save()
                with self.subTest(bad=bad), self.assertRaises(SummaryError):
                    build_summary(self.output)

        def test_review_attempt_and_score_fingerprints_are_checked(self):
            original = copy.deepcopy(self.reviews)
            for bad in ("review", "attempt", "input", "answer"):
                self.reviews = copy.deepcopy(original)
                container = self.reviews[0]
                if bad == "review":
                    container["review"]["run_fingerprint"] = "0" * 64
                elif bad == "attempt":
                    container["attempts"][0]["run_fingerprint"] = "0" * 64
                elif bad == "input":
                    container["attempts"][0]["input_sha256"] = "0" * 64
                else:
                    container["review"]["candidate_answer"] = "different"
                self.save()
                with self.subTest(bad=bad), self.assertRaises(SummaryError):
                    build_summary(self.output)
            self.reviews = original
            self.save()
            path = self.output / "score_checkpoints" / f"{self.improved}.json"
            score = read_json(path)
            score["run_fingerprint"] = "0" * 64
            write(path, score)
            with self.assertRaisesRegex(SummaryError, "score checkpoint"):
                build_summary(self.output)

        def test_fresh_and_reused_reviews_bind_to_immutable_checkpoints(self):
            # Fresh output values do not have identity fields; checkpoint reuse
            # does. Both are valid only if the checkpoint content agrees.
            fresh = build_summary(self.output)
            for container in self.reviews:
                qid = container["question_id"]
                container["review"] = read_json(self.output / "review_checkpoints" / qid / "result.json")
            write_rows(self.output / "review_outputs.jsonl", self.reviews)
            self.assertEqual(build_summary(self.output), fresh)
            path = self.output / "review_checkpoints" / self.improved / "result.json"
            checkpoint = read_json(path)
            checkpoint["candidate_answer"] = "changed after output snapshot"
            write(path, checkpoint)
            with self.assertRaisesRegex(SummaryError, "output/checkpoint"):
                build_summary(self.output)

        def test_source_hash_and_aggregate_grade_count_mismatches_are_rejected(self):
            path = self.output / "aggregated_metrics.json"
            original = read_json(path)
            altered = copy.deepcopy(original)
            altered["source_baseline"]["correct"] += 1
            write(path, altered)
            with self.assertRaisesRegex(SummaryError, "source grade counts"):
                build_summary(self.output)
            write(path, original)
            with (self.source / "per_question.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(SummaryError, "Source hash mismatch"):
                build_summary(self.output)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SummaryTests))
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--source-run-dir", type=Path)
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    try:
        summary = build_summary(args.run_dir, args.source_run_dir)
    except (SummaryError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Summary withheld: {exc}", file=sys.stderr)
        return 2
    print(render_markdown(summary) if args.markdown else json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
