from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.analyze_evidence_results import analyze, event_statistics, file_digest, load_rows


def record(qid, *, correct=False, unknown=False, route="evidence_first_agent", category="procedure"):
    return {"question_id": qid, "question_type": category, "question_text": "Inspect the exact workflow",
            "eval_function": "exact_match", "answer_gold": "REFERENCE_FOR_REVIEW", "haystack_ids": ["t1"],
            "response_raw": "MODEL_RESPONSE", "response_parsed_boxed": "result",
            "score_bool": correct, "is_unknown": unknown,
            "memory_context": [{"type": "text", "value": "FULL_SOURCE_OBSERVATION" * 4000}],
            "memory_post_query_metadata": {"retrieval_route": route}, "memory_query_duration_seconds": 1805}


def write_rows(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "per_question.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


class EvidenceResultAnalysisTest(unittest.TestCase):
    def test_join_uses_final_memory_and_actual_timeout_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [record("fallback", correct=True, route="evidence_first_fallback"), record("slow"), record("no_trace")]
            path = write_rows(root, rows)
            before = file_digest(path)
            for qid, status in [("fallback", "attempt_timeout"), ("slow", "finished")]:
                attempt = root / "query_traces" / qid / "attempt_001"
                attempt.mkdir(parents=True)
                (attempt / "summary.json").write_text(json.dumps({"status_after": status, "evidence_first_runtime_revision": 2}))
            report = analyze(root)
            self.assertEqual(report["overall"]["correct"], 1)
            self.assertEqual(report["timeout_with_nonempty_memory_ids"], ["fallback"])
            timing = report["breakdowns"]["timeout_history"]
            self.assertEqual(timing["had_timeout"]["correct"], 1)
            self.assertEqual(timing["no_recorded_timeout"]["count"], 1)
            self.assertEqual(timing["trace_unavailable"]["count"], 1)
            self.assertEqual(report["retrieval_timing"]["at_least_1800_seconds"], 3)
            self.assertEqual(before, file_digest(path))
            self.assertNotIn("FULL_SOURCE_OBSERVATION", json.dumps(report))
            self.assertNotIn("REFERENCE_FOR_REVIEW", json.dumps(report))

    def test_unknown_scores_zero_for_abs_and_empty_memory_is_counted_separately(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = record("q1", correct=True, unknown=True, category="static-environment-abs")
            row["memory_context"] = []
            row["response_raw"] = ""
            write_rows(root, [row])
            stats = analyze(root)["breakdowns"]["category"]["static-abs"]
            self.assertEqual(stats, {"count": 1, "correct": 0, "accuracy": 0.0, "unknown": 1,
                                     "answered_wrong": 0, "nonempty_wrong": 0, "empty_memory": 1, "empty_response": 1})

    def test_empty_reader_failures_are_separate_from_wrong_answers_and_config_is_whitelisted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [record("failed"), record("answered_wrong"), record("recovered", correct=True)]
            rows[0]["response_raw"] = ""
            rows[0]["reader_diagnostics"] = {"status": "failed", "attempts": 1,
                "failures": [{"attempt": 1, "kind": "context_length_exceeded", "error_type": "BadRequestError",
                              "http_status": 400, "detail": "SECRET_ECHOED_REQUEST"}]}
            rows[2]["reader_diagnostics"] = {"status": "ok", "attempts": 2,
                "failures": [{"attempt": 1, "kind": "empty_response", "finish_reason": "length",
                              "usage": {"completion_tokens": 20000}}]}
            write_rows(root, rows)
            (root / "run_args.json").write_text(json.dumps({"model": "saved_reader_3", "temperature": 0.6,
                "base_url": "SECRET_ENDPOINT", "api_key": "SECRET_KEY", "evaluator_model": "saved_judge"}))
            report = analyze(root, include_cases=True)
            self.assertEqual(report["overall"]["answered_wrong"], 2)
            self.assertEqual(report["overall"]["nonempty_wrong"], 1)
            self.assertEqual(report["reader_diagnostics"]["empty_response_ids"], ["failed"])
            self.assertEqual(report["reader_diagnostics"]["available"], 2)
            self.assertEqual(report["reader_diagnostics"]["unrecorded"], 1)
            self.assertEqual(report["reader_diagnostics"]["failure_kind_question_counts"],
                             {"context_length_exceeded": 1, "empty_response": 1})
            self.assertEqual(report["saved_run_settings"]["reader_model"], "saved_reader_3")
            self.assertEqual(report["saved_run_settings"]["reader_temperature"], 0.6)
            self.assertNotIn("SECRET", json.dumps(report))

    def test_pairing_excludes_changed_question_identity_and_missing_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            baseline = [record("regressed", correct=True), record("improved"), record("changed"), record("old_only")]
            current = [record("regressed"), record("improved", correct=True), record("changed", correct=True), record("new_only")]
            current[2]["question_text"] = "A different question with the same ID"
            write_rows(root / "before", baseline)
            write_rows(root / "after", current)
            paired = analyze(root / "after", baseline_run=root / "before")["baseline_comparison"]
            self.assertEqual(paired["regressed_ids"], ["regressed"])
            self.assertEqual(paired["improved_ids"], ["improved"])
            self.assertEqual(paired["identity_mismatch_ids"], ["changed"])
            self.assertEqual(paired["only_current_ids"], ["new_only"])
            self.assertEqual(paired["only_baseline_ids"], ["old_only"])
            self.assertEqual(paired["overall"]["count"], 2)
            self.assertEqual(paired["response_cohorts"]["nonempty_to_nonempty"]["count"], 2)

    def test_pairing_partitions_empty_unknown_and_answered_regressions_on_matched_questions(self):
        ids = ["lost_empty", "lost_unknown", "lost_answer", "gain_empty", "gain_answer", "keep_correct", "keep_wrong", "keep_empty"]
        baseline = [record(qid, correct=qid in {"lost_empty", "lost_unknown", "lost_answer", "keep_correct"}) for qid in ids]
        current = [record(qid, correct=qid in {"gain_empty", "gain_answer", "keep_correct"}, unknown=qid == "lost_unknown") for qid in ids]
        for row in baseline:
            if row["question_id"] in {"gain_empty", "keep_empty"}:
                row["response_raw"] = ""
        for row in current:
            if row["question_id"] in {"lost_empty", "keep_empty"}:
                row["response_raw"] = ""
            if row["question_id"] == "lost_unknown":
                row["response_raw"] = "UNKNOWN"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_rows(root / "before", baseline)
            write_rows(root / "after", current)
            comparison = analyze(root / "after", baseline_run=root / "before")["baseline_comparison"]
        self.assertEqual(comparison["regressed_to_empty_response_ids"], ["lost_empty"])
        self.assertEqual(comparison["regressed_to_unknown_ids"], ["lost_unknown"])
        self.assertEqual(comparison["regressed_to_nonempty_wrong_ids"], ["lost_answer"])
        self.assertEqual(comparison["overall"], {"count": 8, "baseline_correct": 4, "current_correct": 3,
                                              "net_correct_change": -1, "baseline_empty_response": 2, "current_empty_response": 2})
        cohorts = comparison["response_cohorts"]
        self.assertEqual(cohorts["nonempty_to_nonempty"], {"count": 5, "baseline_correct": 3, "current_correct": 2,
            "net_correct_change": -1, "baseline_empty_response": 0, "current_empty_response": 0})
        self.assertEqual(sum(value["count"] for value in cohorts.values()), 8)
        self.assertEqual(sum(value["net_correct_change"] for value in cohorts.values()), -1)
        self.assertEqual(comparison["by_category"]["procedure"], comparison["overall"])

    def test_equal_empty_count_and_score_drop_does_not_attribute_all_regressions_to_empty_output(self):
        baseline = [record("lost_empty", correct=True), record("lost_answer", correct=True), record("already_wrong")]
        current = [record("lost_empty"), record("lost_answer"), record("already_wrong")]
        current[0]["response_raw"] = ""
        current[2]["response_raw"] = ""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_rows(root / "before", baseline)
            write_rows(root / "after", current)
            comparison = analyze(root / "after", baseline_run=root / "before")["baseline_comparison"]
        self.assertEqual(comparison["overall"]["current_empty_response"], 2)
        self.assertEqual(comparison["overall"]["net_correct_change"], -2)
        self.assertEqual(comparison["regressed_to_empty_response_ids"], ["lost_empty"])
        self.assertEqual(comparison["regressed_to_nonempty_wrong_ids"], ["lost_answer"])

    def test_paired_review_exports_baseline_answer_and_evidence_without_raw_error_details(self):
        baseline = [record("lost", correct=True), record("mismatch", correct=True)]
        current = [record("lost"), record("mismatch"), record("new")]
        baseline[0]["memory_context"].append({"type": "text", "value": "ORIGINAL_RETRIEVAL_ANALYSIS"})
        baseline[0]["response_raw"] = "ORIGINAL_CORRECT_ANSWER"
        baseline[0]["reader_diagnostics"] = {"status": "ok", "attempts": 2, "failures": [
            {"attempt": 1, "kind": "request_failed", "error_type": "JSONDecodeError", "detail": "SECRET_ERROR_BODY"}]}
        current[1]["question_text"] = "A changed question"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before_path = write_rows(root / "before", baseline)
            after_path = write_rows(root / "after", current)
            saved = {path: path.read_bytes() for path in (before_path, after_path)}
            report = analyze(root / "after", baseline_run=root / "before", all_wrong_cases=True)
            cases = {case["question_id"]: case for case in report["review_cases"]}
            self.assertEqual(cases["lost"]["baseline"]["response_raw"], "ORIGINAL_CORRECT_ANSWER")
            self.assertEqual(cases["lost"]["baseline"]["memory_context"], baseline[0]["memory_context"])
            self.assertNotIn("baseline", cases["mismatch"])
            self.assertNotIn("baseline", cases["new"])
            self.assertNotIn("SECRET_ERROR_BODY", json.dumps(report))
            self.assertEqual(saved, {path: path.read_bytes() for path in saved})

    def test_case_export_preserves_full_observations_and_has_correct_controls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [record(f"q{i}", correct=i >= 4) for i in range(6)]
            write_rows(root, rows)
            report = analyze(root, include_cases=True)
            self.assertEqual(len(report["review_cases"]), 3)
            self.assertEqual(sum(row["score_bool"] for row in report["review_cases"]), 1)
            for case in report["review_cases"]:
                self.assertEqual(case["memory_context"], rows[0]["memory_context"])
            self.assertEqual(report["review_cases"], analyze(root, include_cases=True)["review_cases"])

    def test_provenance_filters_credentials_and_partial_trace_is_not_silent_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_rows(root, [record("q1")])
            attempt = root / "query_traces/q1/attempt_001"
            attempt.mkdir(parents=True)
            (attempt / "summary.json").write_text("{partial")
            (root / "run_provenance.json").write_text(json.dumps({"api_key": "SECRET", "invocations": [
                {"argv": ["--api-key", "SECRET"], "reader_deployment": "userprofile_reader_2",
                 "runtime_policy": {"prompt_workers": 4, "api_key": "SECRET"},
                 "source": {"source_snapshot_sha256": "hash"}}]}))
            report = analyze(root)
            self.assertNotIn("SECRET", json.dumps(report))
            self.assertEqual(report["unreadable_trace_files"], 1)
            self.assertEqual(report["breakdowns"]["timeout_history"]["trace_unavailable"]["count"], 1)
            self.assertEqual(report["invocations"][0]["reader_deployment"], "userprofile_reader_2")

    def test_runtime_input_provenance_preserves_resume_flags_and_workers_without_secrets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_rows(root, [record("q1")])
            runtime = root / "runtime_inputs"
            runtime.mkdir()
            invocations = [{"reader_deployment": "userprofile_reader_3", "navigation_mode": "semantic_top10",
                            "method": "agentrunbook_c_v2", "focused_search": True, "memory_output_tool": True,
                            "query_image_input": True, "argv": ["--api-key", "SECRET_ARG"],
                            "runtime_policy": {"prompt_workers": workers, "retrieval_timeout_seconds": 1200,
                                               "retrieval_max_attempts": 2, "api_key": "SECRET_KEY"},
                            "source": {"source_snapshot_sha256": str(workers) * 64, "environment": "SECRET_ENV"}}
                           for workers in (4, 8)]
            (runtime / "run_provenance.json").write_text(json.dumps({"invocations": invocations}))
            (root / "run_provenance.json").write_text(json.dumps({"invocations": [{"reader_deployment": "stale"}]}))
            report = analyze(root)
            self.assertEqual(report["provenance_file"], "runtime_inputs/run_provenance.json")
            self.assertEqual([item["runtime_policy"]["prompt_workers"] for item in report["invocations"]], [4, 8])
            for original, saved in zip(invocations, report["invocations"]):
                self.assertEqual(saved["reader_deployment"], "userprofile_reader_3")
                self.assertTrue(saved["focused_search"])
                self.assertTrue(saved["memory_output_tool"])
                self.assertTrue(saved["query_image_input"])
                self.assertEqual(saved["source_snapshot_sha256"], original["source"]["source_snapshot_sha256"])
            self.assertNotIn("SECRET", json.dumps(report))

    def test_all_wrong_export_includes_unknown_and_full_sources_with_correct_controls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [record(f"proc_{i}", correct=i >= 4) for i in range(6)]
            rows += [record(f"static_{i}", correct=i >= 3, category="static-environment") for i in range(5)]
            rows.append(record("abs_unknown", correct=True, unknown=True, category="dynamic-environment-abs"))
            rows[0]["memory_context"].append({"type": "image", "value": "/source/full-page.png"})
            rows[-1]["memory_context"] = []
            path = write_rows(root, rows)
            original_hash = file_digest(path)
            report = analyze(root, all_wrong_cases=True)
            cases = report["review_cases"]
            wrong_ids = {row["question_id"] for row in rows if not row["score_bool"] or row["is_unknown"]}
            self.assertEqual({row["question_id"] for row in cases if not row["score_bool"] or row["is_unknown"]}, wrong_ids)
            controls = [row for row in cases if row["score_bool"] and not row["is_unknown"]]
            self.assertEqual(sorted(row["question_type"] for row in controls), ["procedure", "static-environment"])
            originals = {row["question_id"]: row for row in rows}
            for case in cases:
                self.assertEqual(case["memory_context"], originals[case["question_id"]]["memory_context"])
            self.assertEqual(report["review_case_policy"], "all_wrong_plus_one_correct_per_category")
            self.assertEqual(report["breakdowns"]["memory_delivery"]["empty"]["count"], 1)
            self.assertEqual(original_hash, file_digest(path))
            self.assertEqual(list(root.iterdir()), [path])

    def test_event_inspection_counts_source_saves_helper_modes_and_actual_image_attachment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_rows(root, [record("q1"), record("missing_events")])
            for qid in ("q1", "missing_events"):
                attempt = root / "query_traces" / qid / "attempt_001"
                attempt.mkdir(parents=True)
                summary = {"status_after": "finished", "timed_out": False, "duration_seconds": 12,
                           "tool_call_count": 6, "focused_search_version": 1, "memory_output_tool_enabled": True,
                           "sdk_input": {"question_image_attached": qid == "q1", "image": "SECRET_IMAGE"},
                           "trajectory_spans_valid": [{"start_state_index": 4, "end_state_index": 5},
                                                      {"start_state_index": 8, "end_state_index": 8}],
                           "memory_output_recovery": {"source": "final_response"}, "status_after_detail": "SECRET_ERROR"}
                (attempt / "summary.json").write_text(json.dumps(summary))
            calls = [
                {"tool": "shell", "command": "python 'scripts/search_evidence.py' --label 'SECRET_ARG' --all-trajectories",
                 "returncode": 0, "duration_seconds": 2, "tool_response": "SECRET_OUTPUT"},
                {"tool": "save_memory", "saved": True, "source_state_count": 0, "duration_seconds": 0.25},
                {"tool": "shell", "command": "python scripts/search_evidence.py --state=4 --timeline --task t1",
                 "returncode": 1, "duration_seconds": 1},
                {"tool": "save_memory", "saved": True, "source_state_count": 3, "duration_seconds": 0.25},
                {"tool": "save_memory", "saved": False, "duration_seconds": 0.5, "tool_response": "SECRET_FAILURE"},
                {"tool": "shell", "command": "python scripts/other.py --label SECRET_ARG", "returncode": 0, "duration_seconds": 0.5}]
            (root / "query_traces/q1/attempt_001/events.json").write_text(json.dumps({"tool_calls": calls}))
            before = {path: file_digest(path) for path in root.rglob("*") if path.is_file()}
            report = analyze(root, all_wrong_cases=True, inspect_events=True)
            tools = report["retrieval_tool_inspection"]
            self.assertEqual(tools["event_file_statuses"], {"available": 1, "missing": 1})
            for key, count in {"shell_calls": 3, "save_calls": 3, "save_ok": 2, "save_with_source_states": 1,
                               "save_without_source_states": 1, "save_failed": 1,
                               "focused_helper_command_mentions": 2, "focused_helper_nonzero_exit": 1}.items():
                self.assertEqual(tools["counts"][key], count)
            self.assertEqual(tools["focused_helper_modes"], {"label": 1, "all-trajectories": 1, "state": 1, "timeline": 1, "task": 1})
            diagnostic = report["attempt_diagnostics"]["q1"][0]
            self.assertTrue(diagnostic["question_image_attached"])
            self.assertTrue(diagnostic["save_tool_enabled"])
            self.assertTrue(diagnostic["recovered_final_json"])
            self.assertFalse(diagnostic["timed_out"])
            self.assertEqual(diagnostic["selected_source_state_count"], 3)
            self.assertEqual(diagnostic["events"]["first_source_save_call_index"], 4)
            self.assertEqual(diagnostic["elapsed_minus_recorded_tool_seconds"], 7.5)
            self.assertFalse(report["attempt_diagnostics"]["missing_events"][0]["question_image_attached"])
            self.assertNotIn("SECRET", json.dumps(report))
            self.assertEqual(before, {path: file_digest(path) for path in root.rglob("*") if path.is_file()})

    def test_partial_and_malformed_traces_preserve_earlier_timeout_and_unrecorded_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_rows(root, [record("timeout"), record("malformed"), record("no_trace")])
            first = root / "query_traces/timeout/attempt_001"
            second = root / "query_traces/timeout/attempt_002"
            malformed = root / "query_traces/malformed/attempt_001"
            for attempt in (first, second, malformed):
                attempt.mkdir(parents=True)
            (first / "summary.json").write_text(json.dumps({"status_after": "attempt_timeout", "duration_seconds": 1200}))
            (second / "summary.json").write_bytes(b"\xff")
            (second / "events.json").write_text("{partial")
            (malformed / "summary.json").write_text(json.dumps({"status_after": ["SECRET_INVALID_STATUS"],
                "duration_seconds": float("nan"), "tool_call_count": True, "focused_search_version": False,
                "sdk_input": [], "memory_output_tool_enabled": 1, "memory_output_recovery": {"source": []},
                "trajectory_spans_valid": [{"start_state_index": False, "end_state_index": 5}]}))
            (malformed / "events.json").write_text(json.dumps({"tool_calls": {}}))
            report = analyze(root, inspect_events=True)
            self.assertEqual(report["timeout_with_nonempty_memory_ids"], ["timeout"])
            self.assertEqual(report["breakdowns"]["timeout_history"]["had_timeout"]["count"], 1)
            self.assertEqual(report["unreadable_trace_files"], 1)
            self.assertEqual(report["attempt_diagnostics"]["timeout"][1]["summary_file_status"], "unreadable")
            self.assertIsNone(report["attempt_diagnostics"]["timeout"][1]["timed_out"])
            diagnostic = report["attempt_diagnostics"]["malformed"][0]
            self.assertEqual(diagnostic["status"], "unknown")
            for field in ("timed_out", "duration_seconds", "tool_call_count", "focused_search_version",
                          "question_image_attached", "save_tool_enabled", "selected_source_state_count", "recovered_final_json"):
                self.assertIsNone(diagnostic[field])
            self.assertEqual(report["retrieval_tool_inspection"]["event_file_statuses"],
                             {"missing": 1, "unreadable": 1, "invalid_tool_calls": 1})
            self.assertEqual(report["attempt_diagnostics"]["no_trace"], [])
            self.assertNotIn("SECRET", json.dumps(report))

    def test_invalid_save_metadata_is_not_counted_as_an_empty_or_successful_source_save(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.json"
            calls = [{"tool": "save_memory", "saved": True, "source_state_count": value}
                     for value in (False, 0.0, -1, "2", None)]
            calls += [{"tool": "save_memory", "saved": True, "source_state_count": 0},
                      {"tool": "save_memory", "saved": True, "source_state_count": 2},
                      {"tool": "save_memory", "saved": 1, "source_state_count": 2, "duration_seconds": True},
                      {"tool": "save_memory", "saved": False, "duration_seconds": -1},
                      "SECRET_INVALID_CALL"]
            path.write_text(json.dumps({"tool_calls": calls}))
            stats = event_statistics(path)
            self.assertEqual(stats["counts"]["save_source_state_count_unrecorded"], 5)
            self.assertEqual(stats["counts"]["save_with_source_states"], 1)
            self.assertEqual(stats["counts"]["save_without_source_states"], 1)
            self.assertEqual(stats["counts"]["save_status_unrecorded"], 1)
            self.assertEqual(stats["counts"]["save_failed"], 1)
            self.assertEqual(stats["counts"]["invalid_tool_call_entries"], 1)
            self.assertEqual(stats["recorded_tool_seconds"], 0)
            self.assertNotIn("SECRET", json.dumps(stats))

    def test_standalone_cli_exports_all_failures_and_never_overwrites_an_existing_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = write_rows(root, [record(f"q{i}") for i in range(4)])
            original_hash = file_digest(source)
            output = root / "audit.json"
            script = Path(__file__).resolve().parents[1] / "evaluation/analyze_evidence_results.py"
            command = [sys.executable, str(script), str(root), "--all-wrong-cases", "--inspect-events", "--output", str(output)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(len(report["review_cases"]), 4)
            self.assertTrue(report["retrieval_tool_inspection"]["enabled"])
            output_hash = file_digest(output)
            repeated = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("output already exists", repeated.stderr)
            self.assertEqual(output_hash, file_digest(output))
            self.assertEqual(original_hash, file_digest(source))

    def test_duplicate_and_invalid_result_rows_fail_without_partial_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            good = record("q1")
            bad = copy.deepcopy(good)
            bad["score_bool"] = "False"
            for rows in ([good, good], [bad]):
                with self.subTest(rows=len(rows)):
                    path = write_rows(root, rows)
                    with self.assertRaises(ValueError):
                        load_rows(path)


if __name__ == "__main__":
    unittest.main()
