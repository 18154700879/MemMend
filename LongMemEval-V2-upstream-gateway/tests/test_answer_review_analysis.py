from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.analyze_answer_review import analyze, syntax_diagnostic


class AnswerReviewAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.run = self.root / "source with spaces", self.root / "reviewed"
        self.source.mkdir()
        self.run.mkdir()
        states = {"good": "kept", "wrong": "kept", "proposal": "invalid_review",
                  "shape": "invalid_review", "failed": "review_failed"}
        self.baseline = [{"question_id": qid, "question_text": "fixture-question", "question_image": "/image.png",
            "category": "static", "question_type": "static-environment", "eval_function": "norm_phrase_set_match",
            "answer_gold": "B", "response_raw": "B" if qid in {"good", "shape"} else "A",
            "score_bool": qid in {"good", "shape"}, "is_unknown": False,
            "memory_context": [{"type": "text", "value": "fixture-observation"}], "memory_context_was_truncated": False}
            for qid in [*states, "unselected"]]
        self.write_rows(self.source / "per_question.jsonl", self.baseline)
        self.write_rows(self.run / "per_question.jsonl", self.baseline)
        inputs = {qid: "input-" + qid for qid in states}
        manifest = {"fingerprint": "fixture-run", "source_run_dir": str(self.source), "identity": {
            "selected_inputs": inputs, "source_files": {"per_question.jsonl": hashlib.sha256(
                (self.source / "per_question.jsonl").read_bytes()).hexdigest()}}}
        (self.run / "answer_review_manifest.json").write_text(json.dumps(manifest))
        self.reviews = []
        for row in self.baseline[:-1]:
            qid = row["question_id"]
            proposal = {"decision": "KEEP", "reason": "Retain the candidate."}
            errors = []
            if qid == "proposal":
                proposal = {"decision": "REVISE", "answer": "B", "reason": "Candidate differs from the source."}
                errors = ["quote_not_in_source", "no_observation_support"]
            elif qid == "shape":
                proposal["checks"] = []
                errors = ["invalid_keep_fields"]
            rounds = [] if qid == "failed" else [{"round": 1, "proposal": proposal,
                "response_raw": json.dumps(proposal), "validation": {"valid": not errors, "errors": errors}}]
            attempts = [self.attempt(qid, 1, "ok", usage=qid != "wrong")]
            if qid == "shape":
                attempts = [self.attempt(qid, 1, "invalid_json_response", usage=False), self.attempt(qid, 2, "ok")]
            elif qid == "failed":
                attempts = [self.attempt(qid, n, "invalid_json_response", usage=False) for n in (1, 2)]
            self.reviews.append({"question_id": qid, "original_response_raw": row["response_raw"],
                "review": {"status": states[qid], "rounds": rounds}, "attempts": attempts})
        self.write_rows(self.run / "review_outputs.jsonl", self.reviews)

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    @staticmethod
    def attempt(qid, number, status, usage=True):
        return {"question_id": qid, "run_fingerprint": "fixture-run", "input_sha256": "input-" + qid,
            "round": 1, "attempt": number, "status": status, "usage": {"total_tokens": 12} if usage else None,
            "detail": "fixture-secret-detail", "response_raw": "fixture-secret-error-body",
            "http": {"status": 200, "content_type": "application/json", "response_bytes": 10 if status == "ok" else 0,
                "body_shape": "json_like" if status == "ok" else "empty", "request_id_sha256": "fixture-secret-id",
                "headers": {"Authorization": "fixture-secret-header"}, "body": "fixture-secret-body"}}

    def test_selected_sample_and_full_denominator_are_reported_separately(self):
        result = analyze(self.run)
        self.assertEqual(result["overall"]["count"], 6)
        self.assertEqual(result["selected_sample"]["count"], 5)
        self.assertEqual(result["selected_sample"]["correct_before"], 2)
        self.assertEqual(result["selected_sample"]["incorrect_before"], 3)
        self.assertEqual(result["unselected"]["count"], 1)
        self.assertEqual(result["kept_original_wrong_ids"], ["wrong"])
        self.assertEqual(result["by_status"]["kept"]["correct_before"], 1)
        self.assertNotIn("cases", result)

    def test_reports_exact_rejection_causes_without_scoring_blocked_proposal(self):
        result = analyze(self.run)
        validation = result["validation"]
        self.assertEqual(validation["invalid_review_decision_hints"], {"REVISE": 1, "KEEP": 1})
        self.assertEqual(validation["rejected_revision_error_question_counts"],
                         {"no_observation_support": 1, "quote_not_in_source": 1})
        self.assertEqual(result["rejected_proposals"][0]["proposals"][0]["answer"], "B")
        self.assertIsNone(result["rejected_proposals"][0]["proposals"][0]["rejected_candidate_score"])
        self.assertEqual(result["overall"]["improved"], 0)  # Even though the rejected text equals fixture gold.

    def test_unknown_usage_is_not_assumed_to_mean_empty_http_response(self):
        result = analyze(self.run)["transport"]
        self.assertEqual(result["requests_started"], 7)
        self.assertEqual(result["attempts_without_usage"], 4)
        self.assertEqual(result["http_200_empty_body_attempts"], 3)
        self.assertEqual(result["http_200_empty_body_question_ids"], ["failed", "shape"])
        self.assertEqual(result["questions_with_response_after_empty_http"], 1)

    def test_exports_all_selected_cases_with_controls_but_no_raw_http_or_headers(self):
        result = analyze(self.run, include_cases=True)
        self.assertEqual({case["question_id"] for case in result["cases"]}, {row["question_id"] for row in self.reviews})
        self.assertEqual(sum(case["original_correct"] for case in result["cases"]), 2)
        self.assertEqual(result["cases"][0]["memory_context"], self.baseline[0]["memory_context"])
        self.assertNotIn("fixture-secret", json.dumps(result))

    def test_rejects_changed_baseline_missing_selection_and_mismatched_attempts(self):
        for kind in ("source", "selection", "attempt"):
            with self.subTest(kind=kind):
                if kind == "source":
                    path = self.source / "per_question.jsonl"
                    saved = path.read_bytes()
                    path.write_bytes(saved + b"\n")
                else:
                    path = self.run / "review_outputs.jsonl"
                    saved = path.read_bytes()
                    changed = copy.deepcopy(self.reviews)
                    if kind == "selection":
                        changed.pop()
                    else:
                        changed[0]["attempts"][0]["run_fingerprint"] = "different-run"
                    self.write_rows(path, changed)
                with self.assertRaises(ValueError):
                    analyze(self.run)
                path.write_bytes(saved)

    def test_source_override_supports_a_moved_baseline(self):
        new_source = self.root / "moved"
        self.source.rename(new_source)
        result = analyze(self.run, source_run=new_source)
        self.assertEqual(result["selected_sample"]["count"], 5)

    def test_cli_runs_with_standard_library_only_and_preserves_all_run_artifacts(self):
        script = Path(__file__).resolve().parents[1] / "evaluation/analyze_answer_review.py"
        original = {path: path.read_bytes() for directory in (self.run, self.source) for path in directory.iterdir()}
        output = self.root / "audit.json"
        result = subprocess.run([sys.executable, "-S", str(script), str(self.run), "--include-cases", "--output", str(output)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(output.read_text())["cases"]), 5)
        self.assertNotIn("fixture-question", result.stdout)
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)
        self.assertEqual(original, {path: path.read_bytes() for path in original})

    def test_cli_does_not_overwrite_artifacts_through_an_output_symlink(self):
        script = Path(__file__).resolve().parents[1] / "evaluation/analyze_answer_review.py"
        artifact = self.run / "per_question.jsonl"
        original = artifact.read_bytes()
        alias = self.root / "audit.json"
        alias.symlink_to(artifact)
        result = subprocess.run([sys.executable, "-S", str(script), str(self.run), "--output", str(alias)],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must not overwrite", result.stderr)
        self.assertEqual(artifact.read_bytes(), original)


class SyntaxDiagnosticTest(unittest.TestCase):
    def test_legal_json_with_extra_fields_is_distinguished_from_bad_json(self):
        result = syntax_diagnostic('{"decision":"KEEP","reason":"supported","confidence":0.9}')
        self.assertTrue(result["json_parseable"])
        self.assertEqual(result["decision_hint"], "KEEP")
        self.assertEqual(result["extra_top_level_fields"], ["confidence"])

    def test_duplicate_fields_are_visible_but_not_treated_as_accepted_reviews(self):
        result = syntax_diagnostic('{"decision":"KEEP","decision":"REVISE"}')
        self.assertEqual(result["duplicate_fields"], ["decision"])
        self.assertNotIn("valid", result)

    def test_incomplete_json_and_reasoning_prefixes_are_distinguished(self):
        self.assertEqual(syntax_diagnostic('{"decision":')["envelope"], "non_json_or_incomplete")
        self.assertEqual(syntax_diagnostic('<think>reasoning</think>\n{"decision":"KEEP"}')["envelope"], "think_prefix")
        self.assertEqual(syntax_diagnostic('```json\n{"decision":"KEEP"}\n```')["envelope"], "json_fence")


if __name__ == "__main__":
    unittest.main()
