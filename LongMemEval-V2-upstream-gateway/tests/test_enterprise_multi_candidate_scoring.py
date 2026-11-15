"""Offline fixed-priority score reuse and effective-v9 baseline accounting."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import run_enterprise_multi_candidate_gate as runner


class MultiCandidateScoringTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.args = SimpleNamespace(
            evaluator_model="offline_judge",
            evaluator_reasoning_effort="low",
            evaluator_max_completion_tokens=512,
            evaluator_timeout_seconds=450,
            evaluator_base_url="https://judge.invalid/v1",
        )
        self.records = {"qid": {"question_id": "qid", "score_bool": False, "is_unknown": False}}
        self.write_rows(self.source / "per_question.jsonl", list(self.records.values()))
        self.network = self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.judge = self.enterContext(patch.object(runner.engine, "score_prediction",
                                                   side_effect=AssertionError("Judge must not be called")))
        self.reader = self.enterContext(patch.object(runner.engine, "create_async_client",
                                                    side_effect=AssertionError("Reader must not be created")))

    @staticmethod
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def write_rows(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def reference(self, variants):
        """Minimal already-bound reference; manifest/snapshot tests run separately."""
        bound = runner.BoundReferences.__new__(runner.BoundReferences)
        bound.directory, bound.source = self.root, self.source
        bound.references = tuple(self.root / name for name in ("v9", "v6", "v5"))
        bound.manifests, bound.cache_inputs, bound.file_hashes = {}, {}, {}
        bound.reviews = {"qid": {}}
        settings = vars(self.args).copy()
        settings["evaluator_base_url_sha256"] = runner.engine.payload_sha256(settings.pop("evaluator_base_url"))
        for folder, variant in zip(bound.references, variants):
            answer, score = variant[:2]
            status = variant[2] if len(variant) == 3 else "correction_proposed"
            fingerprint = runner.engine.payload_sha256({"fixture": folder.name})
            bound.manifests[folder] = {"fingerprint": fingerprint, "identity": {"settings": copy.deepcopy(settings)}}
            self.write_rows(folder / "candidate_results.jsonl", [{
                "question_id": "qid", "status": status,
                "baseline_answer": "SOURCE ORIGINAL", "baseline_score": False,
                "candidate_answer": answer, "candidate_score": score,
            }])
            cache = folder / "score_checkpoints" / "qid.json"
            self.write_json(cache, {"run_fingerprint": fingerprint, "question_id": "qid",
                "output_sha256": runner.engine.payload_sha256("\\boxed{" + answer + "}"),
                "score_bool": score})
            bound.file_hashes[str(cache.relative_to(self.root))] = runner.engine.file_sha256(cache)
        return bound

    def protected_bytes(self, bound):
        return {str(path): path.read_bytes() for folder in (self.source, *bound.references)
                for path in folder.rglob("*") if path.is_file()}

    def assert_no_model_calls(self):
        self.judge.assert_not_called()
        self.reader.assert_not_called()
        self.network.assert_not_called()

    def test_first_exact_v9_score_wins_even_when_false_and_later_scores_are_true(self):
        bound = self.reference((("EXACT ANSWER", False), ("EXACT ANSWER", True), ("EXACT ANSWER", True)))
        before = self.protected_bytes(bound)
        score, origin, digest = bound.exact_score("qid", "EXACT ANSWER", self.args)
        expected = bound.references[0] / "score_checkpoints" / "qid.json"
        self.assertIs(score, False)
        self.assertEqual(origin, str(expected))
        self.assertEqual(digest, runner.engine.file_sha256(expected))
        self.assertEqual(set(bound.cache_inputs), {bound.references[0]})
        self.assertEqual(self.protected_bytes(bound), before)
        self.assert_no_model_calls()

    def test_different_answers_and_non_corrections_are_skipped_in_fixed_order(self):
        cases = (
            ((("OTHER ANSWER", True), ("EXACT ANSWER", False), ("EXACT ANSWER", True)), 1),
            ((("EXACT ANSWER ", True), ("EXACT ANSWER", True, "kept"), ("EXACT ANSWER", False)), 2),
        )
        for variants, index in cases:
            with self.subTest(variants=variants):
                bound = self.reference(variants)
                before = self.protected_bytes(bound)
                score, origin, _ = bound.exact_score("qid", "EXACT ANSWER", self.args)
                self.assertIs(score, False)
                self.assertEqual(origin, str(bound.references[index] / "score_checkpoints" / "qid.json"))
                self.assertEqual(set(bound.cache_inputs), set(bound.references[:index + 1]))
                self.assertEqual(self.protected_bytes(bound), before)
        self.assert_no_model_calls()

    def test_wrong_complete_boxed_hash_is_rejected_without_falling_through_to_a_good_grade(self):
        for wrong_text in ("EXACT ANSWER", "\\boxed{EXACT ANSWER }", "\\boxed{OTHER ANSWER}"):
            with self.subTest(wrong_text=wrong_text):
                bound = self.reference((("EXACT ANSWER", False), ("EXACT ANSWER", True), ("EXACT ANSWER", True)))
                cache = bound.references[0] / "score_checkpoints" / "qid.json"
                value = json.loads(cache.read_text())
                value["output_sha256"] = runner.engine.payload_sha256(wrong_text)
                self.write_json(cache, value)
                bound.file_hashes[str(cache.relative_to(self.root))] = runner.engine.file_sha256(cache)
                with self.assertRaisesRegex(RuntimeError, "Invalid fixed score cache"):
                    bound.exact_score("qid", "EXACT ANSWER", self.args)
                self.assertEqual(set(bound.cache_inputs), {bound.references[0]})
        self.assert_no_model_calls()

    def test_judge_configuration_and_endpoint_must_match_before_score_reuse(self):
        mismatches = {"evaluator_model": "another_judge", "evaluator_reasoning_effort": "high",
            "evaluator_max_completion_tokens": 1024, "evaluator_timeout_seconds": 499,
            "evaluator_base_url": "https://different-judge.invalid/v1"}
        for key, value in mismatches.items():
            with self.subTest(key=key):
                bound = self.reference((("EXACT ANSWER", False), ("EXACT ANSWER", True), ("EXACT ANSWER", True)))
                changed = SimpleNamespace(**{**vars(self.args), key: value})
                with self.assertRaisesRegex(RuntimeError, "Judge (configuration|endpoint) mismatch"):
                    bound.exact_score("qid", "EXACT ANSWER", changed)
                self.assertEqual(bound.cache_inputs, {})
        self.assert_no_model_calls()

    def baseline_case(self):
        bound = self.reference((("V9 RETAINED", True), ("V9 RETAINED", True), ("V5 ALTERNATIVE", False)))
        jobs = {"qid": {"group": "fixture", "generation_status": "correction_proposed",
            "candidate_final": "V9 RETAINED", "source_original_final": "SOURCE ORIGINAL",
            "gate_candidate_answers": ("SOURCE ORIGINAL", "V5 ALTERNATIVE")}}
        return bound, jobs

    def test_selecting_wrong_source_original_regresses_from_correct_v9_and_reuses_source_grade(self):
        bound, jobs = self.baseline_case()
        before = self.protected_bytes(bound)
        output = {"qid": {"status": "correction_proposed", "candidate_answer": "SOURCE ORIGINAL"}}
        destination = self.root / "v10"
        verify = Mock()
        with patch.object(runner, "_active_reference", bound), \
             patch.object(bound, "exact_score", wraps=bound.exact_score) as lookup:
            result = runner.score_candidates(jobs, output, self.records, {}, self.args,
                destination, "v10-fingerprint", verify_inputs=verify)
            lookup.assert_called_once_with("qid", "V9 RETAINED", self.args)
            rows, fresh, reused = result
            self.assertEqual((fresh, reused), (0, 1))
            self.assertIs(rows[0]["baseline_score"], True)
            self.assertEqual(rows[0]["baseline_answer"], "V9 RETAINED")
            self.assertIs(rows[0]["original_baseline_score"], False)
            self.assertEqual(rows[0]["original_baseline_answer"], "SOURCE ORIGINAL")
            self.assertIs(rows[0]["candidate_score"], False)
            self.assertEqual(rows[0]["outcome"], "regressed")
            self.assertFalse(rows[0]["candidate_applied"])
            summary = runner.engine.summarize_rows(rows)
            self.assertEqual((summary["baseline_correct"], summary["if_proposals_applied_correct"]), (1, 0))
            cache = destination / "score_checkpoints" / "qid.json"
            saved_bytes = cache.read_bytes()
            saved = json.loads(saved_bytes)
            self.assertEqual(saved["reused_from"], str(self.source / "per_question.jsonl"))
            self.assertEqual(saved["output_sha256"], runner.engine.payload_sha256(r"\boxed{SOURCE ORIGINAL}"))
            self.assertIs(saved["score_bool"], False)
            self.assertEqual(runner.score_candidates(jobs, output, self.records, {}, self.args,
                destination, "v10-fingerprint", verify_inputs=verify), result)
            self.assertEqual(cache.read_bytes(), saved_bytes)
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(self.protected_bytes(bound), before)
        self.assert_no_model_calls()

    def test_kept_invalid_or_incomplete_selection_retains_v9_without_another_judge(self):
        bound, jobs = self.baseline_case()
        before = self.protected_bytes(bound)
        for status in ("kept", "invalid_review", "review_failed"):
            with self.subTest(status=status), patch.object(runner, "_active_reference", bound), \
                 patch.object(bound, "exact_score", wraps=bound.exact_score) as lookup:
                destination = self.root / ("v10_" + status)
                verify = Mock()
                rows, fresh, reused = runner.score_candidates(jobs,
                    {"qid": {"status": status, "candidate_answer": None}}, self.records, {}, self.args,
                    destination, "v10-fingerprint", verify_inputs=verify)
                self.assertEqual((fresh, reused), (0, 0))
                self.assertIs(rows[0]["baseline_score"], True)
                self.assertEqual(rows[0]["baseline_answer"], "V9 RETAINED")
                self.assertIs(rows[0]["original_baseline_score"], False)
                self.assertIsNone(rows[0]["candidate_score"])
                self.assertEqual(rows[0]["outcome"], "not_proposed")
                summary = runner.engine.summarize_rows(rows)
                self.assertEqual((summary["baseline_correct"], summary["if_proposals_applied_correct"]), (1, 1))
                self.assertFalse((destination / "score_checkpoints" / "qid.json").exists())
                lookup.assert_called_once_with("qid", "V9 RETAINED", self.args)
                verify.assert_not_called()
        self.assertEqual(self.protected_bytes(bound), before)
        self.assert_no_model_calls()


if __name__ == "__main__":
    unittest.main()
